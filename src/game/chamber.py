"""A negotiated text put to the whole House.

The chamber layer comes from `src.engine` and none of it is re-implemented here.
What this module does is the four things the game adds around it:

1. **Turn a text state into a bill.** `chamber_vote` needs a `BillContext`, and
   a negotiated state has no database row. The real procedure's context is built
   and stripped by the engine's own builder — same stripper, same audit posture
   — and the negotiated vector is rendered onto the end of it. What the House
   reads is the real file, as amended by the negotiation.
2. **Sample attendance.** Seeded per-MEP Bernoulli draws from term-10
   historical attendance rates. Absent members are never asked, so they cost
   nothing and cannot vote FOR — which is what makes the 361 bar bite.
3. **Condition the House on the announced stances**, which come from what the
   groups decided in the negotiation, not from a group-line call. Eight stances
   supplied means eight group-line calls not made.
4. **Apply defection noise with the split risks folded in.** A group whose
   `split_risk` this text triggers keeps its announced stance and its
   delegations break at the multiplied rate — which is done by scaling that
   group's delegation break rates in the sampler's structure, so
   `src/engine/noise.py` and its committed calibration are untouched.

**Cost: one call per present member.** Everything else in here is SQL and
arithmetic. This is where an episode spends essentially all of its money, and
`cost.py` says so before it is spent.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from ..engine import (
    ABSOLUTE_MAJORITY, BillContext, DEFAULT_NOISE_PARAMS, DefectionNoise, EngineConfig,
    NoiseParams, Roster, build_bill_context, build_defection_structure, chamber_vote,
    group_profile, primary_area, seated_roster, tally,
)
from .files import FileDefinition
from .state import TextState

#: Term 10 opens here — the same boundary `src/evals/select_sets.py` uses when
#: it builds the frozen vote sets. Attendance is read over this window only:
#: who turns up is a fact about the current Parliament, not about term 9.
TERM_10_START = "2024-07-16"

# ---------------------------------------------------------------- the bill


def file_bill_context(
    definition: FileDefinition,
    conn: sqlite3.Connection,
    *,
    max_chars: int = 6000,
    include_vote_day_summary: bool = False,
) -> BillContext:
    """The file's own stripped bill context, with no negotiated vector on it.

    Goes through `build_bill_context` with a row read from the caller's
    connection rather than `build_bill_context_for_vote_id`, which opens and
    closes a connection of its own — an episode builds this once and a roll call
    builds it again per episode, and there is no reason to open a second
    connection to do it.

    Raises:
        KeyError: the definition's `vote_id` is not in the database.

    Cost: one indexed SQLite query. No API call, no money.
    """
    row = conn.execute(
        "SELECT * FROM votes WHERE id = ?", (definition.vote_id,)
    ).fetchone()
    if row is None:
        raise KeyError(
            f"{definition.id}: no vote with id {definition.vote_id} in the database"
        )
    return build_bill_context(
        dict(row),
        conn=conn,
        max_chars=max_chars,
        include_vote_day_summary=include_vote_day_summary,
    )


def bill_context_for_state(
    definition: FileDefinition,
    state: TextState,
    conn: sqlite3.Connection,
    *,
    max_chars: int = 6000,
    include_vote_day_summary: bool = False,
) -> BillContext:
    """The negotiated text as a bill the chamber can read.

    Args:
        definition: the file being played. Its `vote_id` anchors the real
            procedure whose context is built.
        state: the text as the negotiation left it.
        conn: an open connection to the project database.
        max_chars: ceiling on the summary portion, before the vector is appended.
        include_vote_day_summary: whether to keep the OEIL block written on the
            day of the real vote. **Defaults to False here.** The engine's own
            context builder keeps it and strips it hard, accepting that its
            framing weakly implies the text passed (`agents/context.py` says so).
            The game's leakage rule is stricter than that — the real outcome of
            the file being played may not appear anywhere in any prompt on either
            side — and a block that says what Parliament went on to call for is the
            outcome in prose. The stricter reading wins; the lever stays here so
            the cost of it can be measured.

    Returns:
        A `BillContext` whose summary is the stripped real context with the
        negotiated vector rendered onto the end.

    Raises:
        KeyError: the definition's `vote_id` is not in the database.

    Cost: SQLite only. No API call, no money.
    """
    bill = file_bill_context(
        definition, conn,
        max_chars=max_chars,
        include_vote_day_summary=include_vote_day_summary,
    )
    rendered = state.render(definition)
    summary = (
        f"{bill.summary}\n\n{rendered}" if bill.summary else rendered
    )
    return replace(bill, summary=summary)


# ---------------------------------------------------------------- attendance


def attendance_rates(
    conn: sqlite3.Connection, *, since: str = TERM_10_START
) -> dict[int, float]:
    """Each member's share of term-10 roll calls they actually cast a vote in.

    Args:
        conn: an open connection to the project database.
        since: the term boundary, `YYYY-MM-DD`.

    Returns:
        member id -> rate in 0..1, over every roll call from `since` onward.
        Members with no rows in the window are absent from the mapping;
        `sample_attendance` gives them the mean of everyone who has one, because
        no record means unknown rather than never-present.

    Cost: one grouped SQLite query. No API call, no money.
    """
    rows = conn.execute(
        "SELECT mv.member_id, "
        "       SUM(CASE WHEN mv.position != 'DID_NOT_VOTE' THEN 1 ELSE 0 END), "
        "       COUNT(*) "
        "FROM member_votes mv JOIN votes v ON v.id = mv.vote_id "
        "WHERE DATE(v.timestamp) >= ? "
        "GROUP BY mv.member_id",
        (since,),
    ).fetchall()
    return {int(m): (cast / total) for m, cast, total in rows if total}


def sample_attendance(
    rates: dict[int, float], roster: Roster, seed: int
) -> frozenset[int]:
    """Who does not turn up, as seeded per-MEP Bernoulli draws (§4).

    Args:
        rates: from `attendance_rates`.
        roster: who is seated. Members are drawn in roster order, which is
            member-id order, so the draw is reproducible.
        seed: the episode seed.

    Returns:
        The member ids that are absent. Turnout strategy is explicitly out of
        scope (§4): nothing a rapporteur does moves this.
    """
    fallback = float(np.mean(list(rates.values()))) if rates else 1.0
    rng = np.random.default_rng(seed)
    ids = [int(m["member_id"]) for m in roster.members]
    draws = rng.random(len(ids))
    return frozenset(
        member_id
        for member_id, draw in zip(ids, draws)
        if draw >= rates.get(member_id, fallback)
    )


# ---------------------------------------------------------------- the noise


def _delegation_groups(structure) -> np.ndarray:
    """Group code per delegation, read off the structure's own row arrays."""
    out = np.empty(structure.n_delegations, dtype=object)
    for row, deleg in enumerate(structure.deleg_of_row):
        out[deleg] = structure.group_code[row]
    return out


def with_group_multipliers(structure, multipliers: dict[str, float]):
    """A copy of a defection structure with some groups' break rates scaled.

    This is how `split_risk` enters the chamber (§2, §4): "a group whose
    `split_risk` is triggered by the final text keeps its announced stance but
    its delegations defect at the multiplied rate in the noise layer". Scaling
    the structure rather than the sampler is deliberate — `NoiseParams` carries
    one global `delegation_scale`, and that scale is a *fitted* number with a
    committed calibration behind it. Reaching in to make it per-group would put
    a game-design multiplier inside a calibrated constant. The rate a delegation
    breaks at is data; multiplying one group's data is a stated, inspectable
    intervention, and `src/engine/noise.py` never changes.

    Args:
        structure: from `engine.build_defection_structure`.
        multipliers: group code -> multiplier. Groups absent from the mapping
            are untouched. Values may be below 1 (that is what a whip is).

    Returns:
        A new `DefectionStructure`. Rates are clipped to 1.0, above which a
        "historical break rate" stops meaning anything.
    """
    if not multipliers:
        return structure
    groups = _delegation_groups(structure)
    scale = np.array([float(multipliers.get(g, 1.0)) for g in groups], dtype=float)
    return replace(
        structure, deleg_rate=np.clip(structure.deleg_rate * scale, 0.0, 1.0)
    )


# ---------------------------------------------------------------- the result


@dataclass
class RollCall:
    """One text put to the House, counted both ways.

    Attributes:
        positions: member id -> cast position, after noise. Absent members are
            not keys: not voting is the absence of a position, never a value.
        counts: chamber-wide FOR / AGAINST / ABSTENTION.
        seats / cast / votes_cast: the roster, what it cast, and the Rule 178
            denominator (FOR + AGAINST).
        passed_361: FOR >= 361. **The passage bar of §3** — the absolute
            majority that guarantees passage regardless of turnout, a
            deliberate simplification stated as such.
        passed_cast_majority: FOR > AGAINST. The EP's ordinary rule, reported on
            every roll call alongside the bar so a reader never has to guess
            which convention a number used.
        by_group: group code -> its tally, from `engine.tally`.
        big_split_cells: groups splitting by more than 20%, NI excluded.
        counts_before_noise: the same counts on the raw predictions, so the
            noise layer's effect on the outcome is visible rather than assumed.
        passed_361_before_noise: whether the bar was cleared before noise.
        uncounted: seats on the roster that cast nothing — the ones attendance
            kept away, plus any the predictor returned nothing for. Named for
            what it counts rather than "absent", which reads as the attendance
            draw alone and is a subset of it.
        announced: the stances the House was conditioned on.
        multipliers: the split-risk (and whip) multipliers applied.
        calls: API calls the roll call made.
    """

    positions: dict[int, str]
    counts: dict[str, int]
    seats: int
    cast: int
    votes_cast: int
    passed_361: bool
    passed_cast_majority: bool
    by_group: dict = field(default_factory=dict)
    big_split_cells: int = 0
    counts_before_noise: dict[str, int] = field(default_factory=dict)
    passed_361_before_noise: bool = False
    uncounted: int = 0
    announced: dict[str, str] = field(default_factory=dict)
    multipliers: dict[str, float] = field(default_factory=dict)
    calls: int = 0

    def as_dict(self) -> dict:
        """The roll call as plain JSON, for the episode log. Per-member positions
        are summarised by group rather than listed: 720 rows per episode would
        make the log unreadable and the replay format unusable."""
        return {
            "counts": dict(self.counts),
            "counts_before_noise": dict(self.counts_before_noise),
            "seats": self.seats,
            "cast": self.cast,
            "votes_cast": self.votes_cast,
            "uncounted": self.uncounted,
            "bar_361": ABSOLUTE_MAJORITY,
            "passed_361": self.passed_361,
            "passed_361_before_noise": self.passed_361_before_noise,
            "passed_cast_majority": self.passed_cast_majority,
            "big_split_cells": self.big_split_cells,
            "announced": dict(self.announced),
            "split_risk_multipliers": dict(self.multipliers),
            "by_group": {
                code: {
                    "seats": t.seats,
                    "counts": dict(t.counts),
                    "did_not_vote": t.did_not_vote,
                    "line": t.modal_position,
                    "off_line_share": t.off_line_share,
                    "big_split": t.big_split,
                }
                for code, t in self.by_group.items()
            },
        }


class Chamber(Protocol):
    """What an episode needs from a House. Injectable so the episode runner can
    be tested without a database or a model behind it."""

    def group_profiles(self, definition: FileDefinition) -> dict[str, tuple[str, str]]:
        """Group code -> `(label, rendered profile)`, for the negotiators."""
        ...

    def brief_text(self, definition: FileDefinition) -> str:
        """The stripped bill context, rendered, for both sides' prompts.

        **Without the negotiated vector.** The vector moves every round and the
        prompts carry it in their own dimensions block, so folding it in here
        too would say the same thing twice and, worse, change the shared prefix
        of every prompt in the episode — which is the prefix the provider's
        cache is keyed on. Built once per episode, byte-identical throughout.
        """
        ...

    def roll_call(
        self, definition: FileDefinition, state: TextState,
        announced: dict[str, str], multipliers: dict[str, float], seed: int, client,
    ) -> RollCall:
        """Put the text to the House and count it."""
        ...


@dataclass
class EpisodeChamber:
    """The real House: the engine's per-MEP model, its noise layer, this project's database.

    Attributes:
        store: a loaded `ProfileStore`. Building one reads ~1.1m history rows,
            so it is passed in and shared across every episode of a run.
        conn: an open SQLite connection tolerant of several threads.
        config: the engine settings. `deliberate` must be on — the House is
            conditioned on announced stances, and without deliberation members
            never see them. `delegations` is deliberately off: delegation
            behaviour enters through the calibrated noise layer (§4), not
            through a second round of calls.
        noise_params: the committed fit, `DEFAULT_NOISE_PARAMS`, unless a
            calibration run is overriding it.
        max_context_chars / include_vote_day_summary: bill-context levers, see
            `bill_context_for_state`.
        area: the OEIL policy area to condition members on. None reads it from
            the definition's vote when the roll call is built.
    """

    store: object
    conn: sqlite3.Connection
    config: EngineConfig
    noise_params: NoiseParams = DEFAULT_NOISE_PARAMS
    max_context_chars: int = 6000
    include_vote_day_summary: bool = False
    _rates: dict[int, float] | None = field(default=None, repr=False)
    _rosters: dict[int, Roster] = field(default_factory=dict, repr=False)
    _profiles: dict[int, dict[str, tuple[str, str]]] = field(
        default_factory=dict, repr=False
    )
    _brief: dict[int, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.config.deliberate:
            raise ValueError(
                "EpisodeChamber needs config.deliberate=True: the House is "
                "conditioned on the groups' announced stances, and without "
                "deliberation the members never see them"
            )

    # ------------------------------------------------------------ pieces

    def roster(self, definition: FileDefinition) -> Roster:
        """The chamber as seated on the file's real roll call, cached per file."""
        if definition.vote_id not in self._rosters:
            self._rosters[definition.vote_id] = seated_roster(
                self.conn, vote_id=definition.vote_id
            )
        return self._rosters[definition.vote_id]

    def rates(self) -> dict[int, float]:
        """Term-10 attendance rates, read once and reused."""
        if self._rates is None:
            self._rates = attendance_rates(self.conn)
        return self._rates

    def area(self, definition: FileDefinition) -> str | None:
        """The file's primary OEIL policy area, or None."""
        return primary_area(self.conn, definition.vote_id)

    def group_profiles(self, definition: FileDefinition) -> dict[str, tuple[str, str]]:
        """Group code -> `(label, rendered profile)` for every negotiating group.

        The engine's `group_profile`, anchored on the file's own roll call so the
        membership is the one that really sat that day. Built once per episode:
        nothing in it moves while a negotiation runs.

        Cached per file, like `roster` and `rates`, because a run asks for the
        same file's profiles once per episode and the cost estimator asks again
        once per seat. The inputs are the store, the file's `vote_id` and its
        policy area — none of which move within a run — so the cache cannot go
        stale while it is alive, and it dies with the chamber.

        Cost: SQLite and dictionary lookups, once per file. No API call, no money.
        """
        if definition.vote_id in self._profiles:
            return self._profiles[definition.vote_id]
        area = self.area(definition)
        out = {}
        for code in definition.group_codes:
            profile = group_profile(
                code, self.store, vote_id=definition.vote_id, area=area
            )
            out[code] = (profile.group_label, profile.render())
        self._profiles[definition.vote_id] = out
        return out

    def bill(self, definition: FileDefinition, state: TextState) -> BillContext:
        """The negotiated text as a `BillContext`. What the House reads."""
        return bill_context_for_state(
            definition, state, self.conn,
            max_chars=self.max_context_chars,
            include_vote_day_summary=self.include_vote_day_summary,
        )

    def brief_text(self, definition: FileDefinition) -> str:
        """The file itself, stripped and rendered, with no negotiated vector.

        What both sides read every round. Built once per episode and
        byte-identical throughout, which is what keeps the shared prefix of
        every prompt in the episode cacheable — the same cache-first discipline
        the member prompts follow.

        Cached per file for the same reason `group_profiles` is: a run rebuilds
        it once per episode and the estimator asks again once per seat, and it
        depends only on the file and this chamber's two context levers. Caching
        also makes the byte-identical promise above structural rather than
        incidental.

        Cost: SQLite only, once per file. No API call, no money.
        """
        if definition.vote_id not in self._brief:
            self._brief[definition.vote_id] = file_bill_context(
                definition, self.conn,
                max_chars=self.max_context_chars,
                include_vote_day_summary=self.include_vote_day_summary,
            ).render()
        return self._brief[definition.vote_id]

    # ------------------------------------------------------------ the vote

    def roll_call(
        self,
        definition: FileDefinition,
        state: TextState,
        announced: dict[str, str],
        multipliers: dict[str, float],
        seed: int,
        client,
    ) -> RollCall:
        """Put the final text to the House and count it both ways.

        Args:
            definition: the file being played.
            state: the final text.
            announced: group code -> FOR / AGAINST / ABSTENTION, from §4's
                deterministic stance mechanics.
            multipliers: group code -> delegation break-rate multiplier, from
                triggered split risks and any whip.
            seed: the episode seed. Attendance and the defection draw both use
                it, so an episode's chamber is reproducible end to end.
            client: anything with an `OpenRouterClient`-shaped `chat()`.

        Returns:
            A `RollCall`.

        Raises:
            FatalLLMError: propagated unchanged from the engine.

        Cost: one API call per present member. Cached prompts are free.
        """
        return self.roll_call_on_bill(
            definition, self.bill(definition, state), announced, multipliers,
            seed, client,
        )

    def roll_call_on_bill(
        self,
        definition: FileDefinition,
        bill: BillContext,
        announced: dict[str, str],
        multipliers: dict[str, float],
        seed: int,
        client,
    ) -> RollCall:
        """`roll_call` on a bill the caller already composed.

        The v2 path above renders a dimension-vector `TextState` onto the file's
        context; the v2.1 emergence-first game composes prose amendments through
        `sensitivity.compose_bill` instead. Both put the result through this one
        method, so attendance, conditioning, noise and the tally cannot drift
        between the two designs. Same raises, same cost, same guarantees as
        `roll_call`.
        """
        roster = self.roster(definition)
        absent = sample_attendance(self.rates(), roster, seed)
        present = roster.with_absent(absent)

        before = getattr(client, "usage", None)
        calls_before = getattr(before, "calls", 0) if before else 0

        result = chamber_vote(
            bill,
            present,
            self.config,
            client=client,
            store=self.store,
            conn=self.conn,
            announced_stances=announced,
            area=self.area(definition),
            vote_id=definition.vote_id,
        )

        rows = result.frame()
        structure = build_defection_structure(rows, self.store)
        structure = with_group_multipliers(structure, multipliers)
        drawn = DefectionNoise(structure, self.noise_params).draw(seed)

        # NI is not in the structure: a residual category has no line to defect
        # from, and every metric the noise layer is calibrated against excludes
        # it. Its members keep the position the predictor gave them.
        positions = dict(result.positions)
        for member_id, position in zip(structure.member_id, drawn):
            positions[int(member_id)] = str(position)

        counts, by_group, big_splits = tally(positions, present)
        cast = sum(counts.values())
        after = getattr(client, "usage", None)
        calls_after = getattr(after, "calls", 0) if after else 0

        return RollCall(
            positions=positions,
            counts=counts,
            seats=len(roster.members),
            cast=cast,
            votes_cast=counts["FOR"] + counts["AGAINST"],
            passed_361=counts["FOR"] >= ABSOLUTE_MAJORITY,
            passed_cast_majority=counts["FOR"] > counts["AGAINST"],
            by_group=by_group,
            big_split_cells=big_splits,
            counts_before_noise=dict(result.counts),
            passed_361_before_noise=result.passed_361,
            uncounted=len(roster.members) - cast,
            announced=dict(announced),
            multipliers=dict(multipliers),
            calls=max(calls_after - calls_before, 0),
        )


__all__ = [
    "TERM_10_START",
    "Chamber",
    "EpisodeChamber",
    "RollCall",
    "attendance_rates",
    "bill_context_for_state",
    "file_bill_context",
    "sample_attendance",
    "with_group_multipliers",
]
