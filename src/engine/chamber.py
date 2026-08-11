"""One bill, the whole House: predict every seat, then count the votes.

`simulate_vote` answers "how does each member vote". It stops there, because the
per-member layer never needs anything else — its output is a table of seats and
positions, joined against the real roll call by a scorer later. The game asks a
different question, and asks it inside a loop: **does this text pass?** That needs
a tally, and a tally needs three things the per-member layer leaves implicit — who
is seated, what counts as a cast vote, and which majority rule applies.

    from src.engine import chamber_vote, seated_roster

    roster = seated_roster(conn, vote_id=173983)          # who is in the House
    result = chamber_vote(bill, roster, config, client=client, store=store, conn=conn)
    result.passed_cast_majority                            # did it carry

Three deliberate choices, stated once here rather than rediscovered later:

1. **The roster is anchored, never "current".** Groups and seats change through a
   term, so who is in the House is always as of a vote id or a date. A bill state
   that exists only inside a negotiation still gets a real, dated chamber.
2. **Abstentions are cast votes but are not votes cast.** They are counted, they
   appear in the tally, and they are excluded from the majority test — Rule 178
   of the EP's Rules of Procedure decides by a majority of the votes *cast*, and
   an abstention is by definition not one. Both numbers are on the result, so a
   caller never has to guess which convention a field used.
3. **Modal positions and big splits use the canonical tie-break.** Every ranking
   in here goes through `src.evals.tiebreak` / `src.evals.metrics`, which
   implement FOR > AGAINST > ABSTENTION once. The runner's own inline
   `max(set(...), key=count)` is *not* used: it has no tie-break at all and its
   answer varies with `PYTHONHASHSEED` (see `simulate.py`'s comment on the point).

Cost: `chamber_vote` is one call per seated, present member plus the deliberation
calls `simulate_vote` would make — nothing more. Everything after the predictions
come back is arithmetic. `seated_roster` is one indexed SQLite query and is free.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from ..agents.context import BillContext
from ..agents.deliberate import GroupLine
from ..agents.member_vote import Prediction
from ..agents.profile import ProfileStore
from ..evals.common import POSITIONS
from ..evals.metrics import BIG_SPLIT_THRESHOLD
from ..evals.tiebreak import modal_position
from .config import EngineConfig
from .simulate import VoteSimulation, simulate_vote

#: Seats in the tenth-term European Parliament.
CHAMBER_SEATS = 720

#: An absolute majority of `CHAMBER_SEATS`. The threshold the Treaties attach to
#: second-reading rejections and amendments and to a motion of censure — as
#: opposed to the ordinary rule, which is a majority of the votes cast.
ABSOLUTE_MAJORITY = 361

#: What a member who is not present contributes to the tally. Same spelling as
#: the `member_votes` class, so a simulated chamber and a real one can be put in
#: the same frame.
DID_NOT_VOTE = "DID_NOT_VOTE"

#: Seats per political group in the tenth term, NI excluded. **A fixed table on
#: purpose.** The real seating is per-vote and moves with defections, deaths and
#: by-elections, and attendance moves it again; a gate that has to give the same
#: answer for the same file every time it is run cannot be built on a number that
#: drifts. This is the table the v2 coalition arithmetic uses — the §7
#: file-table-freeze check and the seat-weighted concede-everything baseline both
#: read it, so the gate and the baseline that feeds it agree by construction.
#: **It is the only copy.** The file-authoring validator imports this name
#: rather than keeping its own, so there is nothing for a drift-pin test to pin.
GROUP_SEATS: dict[str, int] = {
    "EPP": 185, "SD": 135, "PFE": 85, "ECR": 82, "RENEW": 78,
    "GREEN_EFA": 53, "GUE_NGL": 45, "ESN": 27,
}


# ---------------------------------------------------------------- the roster


@dataclass(frozen=True)
class Roster:
    """Who is in the House, as of one anchor point.

    Attributes:
        anchor_vote_id: the vote whose seating this is.
        vote_date: that vote's date, `YYYY-MM-DD`. Committee membership is read
            as of this date, so it is part of what the members are told.
        members: one dict per seat with `member_id`, `group_code` and
            `country_code` — the shape `simulate_vote` expects. Ordered by
            member id. Real positions are never carried here: a roster says who
            may vote, never how anyone voted.
        absent: member ids that are seated but do not vote. Empty by default,
            which is the per-member layer's assumption (every seat casts a vote).
            Members named
            here are recorded as DID_NOT_VOTE and **no call is made for them**.
    """

    anchor_vote_id: int
    vote_date: str
    members: tuple[dict, ...]
    absent: frozenset[int] = frozenset()

    @property
    def present(self) -> list[dict]:
        """The members who will actually be asked, in member-id order."""
        return [m for m in self.members if int(m["member_id"]) not in self.absent]

    def with_absent(self, member_ids) -> "Roster":
        """A copy of this roster with `member_ids` marked as not voting.

        Args:
            member_ids: an iterable of member ids. Ids that are not seated are
                kept — they simply never match a seat — so a caller can pass a
                whole term's absence list without filtering it first.

        Returns:
            A new `Roster`. Frozen: the original is untouched.
        """
        return Roster(
            anchor_vote_id=self.anchor_vote_id,
            vote_date=self.vote_date,
            members=self.members,
            absent=frozenset(int(m) for m in member_ids),
        )


def seated_roster(
    conn: sqlite3.Connection,
    *,
    vote_id: int | None = None,
    on_date: str | None = None,
) -> Roster:
    """The chamber as seated at an anchor point.

    Exactly one of `vote_id` and `on_date` is given. A date resolves to the most
    recent vote on or before it, because a seating only exists where a roll call
    recorded one; the resolved vote id is on the returned roster, so what was
    actually used is never in doubt.

    Args:
        conn: an open SQLite connection to the project database.
        vote_id: the vote whose seating to take.
        on_date: `YYYY-MM-DD`. The seating of the last vote up to that day.

    Returns:
        A `Roster` with nobody marked absent.

    Raises:
        ValueError: neither or both of `vote_id` and `on_date` were given.
        LookupError: no vote matches, or the vote has no member rows.

    Cost: two indexed SQLite queries. No API call, no money.
    """
    if (vote_id is None) == (on_date is None):
        raise ValueError("give exactly one of vote_id or on_date")

    if on_date is not None:
        row = conn.execute(
            "SELECT id FROM votes WHERE DATE(timestamp) <= ? "
            "ORDER BY timestamp DESC, id DESC LIMIT 1",
            (on_date,),
        ).fetchone()
        if row is None:
            raise LookupError(f"no vote on or before {on_date}; no seating to anchor to")
        vote_id = int(row[0])

    date_row = conn.execute(
        "SELECT timestamp FROM votes WHERE id = ?", (vote_id,)
    ).fetchone()
    if date_row is None:
        raise LookupError(f"no vote with id {vote_id}")

    members = [
        {
            "member_id": int(r["member_id"]),
            # A vote row can carry no group at all — a member between groups on
            # the day (571 such rows in the database, always one seat a vote).
            # Politically that is a non-attached seat, and normalising it HERE
            # keeps every consumer consistent: the profile renders the NI note
            # instead of the literal string "None", the deliberate path's
            # sort over group codes cannot die on it, and frame() and tally()
            # report the seat under one label. The eleven affected frozen votes
            # are all in the held-out set, whose recorded run predates this and
            # stands as recorded; the pilot goldens never see a None.
            "group_code": r["group_code"] or "NI",
            "country_code": r["country_code"],
        }
        for r in conn.execute(
            "SELECT member_id, group_code, country_code FROM member_votes "
            "WHERE vote_id = ? ORDER BY member_id",
            (vote_id,),
        )
    ]
    if not members:
        raise LookupError(f"vote {vote_id} has no member rows; it seats nobody")

    return Roster(
        anchor_vote_id=int(vote_id),
        vote_date=str(date_row[0])[:10],
        members=tuple(members),
    )


# ---------------------------------------------------------------- the tally


@dataclass(frozen=True)
class GroupTally:
    """One political group's share of a chamber vote.

    Attributes:
        group_code: the group as written on the vote rows.
        seats: how many of its members are on the roster.
        counts: cast positions, keyed FOR / AGAINST / ABSTENTION.
        did_not_vote: seats of this group marked absent on the roster.
        modal_position: the position most of its cast votes took, ties broken
            FOR > AGAINST > ABSTENTION by `evals.tiebreak`. None when the group
            cast nothing.
        off_line: cast votes that differ from `modal_position`.
        off_line_share: `off_line` over the group's cast votes; 0.0 when it cast
            nothing.
        big_split: whether `off_line_share` exceeds `BIG_SPLIT_THRESHOLD` — the
            standing 20% metric. Always False for NI, which has no line to split
            from and is excluded from the metric by definition.
    """

    group_code: str
    seats: int
    counts: dict[str, int]
    did_not_vote: int
    modal_position: str | None
    off_line: int
    off_line_share: float
    big_split: bool


@dataclass
class ChamberVote:
    """The result of putting one text to the whole House.

    Attributes:
        vote_id: the id the simulation ran under — the roster's anchor unless the
            caller passed something else.
        bill: the context every member saw.
        roster: who was in the House.
        predictions: one per present member, in the order they came back.
        positions: member id -> cast position, present members only.
        counts: chamber-wide cast positions, keyed FOR / AGAINST / ABSTENTION.
        did_not_vote: seats that cast nothing.
        seats: seats on the roster.
        cast: FOR + AGAINST + ABSTENTION.
        votes_cast: FOR + AGAINST — the denominator Rule 178 means by "votes
            cast". Abstentions are excluded here and only here.
        passed_361: FOR >= `ABSOLUTE_MAJORITY`. The threshold for the procedures
            that need an absolute majority of component members.
        passed_cast_majority: FOR > AGAINST. **Abstentions do not count toward
            either side**, so a text with 100 for, 90 against and 400
            abstentions carries. That is the EP's ordinary rule, not a
            simplification.
        by_group: group code -> its `GroupTally`, in group-code order.
        big_split_cells: how many groups split by more than 20%, NI excluded.
            Equal by construction to `evals.metrics.big_split_cells` over this
            vote's predictions.
        simulation: the underlying `VoteSimulation` — group lines, delegation
            stances, deliberation counters, profiles.
    """

    vote_id: int
    bill: BillContext
    roster: Roster
    predictions: list[Prediction]
    positions: dict[int, str]
    counts: dict[str, int]
    did_not_vote: int
    seats: int
    cast: int
    votes_cast: int
    passed_361: bool
    passed_cast_majority: bool
    by_group: dict[str, GroupTally] = field(default_factory=dict)
    big_split_cells: int = 0
    simulation: VoteSimulation | None = None

    def frame(self) -> pd.DataFrame:
        """This vote as a long-format prediction frame.

        Returns:
            `vote_id, member_id, group_code, predicted_position` — one row per
            present member. The shape `evals.metrics` takes, so
            a chamber result can be scored against a real roll call without any
            reshaping. Absent members are not rows: they cast nothing.
        """
        groups = {int(m["member_id"]): m["group_code"] for m in self.roster.members}
        return pd.DataFrame(
            [
                {
                    "vote_id": self.vote_id,
                    "member_id": member_id,
                    "group_code": groups.get(member_id, ""),
                    "predicted_position": position,
                }
                for member_id, position in sorted(self.positions.items())
            ],
            columns=["vote_id", "member_id", "group_code", "predicted_position"],
        )

    def render(self) -> str:
        """The tally as the block a human reads. Returns a string, prints nothing."""
        verdict = "CARRIED" if self.passed_cast_majority else "REJECTED"
        lines = [
            f"Vote {self.vote_id}: {self.bill.title[:70]}",
            f"  FOR {self.counts['FOR']:,}   AGAINST {self.counts['AGAINST']:,}   "
            f"ABSTENTION {self.counts['ABSTENTION']:,}   "
            f"did not vote {self.did_not_vote:,}   ({self.seats:,} seats)",
            f"  {verdict} on a majority of the votes cast "
            f"({self.counts['FOR']:,} v {self.counts['AGAINST']:,}); "
            f"absolute majority of {ABSOLUTE_MAJORITY} "
            f"{'reached' if self.passed_361 else 'not reached'}",
            f"  groups splitting by more than {BIG_SPLIT_THRESHOLD:.0%}: "
            f"{self.big_split_cells}",
        ]
        for code, tally in self.by_group.items():
            lines.append(
                f"    {code:<9} {tally.counts['FOR']:>3} / {tally.counts['AGAINST']:>3} "
                f"/ {tally.counts['ABSTENTION']:>3}  line {tally.modal_position or '-'}"
                f"  off-line {tally.off_line_share:.0%}"
                + ("  BIG SPLIT" if tally.big_split else "")
            )
        return "\n".join(lines)


def tally(
    positions: Mapping[int, str],
    roster: Roster,
    threshold: float = BIG_SPLIT_THRESHOLD,
) -> tuple[dict[str, int], dict[str, GroupTally], int]:
    """Count a set of cast positions into a chamber tally and per-group tallies.

    Pure arithmetic over already-decided positions: no model, no database, no
    money. Split out from `chamber_vote` so a caller that already has positions
    — a replay from a CSV, a hand-built scenario, `noise.py`'s perturbed draw —
    can count them the same way without pretending to simulate anything.

    Args:
        positions: member id -> FOR / AGAINST / ABSTENTION. Members absent from
            this mapping are treated as not voting. Any value outside the three
            positions raises rather than being silently dropped.
        roster: who was seated. Members in `positions` but not on the roster are
            ignored — they are nobody's vote.
        threshold: the off-line share that counts as a big split.

    Returns:
        `(counts, by_group, big_splits)` — chamber-wide counts keyed by position,
        group code -> `GroupTally` in group-code order, and how many non-NI
        groups exceeded `threshold`.

    Raises:
        ValueError: a value in `positions` is not one of the three positions.
    """
    bad = {p for p in positions.values() if p not in POSITIONS}
    if bad:
        raise ValueError(
            f"positions must be one of {POSITIONS}; got {sorted(bad)}. "
            "DID_NOT_VOTE is expressed by leaving a member out, not by a value."
        )

    # `seated_roster` already normalises a groupless vote row to NI; this
    # repeats the guard because tally() also takes hand-built rosters (tests,
    # future callers) and a None here means a TypeError in the sorted() below.
    groups = {
        int(m["member_id"]): (m["group_code"] or "NI") for m in roster.members
    }
    counts = {p: 0 for p in POSITIONS}
    per_group: dict[str, list[str]] = {code: [] for code in groups.values()}
    seats: dict[str, int] = {}
    for code in groups.values():
        seats[code] = seats.get(code, 0) + 1

    for member_id, position in positions.items():
        member_id = int(member_id)
        if member_id not in groups:
            continue
        counts[position] += 1
        per_group[groups[member_id]].append(position)

    # One tie-break, shared: the modal position per group comes from
    # `evals.tiebreak`, which delegates to `metrics.group_majorities`.
    rows = pd.DataFrame(
        [
            {"group_code": code, "position": position}
            for code, plist in per_group.items()
            for position in plist
        ],
        columns=["group_code", "position"],
    )
    modal: dict[str, str] = {}
    if not rows.empty:
        winners = modal_position(rows, ["group_code"])
        modal = dict(zip(winners["group_code"], winners["position"]))

    by_group: dict[str, GroupTally] = {}
    big_splits = 0
    for code in sorted(per_group):
        plist = per_group[code]
        cast = len(plist)
        line = modal.get(code)
        off = sum(1 for p in plist if p != line) if line is not None else 0
        share = off / cast if cast else 0.0
        is_split = code != "NI" and cast > 0 and share > threshold
        big_splits += int(is_split)
        by_group[code] = GroupTally(
            group_code=code,
            seats=seats.get(code, 0),
            counts={p: plist.count(p) for p in POSITIONS},
            did_not_vote=seats.get(code, 0) - cast,
            modal_position=line,
            off_line=off,
            off_line_share=share,
            big_split=is_split,
        )
    return counts, by_group, big_splits


# ---------------------------------------------------------------- the vote


def _as_group_lines(
    stances: Mapping[str, object], store: ProfileStore
) -> dict[str, GroupLine]:
    """Normalise announced stances into the `GroupLine` shape the predictor takes."""
    out: dict[str, GroupLine] = {}
    for code, stance in stances.items():
        if isinstance(stance, GroupLine):
            out[code] = stance
            continue
        position = str(stance).strip().upper()
        if position not in POSITIONS:
            raise ValueError(
                f"announced stance for {code!r} is {stance!r}; expected one of "
                f"{POSITIONS} or a GroupLine"
            )
        out[code] = GroupLine(
            group_code=code,
            group_label=store.group_labels.get(code, code),
            position=position,
        )
    return out


def chamber_vote(
    bill: BillContext,
    roster: Roster,
    config: EngineConfig,
    *,
    client,
    store: ProfileStore,
    conn: sqlite3.Connection,
    announced_stances: Mapping[str, object] | None = None,
    area: str | None = None,
    vote_id: int | None = None,
    on_prediction: Callable[[Prediction], None] | None = None,
) -> ChamberVote:
    """Put one text to the whole House and count the result.

    Every present member is predicted through the frozen predictor path —
    `simulate_vote`, and therefore `predict_member`, and therefore exactly the
    prompts the calibration was measured on. Nothing about how a member decides is
    re-implemented here;
    this function supplies the bill and the roster, and counts what comes back.

    Args:
        bill: the text before the House. Build it from a real vote with
            `build_bill_context_for_vote_id`, or hand in a negotiated state that
            has no database row at all.
        roster: who is seated, from `seated_roster`. Members marked absent are
            recorded as DID_NOT_VOTE and are never asked, so they cost nothing.
        config: the run's settings. `deliberate` and `delegations` select which
            predictor path each member gets.
        client: anything with an `OpenRouterClient`-shaped `chat()`.
        store: a loaded `ProfileStore`.
        conn: an open SQLite connection; must tolerate several threads when
            `config.concurrency` is above 1.
        announced_stances: group code -> `"FOR"` / `"AGAINST"` / `"ABSTENTION"`,
            or a ready-made `GroupLine` when the reasoning and expected dissent
            matter too. Groups named here skip their group-line call and are
            conditioned on the stance given; groups left out still deliberate
            normally. Requires `config.deliberate`.
        area: the OEIL top-level policy area, used to pick the area-specific
            history a member is shown. None means no area conditioning.
        vote_id: the id to stamp on the predictions. Defaults to the bill's own
            `vote_id`, which is the roster anchor for a real vote and a synthetic
            id for a negotiated state.
        on_prediction: called with each `Prediction` as it arrives.

    Returns:
        A `ChamberVote`.

    Raises:
        ValueError: `announced_stances` was given without `config.deliberate`
            (they would be silently ignored), or a stance is not a position.
        FatalLLMError: propagated unchanged from `simulate_vote` — no credit, bad
            key, or forbidden.

    Cost: one call per present member, plus `simulate_vote`'s deliberation calls
    for the groups whose line was not supplied. Cached prompts are free.
    """
    if announced_stances and not config.deliberate:
        raise ValueError(
            "announced_stances needs config.deliberate=True; without it members "
            "never see a group line and the stances would be silently ignored"
        )
    lines = (
        _as_group_lines(announced_stances, store) if announced_stances else None
    )
    stamped = int(vote_id if vote_id is not None else bill.vote_id)

    sim = simulate_vote(
        stamped,
        config,
        client=client,
        store=store,
        conn=conn,
        members=roster.present,
        vote_date=roster.vote_date,
        area=area,
        on_prediction=on_prediction,
        bill=bill,
        group_lines=lines,
    )

    positions = {int(p.member_id): p.predicted_position for p in sim.predictions}
    counts, by_group, big_splits = tally(positions, roster)
    cast = sum(counts.values())

    return ChamberVote(
        vote_id=stamped,
        bill=bill,
        roster=roster,
        predictions=sim.predictions,
        positions=positions,
        counts=counts,
        did_not_vote=len(roster.members) - cast,
        seats=len(roster.members),
        cast=cast,
        votes_cast=counts["FOR"] + counts["AGAINST"],
        passed_361=counts["FOR"] >= ABSOLUTE_MAJORITY,
        passed_cast_majority=counts["FOR"] > counts["AGAINST"],
        by_group=by_group,
        big_split_cells=big_splits,
        simulation=sim,
    )


__all__ = [
    "ABSOLUTE_MAJORITY",
    "CHAMBER_SEATS",
    "DID_NOT_VOTE",
    "GROUP_SEATS",
    "ChamberVote",
    "GroupTally",
    "Roster",
    "chamber_vote",
    "seated_roster",
    "tally",
]
