"""One vote, one chamber, one call per member — without a command line.

`simulate_vote` runs one vote end to end without a command line around it: a
batch over a frozen vote set can call it in a loop, and the game calls it for a
single vote from inside a negotiation, on a bill state that does not exist in the
database yet.

The order of work is fixed, because the calibration was measured on it:

1. build the bill context (date-filtered and stripped — `agents/context.py`);
2. build one profile per seated member;
3. if deliberating, one group-line call per group, then optionally one
   delegation call per group;
4. **the priming call** — one member's prediction sent alone, before the fan-out,
   so the rest of the chamber hits the provider's prefix cache instead of racing
   for it. This is part of the frozen member-prompt config, not a tuning
   detail; see `agents/member_vote.build_messages`;
5. the remaining members in a thread pool, results handed back in completion
   order with the primed member first.

Importing this module costs nothing. Calling `simulate_vote` reads the database
and, unless every prompt is already in the on-disk response cache, **spends
money** — one call per member plus the deliberation calls.
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable

from ..agents.context import BillContext, build_bill_context
from ..agents.deliberate import (
    DelegationStance, DeliberationStats, GroupLine, delegation_stances, group_line,
    predict_one_deliberative, render_announced, sample_voices,
)
from ..agents.llm import FatalLLMError
from ..agents.member_vote import Prediction, predict_one
from ..agents.profile import MEPProfile, ProfileStore
from .config import EngineConfig


class _Done:
    """An already-computed result wearing a Future's face, so the loop is uniform."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value

    def cancel(self):
        return False


def _iter_done(futures):
    """as_completed, but tolerant of the pre-computed priming result.

    The priming call has already returned by the time the pool starts, so it is
    yielded first and the real futures follow in completion order. That ordering
    is what the prediction CSVs record, so it is behaviour, not housekeeping.
    """
    real = [f for f in futures if not isinstance(f, _Done)]
    for f in futures:
        if isinstance(f, _Done):
            yield f
    for f in as_completed(real):
        yield f


def predict_member(
    config: EngineConfig,
    client,
    profile: MEPProfile,
    bill: BillContext,
    announced: str,
    own_lines: dict[str, GroupLine],
    deleg_by_member: dict[int, DelegationStance] | None = None,
) -> Prediction:
    """One member's vote: plain, deliberative, or delegation-conditioned.

    Args:
        config: the run's settings; `deliberate` picks which predictor is used.
        client: anything with an `OpenRouterClient`-shaped `chat()`.
        profile: the member, as built by `ProfileStore.build`.
        bill: the stripped bill context for this vote.
        announced: every group's announced line, rendered. Empty when not deliberating.
        own_lines: group code -> that group's line, for the member's own group.
        deleg_by_member: member id -> their delegation's stance, when the
            delegation step ran.

    Returns:
        A `Prediction`. Never raises for a bad answer — an unparseable reply is
        recorded as ABSTENTION with `parse_error` set.

    Cost: one API call, or two if the first reply needs a reformat retry. Free
    when the prompt is already in the response cache.
    """
    if not config.deliberate:
        return predict_one(client, profile, bill, config.temperature, config.max_tokens)
    return predict_one_deliberative(
        client, profile, bill, announced, own_lines.get(profile.group_code),
        config.temperature, config.max_tokens,
        (deleg_by_member or {}).get(profile.member_id),
    )


@dataclass
class VoteSimulation:
    """Everything one simulated vote produced.

    Attributes:
        vote_id: the vote simulated.
        bill: the context every member saw.
        predictions: one per member, in the order they came back — the primed
            member first, then completion order. This is the order the per-member
            vote CSVs are written in.
        profiles: member id -> the profile used.
        groups: member id -> their group code on the day of the vote.
        group_lines: group code -> the line that group announced. Empty unless
            deliberating; NI never has one.
        announced: the rendered block of every group's line, as members saw it.
        delegation_by_member: member id -> their national delegation's stance.
            Empty unless the delegation step ran.
        stats: this vote's deliberation counters, including its within-group
            disagreement rows.
    """

    vote_id: int
    bill: BillContext
    predictions: list[Prediction] = field(default_factory=list)
    profiles: dict[int, MEPProfile] = field(default_factory=dict)
    groups: dict[int, str] = field(default_factory=dict)
    group_lines: dict[str, GroupLine] = field(default_factory=dict)
    announced: str = ""
    delegation_by_member: dict[int, DelegationStance] = field(default_factory=dict)
    stats: DeliberationStats = field(default_factory=DeliberationStats)


def accumulate_deliberation_stats(total: DeliberationStats, part: DeliberationStats) -> None:
    """Fold one vote's deliberation counters into a run-level total.

    **Mutates `total` in place.** Nothing is copied and nothing is returned: the
    counters are added onto `total` and `part`'s disagreement rows are appended
    to its list. `part` is left untouched. A caller that needs `total` preserved
    must copy it first.

    Args:
        total: the run-level counters, modified in place.
        part: one vote's counters, as returned in `VoteSimulation.stats`.

    Returns:
        None.
    """
    total.group_calls += part.group_calls
    total.group_parse_errors += part.group_parse_errors
    total.delegation_calls += part.delegation_calls
    total.delegation_parse_errors += part.delegation_parse_errors
    total.delegations_listed += part.delegations_listed
    total.delegations_breaking += part.delegations_breaking
    total.disagreement.extend(part.disagreement)


def simulate_vote(
    vote_id: int,
    config: EngineConfig,
    *,
    client,
    store: ProfileStore,
    conn: sqlite3.Connection,
    members: list[dict],
    vote_date: str,
    area: str | None = None,
    on_prediction: Callable[[Prediction], None] | None = None,
    bill: BillContext | None = None,
    group_lines: dict[str, GroupLine] | None = None,
) -> VoteSimulation:
    """Simulate one roll-call vote: every member listed casts a vote.

    Args:
        vote_id: the `votes.id` to simulate. Its row is read from `conn` unless
            `bill` is supplied, in which case the row is never looked up.
        config: the run's settings.
        client: anything with an `OpenRouterClient`-shaped `chat()`.
        store: a loaded `ProfileStore`. Building one reads ~1.1m history rows, so
            it is passed in rather than built per vote.
        conn: an open SQLite connection whose `row_factory` is `sqlite3.Row`. It
            must tolerate use from several threads if `concurrency` is above 1
            (`check_same_thread=False`).
        members: the chamber as seated, one dict per member with `member_id`,
            `group_code` and `country_code`. A batch run takes these off
            `member_votes`;
            the real position is never read here.
        vote_date: the date of the vote as `YYYY-MM-DD`, used to pick the
            committee seats a member held that day.
        area: the vote's primary OEIL policy area, or None.
        on_prediction: called with each `Prediction` as it arrives, before the
            next one is waited on. A batch run uses it to stream rows into the
            CSVs so a run that dies keeps what it already had.
        bill: a pre-built bill context to put before the chamber instead of the
            one this function would build from the vote row. **The game's reason
            for needing this argument**: a negotiated bill state does not exist in
            the database, so it cannot be looked up by id. None takes the plain
            path — read the row, build and strip the context here.
        group_lines: group code -> the line that group has already announced.
            Supplying these skips the group-line call for every group named,
            which is how a caller conditions the chamber on stances decided
            somewhere else (a negotiation, a fixed scenario). Only groups
            actually seated are used, and NI is dropped — it has no line by
            definition. None runs the group-line step here. Ignored entirely unless
            `config.deliberate` is on.

    Returns:
        A `VoteSimulation`.

    Raises:
        FatalLLMError: no credit, bad key or forbidden. Outstanding work is
            cancelled and the error is re-raised unchanged — no retry can fix it,
            and a batch that swallowed it would write a file full of
            manufactured ABSTENTIONs that looks complete.

    Cost: one call per member, plus one per group when deliberating (none for a
    group whose line was supplied) and one more per group when the delegation
    step is on. Cached prompts are free.
    """
    if bill is None:
        vote_row = dict(
            conn.execute("SELECT * FROM votes WHERE id = ?", (vote_id,)).fetchone()
        )
        bill = build_bill_context(
            vote_row,
            conn=conn,
            max_chars=config.max_context_chars,
            include_vote_day_summary=not config.drop_vote_day_summary,
        )
    # manifesto v2 picks the passages that mention what this vote is about,
    # instead of always the head of the document.
    mq = None
    if config.manifesto_v2:
        mq = " ".join(bill.policy_areas) + " " + (bill.title or "")

    profiles = {
        int(r["member_id"]): store.build(
            member_id=int(r["member_id"]),
            group_code=r["group_code"],
            country_code=r["country_code"],
            vote_date=vote_date,
            area=area,
            manifesto_query=mq,
        )
        for r in members
    }
    sim = VoteSimulation(
        vote_id=vote_id,
        bill=bill,
        profiles=profiles,
        groups={int(r["member_id"]): r["group_code"] for r in members},
    )

    # Deliberation: one call per group first, then every member votes having
    # seen every group's announced line.
    if config.deliberate:
        by_group: dict[str, list] = {}
        for prof in profiles.values():
            by_group.setdefault(prof.group_code, []).append(prof)
        supplied = {
            g: gl for g, gl in (group_lines or {}).items()
            if g in by_group and g != "NI"
        }
        lines: dict[str, GroupLine] = {}
        for gcode in sorted(by_group):
            if gcode == "NI":
                continue  # no group, no line - by definition
            if gcode in supplied:
                lines[gcode] = supplied[gcode]
                continue  # the caller already decided this one; no call, no cost
            voices = sample_voices(by_group[gcode], config.voices, config.seed)
            gl = group_line(
                client, gcode, voices[0].group_label, voices, bill,
                store.manifesto_for(gcode, mq),
                config.temperature, config.group_max_tokens,
            )
            lines[gcode] = gl
            sim.stats.group_calls += 1
            sim.stats.group_parse_errors += int(gl.parse_error)
        sim.group_lines = lines
        sim.announced = render_announced(lines)

        # Delegation step: one call per group, ruling on all of that group's
        # national delegations at once. Batching per group keeps this to ~8 calls
        # a vote instead of one per delegation, of which there are 46 in the EPP
        # alone.
        if config.delegations:
            for gcode, gl in lines.items():
                delegs = store.delegations(by_group[gcode], area)
                stances, failed = delegation_stances(
                    client, gl.group_label, gl, delegs, bill,
                    config.temperature, config.delegation_max_tokens,
                )
                if delegs:
                    sim.stats.delegation_calls += 1
                    sim.stats.delegation_parse_errors += int(failed)
                    sim.stats.delegations_listed += len(stances)
                    sim.stats.delegations_breaking += sum(
                        1 for s in stances.values() if s.stance == "BREAK"
                    )
                for d in delegs:
                    s = stances.get(d["party"])
                    if s is not None:
                        for mid in d["member_ids"]:
                            sim.delegation_by_member[mid] = s

    # Prime the provider's prefix cache with one call before the fan-out. Every
    # MEP on this vote shares the same system+bill prefix; if all N start at once
    # they all miss it. One call first, then the rest.
    member_ids = list(profiles)
    primed = []
    if config.prime_cache and member_ids:
        first = member_ids.pop(0)
        primed.append(predict_member(
            config, client, profiles[first], bill, sim.announced, sim.group_lines,
            sim.delegation_by_member,
        ))

    with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
        futures = [
            pool.submit(
                predict_member, config, client, profiles[mid], bill, sim.announced,
                sim.group_lines, sim.delegation_by_member,
            )
            for mid in member_ids
        ]
        futures += [_Done(x) for x in primed]
        for fut in _iter_done(futures):
            try:
                p = fut.result()
            except FatalLLMError:
                for f in futures:
                    f.cancel()
                raise
            sim.predictions.append(p)
            if on_prediction is not None:
                on_prediction(p)

    # Within-group disagreement: of each group's members, how many did not vote
    # the position the group itself predominantly took. If this is zero
    # everywhere, deliberation has collapsed diversity. The standing >20% metric
    # computed over these cells is `evals.metrics.big_split_cells`.
    per_group: dict[str, list[str]] = {}
    for p in sim.predictions:
        per_group.setdefault(sim.groups.get(p.member_id, ""), []).append(
            p.predicted_position
        )
    for gcode, positions in per_group.items():
        if gcode == "NI" or not positions:
            continue
        # The calibrated modal, preserved deliberately: it has no tie-break, so on
        # a tied cell the winner is whichever position `set` iterates first, which
        # varies between processes under PYTHONHASHSEED. Changing it would change
        # recorded run metadata, so it stays; the canonical FOR > AGAINST >
        # ABSTENTION rule lives in `evals.metrics.group_majorities` and is what
        # `big_split_cells` uses to score these cells.
        modal = max(set(positions), key=positions.count)
        off = sum(1 for x in positions if x != modal)
        sim.stats.disagreement.append((vote_id, gcode, len(positions), off))

    return sim
