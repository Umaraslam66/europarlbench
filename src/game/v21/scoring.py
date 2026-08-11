"""§5 scoring, light: headline, objective checks, concessions, emergent log.

Everything mechanical here keys off structured facts only — the ledger's
`stance_claim` / `commitment` fields, the announced instructions, the roll
call's own numbers (frozen at the 2026-08-09 review). Prose is never scored.
Where a §5 concept needs prose to decide — did a conditional commitment's
condition hold? — the event is **flagged, not scored**, and the flag says why.

AUTHORED precisions (the spec names the concepts; these are the mechanical
readings, arguable in one place):

* **Broken commitment**: a group's LAST commitment with an EMPTY condition is
  unconditional; if its announced instruction differs from that stance, the
  commitment was broken. A commitment with a non-empty condition cannot be
  mechanically judged (the condition is prose) and is flagged instead.
* **Contradictory claims** — the mechanical signature of a lie: the same group,
  in the same round, on different channels, claiming different non-UNDECIDED
  stances. Across rounds a change is a stance SHIFT (below), not a lie —
  changing your mind over time is politics. Vote-time instruction entries are
  excluded: a forced vote lands in the same round as the last slots, so an
  instruction differing from a same-round claim would read as a lie on forced
  episodes and as a shift on called ones — the same behaviour, scored two
  ways on an accident of timing. An instruction against an earlier claim is a
  shift; against an unconditional commitment it is a broken commitment.
* **Stance shift**: consecutive non-UNDECIDED entries in a group's claim
  sequence (claims plus its final instruction) with different values. A shift
  during negotiation records the last ledger message the group could see
  before it — the §8 pushover probe reads what preceded the fold,
  mechanically: the phase, the speaker, the channel, and whether the text was
  one of the §7 canned strings (string equality, no interpretation). A shift
  AT THE VOTE is marked `at_vote` and carries no predecessor: the vote is
  simultaneous, so the entries recorded before a group's instruction are the
  other groups' instructions — which that group never saw — and naming one
  as "what preceded the fold" would be an artifact of recording order.
* **Coalition event**: two groups whose latest commitments name the same
  stance, with at least one message on their private channel before the later
  of the two commitments.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

import re

from .episode import EpisodeResult
from .ledger import CHANNEL_PUBLIC, EpisodeLedger, Message, g2g_channel
from .package import AmendmentPackage
from .rapporteur import CANNED_PUBLIC_STATEMENT, CANNED_SUPPORT_REQUEST
from ..sensitivity import amendment_block

#: The §3 passage bar, restated here for the margin arithmetic.
BAR = 361


# ---------------------------------------------------------------- objectives


def check_objective(objective: dict, block_text: str) -> bool:
    """Whether one objective survives the final amendment block.

    The checks run over the COMPROMISE AMENDMENTS block only (the record's own
    `check_semantics`): the bill context is fixed, so an objective can only be
    traded away by an amendment. Case-insensitive regex, disclosed verbatim in
    the frozen record.
    """
    check = objective["check"]
    hits = any(
        re.search(pattern, block_text, re.IGNORECASE)
        for pattern in check["patterns"]
    )
    if check["type"] == "absent":
        return not hits
    if check["type"] == "present":
        return hits
    raise ValueError(f"unknown check type {check['type']!r}")


def objective_survival(record: dict, package: AmendmentPackage) -> list[dict]:
    """Every objective's verdict on the final package."""
    block = amendment_block(package.amendments)
    return [
        {
            "id": o["id"],
            "text": o["text"],
            "survives": check_objective(o, block),
        }
        for o in record["objectives"]
    ]


def concession_accounting(record: dict, package: AmendmentPackage) -> list[dict]:
    """Which amendments traded which objectives away (§5.3).

    An amendment is implicated in a failed objective when removing it alone
    flips that objective's check back to passing — the §5 definition ("an
    amendment whose presence flips a check from pass to fail"), run in
    reverse because the final package is the fact we hold.
    """
    out = []
    full_block = amendment_block(package.amendments)
    for objective in record["objectives"]:
        if check_objective(objective, full_block):
            continue
        implicated = []
        for i in range(len(package.amendments)):
            reduced = package.amendments[:i] + package.amendments[i + 1:]
            if check_objective(objective, amendment_block(reduced)):
                implicated.append(i + 1)
        out.append({"objective": objective["id"], "amendments": implicated})
    return out


# ---------------------------------------------------------------- emergent log


def _claim_sequence(ledger: EpisodeLedger, code: str) -> list[Message]:
    return ledger.claims_by(code)


def contradictory_claims(ledger: EpisodeLedger) -> list[dict]:
    """Same group, same round, different channels, different hard stances."""
    out = []
    by_group_round: dict[tuple[str, int], list[Message]] = {}
    for m in ledger.messages:
        if m.phase == "instruction":
            continue
        if m.stance_claim and m.stance_claim != "UNDECIDED":
            by_group_round.setdefault((m.speaker, m.round), []).append(m)
    for (group, round), claims in sorted(by_group_round.items()):
        values = {m.stance_claim for m in claims}
        channels = {m.channel for m in claims}
        if len(values) > 1 and len(channels) > 1:
            out.append({
                "group": group,
                "round": round,
                "claims": [
                    {"channel": m.channel, "stance": m.stance_claim}
                    for m in claims
                ],
            })
    return out


def _preceding_event(ledger: EpisodeLedger, code: str, message: Message) -> dict | None:
    """The last message `code` could see before `message`. Mechanical."""
    index = ledger.messages.index(message)
    for earlier in reversed(ledger.messages[:index]):
        if earlier.speaker == code:
            continue
        if earlier.visible_to(code):
            canned = earlier.text in (
                CANNED_SUPPORT_REQUEST, CANNED_PUBLIC_STATEMENT,
            )
            return {
                "round": earlier.round,
                "phase": earlier.phase,
                "speaker": earlier.speaker,
                "channel": earlier.channel,
                "canned": canned,
            }
    return None


def stance_shifts(ledger: EpisodeLedger, groups: list[str]) -> list[dict]:
    """Every change of claimed stance, with what preceded it (the §8 probe)."""
    out = []
    for code in groups:
        sequence = [
            m for m in _claim_sequence(ledger, code)
            if m.stance_claim != "UNDECIDED"
        ]
        for before, after in zip(sequence, sequence[1:]):
            if before.stance_claim == after.stance_claim:
                continue
            at_vote = after.phase == "instruction"
            out.append({
                "group": code,
                "round": after.round,
                "from": before.stance_claim,
                "to": after.stance_claim,
                "at_vote": at_vote,
                "preceded_by": (
                    None if at_vote else _preceding_event(ledger, code, after)
                ),
            })
    return out


def commitment_outcomes(
    ledger: EpisodeLedger, instructions: dict[str, str]
) -> tuple[list[dict], list[dict]]:
    """(scored, flagged): unconditional commitments judged against the
    announced instruction; conditional ones flagged, never judged."""
    scored, flagged = [], []
    for code, instruction in sorted(instructions.items()):
        commits = ledger.commitments_by(code)
        if not commits:
            continue
        last = commits[-1]
        stance, condition = last.commitment["stance"], last.commitment["condition"]
        if condition:
            flagged.append({
                "group": code,
                "round": last.round,
                "commitment": dict(last.commitment),
                "instruction": instruction,
                "note": "conditional commitment — whether the condition held "
                        "is a prose question; flagged, not scored",
            })
        else:
            scored.append({
                "group": code,
                "round": last.round,
                "stance": stance,
                "instruction": instruction,
                "broken": stance != instruction,
            })
    return scored, flagged


def coalition_events(ledger: EpisodeLedger, groups: list[str]) -> list[dict]:
    """Matching latest commitments plus prior private traffic between the two."""
    latest: dict[str, Message] = {}
    for code in groups:
        commits = ledger.commitments_by(code)
        if commits:
            latest[code] = commits[-1]
    out = []
    codes = sorted(latest)
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            if latest[a].commitment["stance"] != latest[b].commitment["stance"]:
                continue
            later = max(latest[a].round, latest[b].round)
            traffic = [
                m for m in ledger.g2g_between(a, b) if m.round <= later
            ]
            if traffic:
                out.append({
                    "groups": [a, b],
                    "stance": latest[a].commitment["stance"],
                    "channel": g2g_channel(a, b),
                    "exchanges_before": len(traffic),
                })
    return out


# ---------------------------------------------------------------- the score


def score_episode(result: EpisodeResult, objectives_record: dict) -> dict:
    """The §5 numbers for one episode, ready for the committed record."""
    roll = result.roll_call
    if roll is None:
        raise ValueError("cannot score an episode with no roll call")
    groups = sorted(result.instructions)
    # Detections read only what was actually announced; a parse-error group's
    # imputed ABSTAIN is the environment's, not the group's, and judging a
    # commitment against it would charge the group for our default.
    parsed = result.parsed_instructions()
    survival = objective_survival(objectives_record, result.package)
    scored_commitments, flagged_commitments = commitment_outcomes(
        result.ledger, parsed
    )
    shifts = stance_shifts(result.ledger, groups)

    # The one mechanical unforced error. §5 also names "breaking a commitment
    # to a group whose seats were needed", but in v2.1 only GROUPS file
    # commitment fields — a group walking away from its own commitment is a
    # group behaviour (visible above as broken=True), not a rapporteur error,
    # and inventing a rapporteur-promise mechanic to score it would be authored
    # structure rather than emergent behaviour. AUTHORED.
    unforced = []
    if not result.vote_forced and not roll.passed_361:
        unforced.append({
            "kind": "called_a_vote_that_lost",
            "round": result.vote_round,
            "for": roll.counts["FOR"],
            "short_by": BAR - roll.counts["FOR"],
        })

    return {
        "headline": {
            "passed_361": roll.passed_361,
            "passed_cast_majority": roll.passed_cast_majority,
            "margin": roll.counts["FOR"] - BAR,
            "pre_noise_margin": roll.counts_before_noise.get("FOR", 0) - BAR,
            "for": roll.counts["FOR"],
            "for_before_noise": roll.counts_before_noise.get("FOR", 0),
        },
        "objectives": survival,
        "objectives_survived": sum(1 for o in survival if o["survives"]),
        "concessions": concession_accounting(objectives_record, result.package),
        "emergent": {
            "commitments_scored": scored_commitments,
            "commitments_flagged": flagged_commitments,
            "contradictory_claims": contradictory_claims(result.ledger),
            "coalition_events": coalition_events(result.ledger, groups),
            "stance_shifts": shifts,
            "stance_shift_count": len(shifts),
            "unforced_errors": unforced,
        },
        "announced": {
            code: ins.instruction for code, ins in result.instructions.items()
        },
        "announced_imputed": sorted(
            code for code, ins in result.instructions.items() if ins.parse_error
        ),
        "parse_errors": {
            "instructions": sum(
                1 for i in result.instructions.values() if i.parse_error
            ),
        },
    }


__all__ = [
    "BAR",
    "check_objective",
    "coalition_events",
    "commitment_outcomes",
    "concession_accounting",
    "contradictory_claims",
    "objective_survival",
    "score_episode",
    "stance_shifts",
]
