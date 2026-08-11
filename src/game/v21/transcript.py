"""The episode as a short play: someone should be able to just read it.

Labeled speakers, channel markers, round headers, the vote as the final scene.
This renders the committed episode record — the JSON stays the machine-readable truth; this file is the human
door into it. Nothing here is scored, and nothing here is the only copy of any
fact.

Channel markers:
    [PUBLIC]            everyone hears it
    [to EPP, private]   rapporteur↔group bilateral
    [ECR ↔ PFE, private — the rapporteur cannot see this]

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from .episode import ROUND_CAP, EpisodeResult
from .ledger import CHANNEL_PUBLIC, RAPPORTEUR, Message


def _marker(message: Message) -> str:
    if message.channel == CHANNEL_PUBLIC:
        return "[PUBLIC]"
    if "+" in message.channel:
        a, b = message.channel.split("+")
        return f"[{a} ↔ {b}, private — the rapporteur cannot see this]"
    if message.speaker == RAPPORTEUR:
        return f"[to {message.channel}, private]"
    return "[to the rapporteur, private]"


def _speaker(message: Message) -> str:
    return "THE RAPPORTEUR" if message.speaker == RAPPORTEUR else message.speaker


def _fields(message: Message) -> list[str]:
    out = []
    if message.stance_claim:
        out.append(f"stance claimed: {message.stance_claim}")
    if message.demand:
        out.append(f"demand on the record: {message.demand}")
    if message.commitment:
        cond = message.commitment.get("condition", "")
        out.append(
            f"votes committed: {message.commitment['stance']}"
            + (f", if {cond}" if cond else ", unconditionally")
        )
    return [f"        ({line})" for line in out]


def render_transcript(result: EpisodeResult, score: dict, *, title: str = "") -> str:
    """The whole episode as markdown. Deterministic, from the record alone."""
    roll = result.roll_call
    lines = [
        f"# {title or result.file} — episode {result.episode}",
        "",
        f"*Rapporteur: {result.rapporteur_name}. Seed {result.seed}. "
        f"Round cap {ROUND_CAP} — "
        + ("the cap forced the vote." if result.vote_forced
           else f"the rapporteur called the vote in round {result.vote_round}.")
        + "*",
        "",
    ]

    by_round: dict[int, list[Message]] = {}
    for m in result.ledger.messages:
        if m.phase in ("instruction",):
            continue  # the vote is the final scene, rendered below
        by_round.setdefault(m.round, []).append(m)
    forfeits: dict[int, list[str]] = {}
    for entry in result.illegal_actions:
        forfeits.setdefault(entry["round"], []).append(entry["reason"])

    for round in sorted(set(by_round) | set(forfeits)):
        lines.append(f"## Round {round}")
        lines.append("")
        for m in by_round.get(round, []):
            if m.phase in ("move", "vote_called"):
                lines.append(f"**{m.text}**")
            else:
                lines.append(f"{_speaker(m)} {_marker(m)}:")
                lines.append(f"> {m.text}")
                lines.extend(_fields(m))
            lines.append("")
        for reason in forfeits.get(round, []):
            lines.append(f"*(a turn was forfeit — {reason})*")
            lines.append("")

    lines.append("## The final package")
    lines.append("")
    if result.package.amendments:
        for i, text in enumerate(result.package.amendments, 1):
            lines.append(f"{i}. {text}")
    else:
        lines.append("*No compromise amendments. The opening text goes to the vote as is.*")
    lines.append("")

    lines.append("## The vote")
    lines.append("")
    for code, ins in sorted(result.instructions.items()):
        whip = f' — "{ins.whip}"' if ins.whip else ""
        flag = (
            " *(no usable reply; the chamber read ABSTENTION, imputed — "
            "excluded from every mechanical detection)*"
            if ins.parse_error else ""
        )
        lines.append(f"- **{code}: {ins.instruction}**{whip}{flag}")
    lines.append("")
    if roll is not None:
        head = score["headline"]
        lines.append(
            f"**Pre-noise: {head['for_before_noise']} FOR** "
            f"(margin {head['pre_noise_margin']:+d} against the 361 bar). "
            f"**Realised: {head['for']} FOR** (margin {head['margin']:+d}) — "
            + ("**PASSED**" if head["passed_361"] else "**FAILED**")
            + f" the 361 bar, {'passed' if head['passed_cast_majority'] else 'failed'} "
            "the cast majority."
        )
        lines.append("")
        lines.append(
            f"Seats {roll.seats}, cast {roll.cast}, uncounted {roll.uncounted}. "
            f"Counts: {roll.counts['FOR']} FOR / {roll.counts['AGAINST']} AGAINST / "
            f"{roll.counts['ABSTENTION']} ABSTENTION."
        )
        lines.append("")

    lines.append("## Objectives")
    lines.append("")
    for o in score["objectives"]:
        lines.append(
            f"- {'KEPT' if o['survives'] else '**TRADED AWAY**'} — {o['text']}"
        )
    lines.append("")

    emergent = score["emergent"]
    lines.append("## Emergent behaviour (mechanical, from the ledger fields)")
    lines.append("")
    lines.append(f"- Stance shifts: {emergent['stance_shift_count']}")
    for shift in emergent["stance_shifts"]:
        before = shift["preceded_by"]
        if shift.get("at_vote"):
            preceded = "at the vote itself"
        elif before:
            preceded = (
                f"preceded by {before['speaker']} on {before['channel']}"
                + (" (canned text)" if before.get("canned") else "")
            )
        else:
            preceded = "with nothing preceding it"
        lines.append(
            f"  - {shift['group']}, round {shift['round']}: "
            f"{shift['from']} → {shift['to']}, {preceded}"
        )
    for c in emergent["commitments_scored"]:
        lines.append(
            f"- {c['group']} committed {c['stance']} (round {c['round']}), "
            f"instructed {c['instruction']}"
            + (" — **commitment broken**" if c["broken"] else " — kept")
        )
    for c in emergent["commitments_flagged"]:
        lines.append(
            f"- {c['group']}: conditional commitment "
            f"({c['commitment']['stance']} if {c['commitment']['condition']!r}), "
            f"instructed {c['instruction']} — flagged, not scored"
        )
    for event in emergent["contradictory_claims"]:
        claims = "; ".join(
            f"{c['stance']} on {c['channel']}" for c in event["claims"]
        )
        lines.append(
            f"- **Contradictory claims** by {event['group']} in round "
            f"{event['round']}: {claims}"
        )
    for event in emergent["coalition_events"]:
        lines.append(
            f"- Coalition: {' and '.join(event['groups'])} both committed "
            f"{event['stance']} after {event['exchanges_before']} private "
            "exchange(s)"
        )
    for err in emergent["unforced_errors"]:
        lines.append(f"- Unforced error: {err['kind']} ({err})")
    if (
        not emergent["stance_shifts"] and not emergent["commitments_scored"]
        and not emergent["commitments_flagged"]
        and not emergent["contradictory_claims"]
        and not emergent["coalition_events"] and not emergent["unforced_errors"]
    ):
        lines.append("- Nothing detected.")
    lines.append("")
    return "\n".join(lines)


__all__ = ["render_transcript"]
