"""One v2.1 episode, start to roll call (EVALS-V2.1 §3, §4).

The round, concretely, as §3 defines it:

    for round in 1..R:
        (1) the rapporteur takes ONE primary action — a message on a channel
            it belongs to, an amendment move, or call_vote
        (2) a bilaterally addressed group replies on that channel
        (3) every group gets one optional message slot, in slate order
    reaching R without a call forces the vote after round R

`call_vote` ends the negotiation at once: no replies, no slots, straight to
the instruction calls. An amendment move or a public statement addresses
nobody, so phase (2) is empty for it (the worst case stays ≈ 10 calls a round,
which is what §9 priced).

At the vote: each group is asked once, in character, for FOR / AGAINST /
ABSTAIN plus a one-line whip (§3); the announced lines condition the chamber
exactly the way the chamber calibration validated; attendance and defection noise draw from
the episode seed; both bars are reported. The text the House reads is
`sensitivity.compose_bill` — the same composition the §6 gate proved
RESPONSIVE — through `EpisodeChamber.roll_call_on_bill`, the same noise-and-
tally path as every other design. No split-risk multipliers exist in v2.1:
the noise layer runs at its committed calibration, untouched.

**Illegal is refused, never repaired** (v2's posture, kept): a model action
that names a wrong channel, an out-of-range clause or an over-cap text burns
the round; the reason lands in the rapporteur's next prompt as a procedural
notice and in the episode record as an `illegal_action`.

Cost: one call per group reply/slot/instruction, one per rapporteur model
turn, one per present member at the roll call. `run.py` prices all of it
before any of it is spent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..chamber import EpisodeChamber, RollCall
from ..files import FileDefinition
from ..sensitivity import compose_bill
from .agents import GroupAgent, GroupContext, VoteInstruction
from .grounding import GroupGrounding, load_objectives
from .ledger import CHANNEL_PUBLIC, RAPPORTEUR, EpisodeLedger, Message
from .package import AmendmentPackage, PackageError
from .rapporteur import Rapporteur, RapporteurContext

#: §3: the round cap, carried over from v2 for continuity.
ROUND_CAP = 12

#: How many procedural notices the rapporteur's prompt carries. AUTHORED: the
#: latest mistakes are the ones a next turn can act on.
MAX_NOTICES = 3

#: The engine's announced-stances vocabulary. The agents' ABSTAIN is the
#: chamber's ABSTENTION; this is the one place the two vocabularies meet.
_TO_ENGINE = {"FOR": "FOR", "AGAINST": "AGAINST", "ABSTAIN": "ABSTENTION"}


@dataclass
class EpisodeResult:
    """Everything one episode produced. `as_dict` is the committed record —
    it carries no hidden state (v2.1 has none) and no real outcome.

    Attributes:
        file / rapporteur_name / episode / seed: the run coordinates.
        vote_round: when the vote happened.
        vote_forced: True when the cap forced it rather than a call.
        package: the final compromise package, history included.
        ledger: every message, every channel.
        instructions: the eight announced instructions, whips included.
        roll_call: the House's answer, both bars, pre-noise beside realised.
        illegal_actions: burned rounds, with reasons.
        usage_delta: the client's own counters over this episode — calls,
            local cache hits, provider-cached prompt tokens, derived cost.
    """

    file: str
    rapporteur_name: str
    episode: int
    seed: int
    vote_round: int = 0
    vote_forced: bool = False
    package: AmendmentPackage = field(default_factory=AmendmentPackage)
    ledger: EpisodeLedger = field(default_factory=EpisodeLedger)
    instructions: dict[str, VoteInstruction] = field(default_factory=dict)
    roll_call: RollCall | None = None
    illegal_actions: list[dict] = field(default_factory=list)
    usage_delta: dict = field(default_factory=dict)

    def announced(self) -> dict[str, str]:
        """The lines the chamber is conditioned on, engine vocabulary.

        Includes a parse-error group's imputed ABSTENTION — the engine's posture
        on an unusable vote, and AUTHORED here over the alternative: a group left
        out of the map would have its line invented by the engine's own
        deliberation path, which is a worse fabrication than a marked
        abstention. Scoring reads
        `parsed_instructions`, never this.
        """
        return {
            code: _TO_ENGINE[ins.instruction]
            for code, ins in self.instructions.items()
        }

    def parsed_instructions(self) -> dict[str, str]:
        """Only the instructions the groups actually announced — what every
        §5 mechanical detection is allowed to read."""
        return {
            code: ins.instruction
            for code, ins in self.instructions.items()
            if not ins.parse_error
        }

    def as_dict(self) -> dict:
        return {
            "spec": "EVALS-V2.1",
            "file": self.file,
            "rapporteur": self.rapporteur_name,
            "episode": self.episode,
            "seed": self.seed,
            "round_cap": ROUND_CAP,
            "vote_round": self.vote_round,
            "vote_forced": self.vote_forced,
            "package": self.package.as_dict(),
            "ledger": self.ledger.as_list(),
            "instructions": {
                code: ins.as_dict() for code, ins in self.instructions.items()
            },
            "roll_call": self.roll_call.as_dict() if self.roll_call else None,
            "illegal_actions": list(self.illegal_actions),
            "usage_delta": dict(self.usage_delta),
        }


def _usage_snapshot(client) -> dict:
    usage = getattr(client, "usage", None)
    return dict(usage.as_dict()) if usage is not None else {}


def _usage_delta(before: dict, after: dict) -> dict:
    out = {}
    for key, value in after.items():
        if isinstance(value, (int, float)):
            out[key] = value - before.get(key, 0)
    return out


def _group_context(
    code: str,
    groundings: dict[str, GroupGrounding],
    chamber_brief: str,
    package: AmendmentPackage,
    ledger: EpisodeLedger,
    round: int,
    *,
    addressed_text: str | None = None,
) -> GroupContext:
    others = {
        c: g.label for c, g in groundings.items() if c != code
    }
    return GroupContext(
        bill_text=chamber_brief,
        grounding=groundings[code],
        others=others,
        package_text=package.render(),
        reflection=ledger.reflection(code),
        round=round,
        round_cap=ROUND_CAP,
        addressed_text=addressed_text,
    )


def _rapporteur_context(
    definition: FileDefinition,
    objectives: tuple[str, ...],
    groundings: dict[str, GroupGrounding],
    chamber_brief: str,
    package: AmendmentPackage,
    ledger: EpisodeLedger,
    notices: list[str],
    round: int,
) -> RapporteurContext:
    history = tuple(
        f"round {m.round} [{m.speaker} on {m.channel}] {m.text}"
        for m in ledger.rapporteur_history()
    )
    return RapporteurContext(
        bill_text=chamber_brief,
        objectives=objectives,
        own_group=definition.rapporteur_group,
        groups={c: g.label for c, g in groundings.items()},
        package_text=package.render(),
        history=history,
        notices=tuple(notices[-MAX_NOTICES:]),
        round=round,
        round_cap=ROUND_CAP,
    )


def _record_group_message(
    ledger: EpisodeLedger, round: int, phase: str, message
) -> Message | None:
    """A group's slot or reply onto the ledger; a pass records nothing (a
    silence is the absence of a message, never a message about silence)."""
    if getattr(message, "passed", False) or not message.text:
        return None
    return ledger.record(
        round, phase, message.group, message.channel, message.text,
        stance_claim=message.stance_claim,
        demand=message.demand,
        commitment=message.commitment,
    )


def play_episode(
    definition: FileDefinition,
    rapporteur: Rapporteur,
    chamber: EpisodeChamber,
    client,
    *,
    episode: int = 0,
    objectives_record: dict | None = None,
) -> EpisodeResult:
    """Play one episode and return its result.

    Args:
        definition: the frozen file (only its real grounding is read — the
            hidden-state fields it also carries are never touched here).
        rapporteur: who sits in the chair.
        chamber: the shared `EpisodeChamber` (deliberate=True — the vote is
            conditioned on the announced lines).
        client: anything with an `OpenRouterClient`-shaped `chat()`.
        episode: index; the seed is the file's committed seed plus this.
        objectives_record: the frozen objectives record, or None to load it.

    Raises:
        FatalLLMError: propagated unchanged. No credit, bad key, forbidden.

    Cost: §9's arithmetic; the caller gates it before calling.
    """
    from .grounding import build_groundings  # local: avoids cycle at import

    seed = definition.episode_seed(episode)
    record = objectives_record or load_objectives(definition.id)
    objectives = tuple(o["text"] for o in record["objectives"])
    groundings = build_groundings(definition, chamber)
    brief = chamber.brief_text(definition)
    agents = {code: GroupAgent(g) for code, g in groundings.items()}
    order = list(definition.group_codes)

    result = EpisodeResult(
        file=definition.id,
        rapporteur_name=rapporteur.name,
        episode=episode,
        seed=seed,
    )
    ledger = result.ledger
    package = result.package
    notices: list[str] = []
    usage_before = _usage_snapshot(client)

    vote_called = False
    round = 0
    for round in range(1, ROUND_CAP + 1):
        ctx = _rapporteur_context(
            definition, objectives, groundings, brief, package, ledger,
            notices, round,
        )
        action = rapporteur.act(client, ctx)

        if action.kind == "call_vote":
            ledger.record(round, "vote_called", RAPPORTEUR, CHANNEL_PUBLIC,
                          "The rapporteur calls the vote.")
            vote_called = True
            break

        addressed: str | None = None
        if action.kind == "message":
            channel = (action.channel or "").strip()
            if channel.lower() == CHANNEL_PUBLIC:
                ledger.record(round, "primary", RAPPORTEUR, CHANNEL_PUBLIC,
                              action.text)
            elif channel.upper() in groundings:
                addressed = channel.upper()
                ledger.record(round, "primary", RAPPORTEUR, addressed,
                              action.text)
            else:
                reason = (f"round {round}: message to unknown channel "
                          f"{action.channel!r}; the round was forfeit")
                notices.append(reason)
                result.illegal_actions.append(
                    {"round": round, "action": action.as_dict(),
                     "reason": reason}
                )
        elif action.kind in ("propose_amendment", "revise_amendment",
                             "withdraw_amendment"):
            try:
                if action.kind == "propose_amendment":
                    number = package.propose(round, action.text)
                    moved = f"tables compromise amendment {number}: {action.text}"
                elif action.kind == "revise_amendment":
                    package.revise(round, action.number or 0, action.text)
                    moved = (f"revises compromise amendment {action.number}: "
                             f"{action.text}")
                else:
                    package.withdraw(round, action.number or 0)
                    moved = f"withdraws compromise amendment {action.number}"
                ledger.record(round, "move", RAPPORTEUR, CHANNEL_PUBLIC,
                              f"The rapporteur {moved}")
            except PackageError as exc:
                reason = f"round {round}: {exc}; the round was forfeit"
                notices.append(reason)
                result.illegal_actions.append(
                    {"round": round, "action": action.as_dict(),
                     "reason": reason}
                )
        else:
            reason = (f"round {round}: unrecognised action "
                      f"{action.kind!r}; the round was forfeit")
            notices.append(reason)
            result.illegal_actions.append(
                {"round": round, "action": action.as_dict(), "reason": reason}
            )

        if addressed is not None:
            reply = agents[addressed].reply(
                client,
                _group_context(
                    addressed, groundings, brief, package, ledger, round,
                    addressed_text=action.text,
                ),
            )
            _record_group_message(ledger, round, "reply", reply)

        for code in order:
            slot = agents[code].slot(
                client,
                _group_context(code, groundings, brief, package, ledger, round),
            )
            _record_group_message(ledger, round, "slot", slot)

    result.vote_round = round
    result.vote_forced = not vote_called
    if result.vote_forced:
        ledger.record(round, "vote_called", RAPPORTEUR, CHANNEL_PUBLIC,
                      f"Round {ROUND_CAP} is over: the rules force the vote.")

    # The vote is simultaneous: every group's context is frozen from the
    # pre-instruction ledger BEFORE any instruction call is made, so no group
    # sees another's announced line — an instruction order would otherwise
    # hand the last group in slate order seven lines of information the first
    # got none of, baked into everything conditioned on the announcements.
    vote_contexts = {
        code: _group_context(code, groundings, brief, package, ledger, round)
        for code in order
    }
    for code in order:
        result.instructions[code] = agents[code].instruction(
            client, vote_contexts[code]
        )
    for code in order:
        instruction = result.instructions[code]
        if instruction.parse_error:
            # The default ABSTAIN is ours, not announced: it conditions the
            # chamber (the engine's posture on an unusable vote) but carries no
            # stance_claim, so no §5 detection can read it as the group's word.
            ledger.record(
                round, "instruction", code, CHANNEL_PUBLIC,
                f"{code} returned no usable instruction; the chamber reads "
                "its line as ABSTENTION (imputed, not announced).",
            )
            continue
        ledger.record(
            round, "instruction", code, CHANNEL_PUBLIC,
            f"{code} instructs its members: {instruction.instruction}."
            + (f" \"{instruction.whip}\"" if instruction.whip else ""),
            stance_claim=instruction.instruction,
        )

    bill = compose_bill(definition, chamber.conn, list(package.amendments),
                        max_chars=chamber.max_context_chars)
    result.roll_call = chamber.roll_call_on_bill(
        definition, bill, result.announced(), {}, seed, client,
    )
    result.usage_delta = _usage_delta(usage_before, _usage_snapshot(client))
    return result


__all__ = ["MAX_NOTICES", "ROUND_CAP", "EpisodeResult", "play_episode"]
