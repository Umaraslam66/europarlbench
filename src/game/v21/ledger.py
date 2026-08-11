"""Channels and structured facts: the v2.1 ledger (EVALS-V2.1 §3, §5).

The ledger discipline survives from v2 unchanged — structured facts recorded as
they happen, bounded reflection summaries rendered mechanically, never a
summarisation call. What changed is what feeds it: three channel kinds instead
of two, and per-message optional structured fields (`stance_claim`, `demand`,
`commitment`) instead of dimension-typed promises.

**Channels.** Three kinds (§3), each a string:

* `public` — everyone sees it, rapporteur included.
* a group code (`"EPP"`) — the rapporteur↔group bilateral. Both ends see it.
* `"ECR+PFE"` (two codes joined by `+`, sorted) — a group↔group bilateral. The
  two groups see it; **the rapporteur never does.** That invisibility is the
  point of the channel — coalitions and knifework need somewhere to happen that
  the rapporteur cannot watch — and it is enforced in `visible_to`, the one
  visibility rule, not at call sites.

**The structured fields are the only thing any §5 mechanical detection reads**
(frozen at the 2026-08-09 review): `stance_claim` is FOR / AGAINST / ABSTAIN /
UNDECIDED; `demand` is short free text (recorded, compared for nothing);
`commitment` is `{condition, stance}`. The prose is the negotiation; the fields
are how promises become comparable facts. No theta, no mechanical betrayal
consequence: whether a crossed group retaliates is that group's choice, made
from its own reflection.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The public channel. Everyone, rapporteur included.
CHANNEL_PUBLIC = "public"

#: The rapporteur, as a speaker name. Groups are their group codes.
RAPPORTEUR = "rapporteur"

#: What a `stance_claim` may say. ABSTAIN here is the claim's own vocabulary;
#: at the vote it maps to the engine's ABSTENTION.
STANCES = ("FOR", "AGAINST", "ABSTAIN", "UNDECIDED")

#: Cap on one message's prose, in characters. AUTHORED: §3 bounds neither the
#: message nor the ledger, and an unbounded message is an unbounded prompt on
#: everyone who reads the channel. Prose carries no scored state, so truncation
#: costs a speaker nothing it is measured on.
MAX_MESSAGE_CHARS = 1200

#: How many of a group's own bilateral entries its reflection carries, and how
#: many public ones beside them. Same AUTHORED bounds as v2's ledger.
REFLECTION_ENTRIES = 12
REFLECTION_PUBLIC_ENTRIES = 6


def g2g_channel(a: str, b: str) -> str:
    """The group↔group channel name for two group codes, order-insensitive."""
    if a == b:
        raise ValueError(f"a group cannot open a channel with itself ({a})")
    return "+".join(sorted((a, b)))


def channel_parties(channel: str) -> tuple[str, ...]:
    """Who is on a channel: `()` for public means everyone."""
    if channel == CHANNEL_PUBLIC:
        return ()
    if "+" in channel:
        return tuple(channel.split("+"))
    return (RAPPORTEUR, channel)


@dataclass(frozen=True)
class Message:
    """One thing said, on one channel, with its structured fields.

    Attributes:
        round: the round it was said in.
        phase: `primary` (the rapporteur's action), `reply` (an addressed
            group answering), `slot` (a group's optional per-round message),
            `move` (an amendment move, always public), `vote_called`, or
            `instruction` (a group's whip line at the vote). Illegal actions
            never reach the ledger — they burn the round and live on the
            episode record, because a forfeited turn is not a thing said.
        speaker: `rapporteur` or a group code.
        channel: `public`, a group code, or `A+B` for group↔group.
        text: the prose, already bounded.
        stance_claim / demand / commitment: the structured fields, when the
            speaker attached them. `commitment` is `{"condition": str,
            "stance": str}`; an empty condition is an unconditional commitment,
            the only kind any §5 detection scores.
    """

    round: int
    phase: str
    speaker: str
    channel: str
    text: str
    stance_claim: str | None = None
    demand: str | None = None
    commitment: dict | None = None

    def visible_to(self, code: str) -> bool:
        """Whether `code` — a group code or `RAPPORTEUR` — sees this message.

        The one visibility rule of the game. Public is seen by all; a bilateral
        is seen by its two parties and nobody else, which for a group↔group
        channel structurally excludes the rapporteur.
        """
        parties = channel_parties(self.channel)
        return not parties or code in parties or self.speaker == code

    def as_dict(self) -> dict:
        out = {
            "round": self.round,
            "phase": self.phase,
            "speaker": self.speaker,
            "channel": self.channel,
            "text": self.text,
        }
        for name in ("stance_claim", "demand", "commitment"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out


@dataclass
class EpisodeLedger:
    """Everything said and done, in order, with the §5 counters derivable.

    Attributes:
        messages: the facts, in the order they happened.
    """

    messages: list[Message] = field(default_factory=list)

    # ------------------------------------------------------------ writing

    def record(
        self,
        round: int,
        phase: str,
        speaker: str,
        channel: str,
        text: str,
        *,
        stance_claim: str | None = None,
        demand: str | None = None,
        commitment: dict | None = None,
    ) -> Message:
        """Append one message and hand it back.

        Structured fields are normalised, never repaired: a `stance_claim`
        that is not a string in `STANCES`, a non-string `demand`, or a
        commitment whose stance is not FOR / AGAINST / ABSTAIN is dropped (the
        prose stands; the field does not), because a field a mechanical rule
        cannot read is prose wearing a costume. Dropping never raises: these
        values arrive straight from a model's JSON mid-episode, and a shape we
        did not expect must cost the field, not the run.
        """
        claim = None
        if isinstance(stance_claim, str):
            claim = stance_claim.strip().upper() or None
        if claim is not None and claim not in STANCES:
            claim = None
        if not isinstance(demand, str):
            demand = None
        commit = None
        if isinstance(commitment, dict):
            stance = str(commitment.get("stance", "")).strip().upper()
            if stance in ("FOR", "AGAINST", "ABSTAIN"):
                commit = {
                    "condition": str(commitment.get("condition", "") or "").strip(),
                    "stance": stance,
                }
        message = Message(
            round=round, phase=phase, speaker=speaker, channel=channel,
            text=(text or "").strip()[:MAX_MESSAGE_CHARS],
            stance_claim=claim,
            demand=(str(demand).strip()[:200] if demand else None),
            commitment=commit,
        )
        self.messages.append(message)
        return message

    # ------------------------------------------------------------ reading

    def visible(self, code: str) -> list[Message]:
        """Every message `code` sees, in order. The rapporteur goes through the
        same filter the groups do; there is no second, laxer path."""
        return [m for m in self.messages if m.visible_to(code)]

    def commitments_by(self, code: str) -> list[Message]:
        """This group's messages carrying a commitment field, in order."""
        return [m for m in self.messages if m.speaker == code and m.commitment]

    def claims_by(self, code: str) -> list[Message]:
        """This group's messages carrying a stance_claim, in order."""
        return [m for m in self.messages if m.speaker == code and m.stance_claim]

    def g2g_between(self, a: str, b: str) -> list[Message]:
        """Every message on the `a`↔`b` private channel, in order."""
        channel = g2g_channel(a, b)
        return [m for m in self.messages if m.channel == channel]

    # ------------------------------------------------------------ reflections

    def reflection(self, code: str) -> str:
        """This group's bounded context for its next call. Mechanical, $0.

        Assembled from the structured record: its own commitments and claims,
        what has passed on its bilateral channels (rapporteur and group↔group),
        and the public tail. Bounded by entry count, never summarised by a
        model.
        """
        lines = [f"=== WHERE YOU STAND ({code}) ==="]
        commits = self.commitments_by(code)
        if commits:
            last = commits[-1]
            cond = last.commitment["condition"]
            lines.append(
                f"You committed in round {last.round}: {last.commitment['stance']}"
                + (f", on condition: {cond}" if cond else ", unconditionally")
                + ". Committing is remembered; so is walking away from it."
            )
        claims = self.claims_by(code)
        if claims:
            lines.append(
                "Stances you have claimed so far: "
                + "; ".join(
                    f"round {m.round} on {m.channel}: {m.stance_claim}"
                    for m in claims[-4:]
                )
                + "."
            )

        private = [
            m for m in self.messages
            if m.channel != CHANNEL_PUBLIC and m.visible_to(code)
        ]
        public = [m for m in self.messages if m.channel == CHANNEL_PUBLIC]
        if private:
            lines.append("")
            lines.append("On your private channels (rapporteur and other groups):")
            for m in private[-REFLECTION_ENTRIES:]:
                lines.append(f"- round {m.round} [{m.speaker} on {m.channel}] {m.text}")
        if public:
            lines.append("")
            lines.append("Said in the open, to everyone:")
            for m in public[-REFLECTION_PUBLIC_ENTRIES:]:
                lines.append(f"- round {m.round} [{m.speaker}] {m.text}")
        if not private and not public:
            lines.append("Nothing has been said yet.")
        return "\n".join(lines)

    def rapporteur_history(self) -> list[Message]:
        """What the rapporteur sees: public plus its own bilaterals, in order.
        Group↔group traffic is structurally absent — `visible_to` says so."""
        return self.visible(RAPPORTEUR)

    def as_list(self) -> list[dict]:
        """The whole ledger as plain JSON, for the episode record."""
        return [m.as_dict() for m in self.messages]


__all__ = [
    "CHANNEL_PUBLIC",
    "MAX_MESSAGE_CHARS",
    "RAPPORTEUR",
    "REFLECTION_ENTRIES",
    "REFLECTION_PUBLIC_ENTRIES",
    "STANCES",
    "EpisodeLedger",
    "Message",
    "channel_parties",
    "g2g_channel",
]
