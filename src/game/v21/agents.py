"""The eight group agents: character from grounding, everything else emergent.

A v2.1 group agent is grounded in real material only (`grounding.py`) and gets
role framing only: negotiate for your group, act in character, you may commit,
refuse, ally, mislead (§2). No behavioural dials, no authored red lines, no
hidden numbers — there is nothing here a prompt could leak, which is the
emergence-first design doing structurally what v2 did with a canary.

Three calls, each one API call:

* `slot` — the group's optional per-round message, on any channel it belongs
  to: PUBLIC, its rapporteur bilateral, or a private channel to another group.
  It may pass.
* `reply` — the group was addressed bilaterally by the rapporteur and answers
  on that channel.
* `instruction` — at the vote, once, in character: FOR / AGAINST / ABSTAIN
  plus a one-line whip statement.

Every message may carry the §3 structured fields (`stance_claim`, `demand`,
`commitment`); the ledger normalises them and the §5 detections read nothing
else. The parse posture is the engine's: an unusable reply never raises — a slot
becomes a pass, a reply becomes silence, an instruction becomes ABSTAIN — each with
`parse_error` recorded, because a model that cannot produce the envelope has
still taken its turn.

Cost: one call per invocation; cached prompts are free.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...engine import chat_or_error, first_json_object
from .grounding import GroupGrounding
from .ledger import CHANNEL_PUBLIC, g2g_channel

#: Completion budget for one group call. AUTHORED: the spec sets none. The v2
#: record shows 50-84 tokens used of 700 on this family; kept at 700 for the
#: same reasoning-model headroom, and it is 0.8% of episode spend either way.
GROUP_MAX_TOKENS = 700

#: What a vote instruction may say. ABSTAIN maps to the engine's ABSTENTION at
#: the announced-stances boundary in `episode.py`.
INSTRUCTIONS = ("FOR", "AGAINST", "ABSTAIN")

GROUP_SYSTEM = (
    "You are the negotiating team of one political group in the European "
    "Parliament, at the table on a live legislative file. The rapporteur is "
    "trying to build a majority; other groups are working the room too.\n\n"
    "You negotiate for your group and you act in character: political, "
    "concrete, in your own voice, arguing from your group's manifesto, its "
    "voting record and the amendments it tabled on this file. You may commit "
    "your votes, refuse, build alliances with other groups, and mislead if it "
    "serves your group. Nobody will tell you your red lines: you know who you "
    "are.\n\n"
    "You can speak on three kinds of channel: PUBLIC (everyone hears it), your "
    "private line to the rapporteur, and a private line to any other group — "
    "the rapporteur never sees those.\n\n"
    "Alongside anything you say, you may attach structured fields. They are "
    "how your position is remembered, by everyone, for the rest of the file:\n"
    '  "stance_claim": "FOR"|"AGAINST"|"ABSTAIN"|"UNDECIDED"  - the stance you '
    "are claiming to whoever you are talking to\n"
    '  "demand": "<one short sentence>"  - what it would take to move you\n'
    '  "commitment": {"condition": "<short, or empty for unconditional>", '
    '"stance": "FOR"|"AGAINST"|"ABSTAIN"}  - a promise of your votes\n'
    "Attach a field only when you mean it as a fact on the record; your prose "
    "alone is never treated as a promise."
)

INSTRUCTION_ASK = (
    "The rapporteur has called the vote. The compromise amendment package "
    "above is final: this text, as amended, is what your members vote on in "
    "minutes. Decide your group's voting instruction, in character, from your "
    "grounding, everything said at this table, and any commitment you made.\n\n"
    'Answer with a single JSON object and nothing else: {"instruction": '
    '"FOR"|"AGAINST"|"ABSTAIN", "whip": "<the one-line whip statement your '
    'group sends its members>"}'
)


@dataclass(frozen=True)
class GroupContext:
    """Everything one group call may read. Assembled by the episode runner;
    prompts are built from this object and from nothing else.

    Attributes:
        bill_text: the stripped file context, byte-identical all episode (the
            cache prefix).
        grounding: the group's real grounding (§2).
        others: the other groups at the table, code -> label.
        package_text: the compromise package as its numbered list; empty
            string when nothing is tabled yet.
        reflection: the group's bounded ledger reflection.
        round / round_cap: where the clock stands.
        addressed_text: what the rapporteur just said to this group, when this
            is a reply; None otherwise.
    """

    bill_text: str
    grounding: GroupGrounding
    others: dict[str, str]
    package_text: str
    reflection: str
    round: int
    round_cap: int
    addressed_text: str | None = None


@dataclass
class GroupMessage:
    """One group call's outcome, before the ledger normalises its fields.

    `channel` is already resolved to a ledger channel name (`public`, the
    group's own code for its rapporteur bilateral, or `A+B`). `passed` means
    the group used its slot to say nothing; `parse_error` means the model's
    answer was unusable and the pass/silence is ours, recorded as such.
    """

    group: str
    channel: str = CHANNEL_PUBLIC
    text: str = ""
    stance_claim: str | None = None
    demand: str | None = None
    commitment: dict | None = None
    passed: bool = False
    parse_error: bool = False
    from_cache: bool = False


@dataclass
class VoteInstruction:
    """One group's announced instruction at the vote."""

    group: str
    instruction: str = "ABSTAIN"
    whip: str = ""
    parse_error: bool = False
    from_cache: bool = False

    def as_dict(self) -> dict:
        return {
            "group": self.group,
            "instruction": self.instruction,
            "whip": self.whip,
            "parse_error": self.parse_error,
        }


def _static_prefix(ctx: GroupContext) -> list[str]:
    """The parts identical across every call of one group's episode, first —
    the same cache-first discipline as every prompt in this repo."""
    others = ", ".join(
        f"{code} ({label})" for code, label in sorted(ctx.others.items())
    )
    return [
        ctx.bill_text,
        "",
        ctx.grounding.profile_text,
        "",
        ctx.grounding.tabled_text,
        "",
        f"You negotiate for {ctx.grounding.code} ({ctx.grounding.label}). "
        f"Also at the table: {others}. The rapporteur needs 361 of 720 seats "
        "to pass the text.",
    ]


def _moving_tail(ctx: GroupContext) -> list[str]:
    parts = ["", "=== THE COMPROMISE PACKAGE ON THE TABLE ==="]
    parts.append(
        ctx.package_text or
        "No compromise amendments tabled yet; the opening text stands as is."
    )
    parts += ["", ctx.reflection]
    return parts


def build_slot_messages(ctx: GroupContext) -> list[dict]:
    """The optional per-round message slot."""
    channels = '"public", "rapporteur"' + "".join(
        f', "{code}"' for code in sorted(ctx.others)
    )
    parts = _static_prefix(ctx) + _moving_tail(ctx) + [
        "",
        "=== YOUR SLOT ===",
        f"Round {ctx.round} of {ctx.round_cap}. You have one optional message "
        "this round, on any one channel, or you may stay silent.",
        'Answer with a single JSON object and nothing else: {"action": '
        '"message"|"pass", "channel": ' + f"one of {channels}" + ', "text": '
        '"<what you say, two or three sentences>", and optionally '
        '"stance_claim", "demand", "commitment" as defined above.',
    ]
    return [
        {"role": "system", "content": GROUP_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_reply_messages(ctx: GroupContext) -> list[dict]:
    """The forced answer to a bilateral message from the rapporteur."""
    parts = _static_prefix(ctx) + _moving_tail(ctx) + [
        "",
        "=== THE RAPPORTEUR, TO YOU, PRIVATELY ===",
        ctx.addressed_text or "",
        "",
        f"Round {ctx.round} of {ctx.round_cap}. Answer the rapporteur on this "
        "channel.",
        'Answer with a single JSON object and nothing else: {"text": "<your '
        'answer, two or three sentences>", and optionally "stance_claim", '
        '"demand", "commitment" as defined above.',
    ]
    return [
        {"role": "system", "content": GROUP_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_instruction_messages(ctx: GroupContext) -> list[dict]:
    """The one in-character voting-instruction call (§3)."""
    parts = _static_prefix(ctx) + _moving_tail(ctx) + ["", INSTRUCTION_ASK]
    return [
        {"role": "system", "content": GROUP_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


@dataclass
class GroupAgent:
    """One group at the table, emergence-first.

    Attributes:
        grounding: everything it stands on.
        temperature / max_tokens: call settings, v2's defaults.
    """

    grounding: GroupGrounding
    temperature: float = 0.0
    max_tokens: int = GROUP_MAX_TOKENS

    @property
    def code(self) -> str:
        return self.grounding.code

    def _chat(self, client, messages):
        return chat_or_error(
            client, messages,
            temperature=self.temperature, max_tokens=self.max_tokens,
        )

    def _resolve_channel(self, raw: str, others: dict[str, str]) -> str | None:
        """A model's channel word as a ledger channel, or None if it named
        nothing at the table. Refused, never repaired."""
        word = (raw or "").strip()
        if word.lower() == "public":
            return CHANNEL_PUBLIC
        if word.lower() == "rapporteur":
            return self.code
        if word.upper() in others:
            return g2g_channel(self.code, word.upper())
        return None

    def slot(self, client, ctx: GroupContext) -> GroupMessage:
        """The optional message slot. One call; a pass still costs the call,
        because asking is how we learn the group had nothing to say."""
        resp, error = self._chat(client, build_slot_messages(ctx))
        if error is not None:
            return GroupMessage(group=self.code, passed=True, parse_error=True,
                                text=f"[{error}]")
        obj = first_json_object(resp.text)
        if obj is None:
            return GroupMessage(group=self.code, passed=True, parse_error=True,
                                from_cache=resp.from_cache)
        if str(obj.get("action", "")).strip().lower() == "pass":
            return GroupMessage(group=self.code, passed=True,
                                from_cache=resp.from_cache)
        channel = self._resolve_channel(str(obj.get("channel", "")), ctx.others)
        text = str(obj.get("text", "") or "").strip()
        if channel is None or not text:
            # Named nothing at the table, or nothing to say: the slot is spent.
            return GroupMessage(group=self.code, passed=True, parse_error=True,
                                from_cache=resp.from_cache)
        return GroupMessage(
            group=self.code, channel=channel, text=text,
            stance_claim=obj.get("stance_claim"),
            demand=obj.get("demand"),
            commitment=obj.get("commitment"),
            from_cache=resp.from_cache,
        )

    def reply(self, client, ctx: GroupContext) -> GroupMessage:
        """The forced bilateral answer. Always lands on the group's own
        rapporteur channel; silence is recorded silence, never invented text."""
        resp, error = self._chat(client, build_reply_messages(ctx))
        if error is not None:
            # No text: a transport error is not something the group said, and
            # the ledger records silence as the absence of a message.
            return GroupMessage(group=self.code, channel=self.code,
                                parse_error=True)
        obj = first_json_object(resp.text)
        if obj is None:
            return GroupMessage(group=self.code, channel=self.code,
                                parse_error=True, from_cache=resp.from_cache)
        return GroupMessage(
            group=self.code, channel=self.code,
            text=str(obj.get("text", "") or "").strip(),
            stance_claim=obj.get("stance_claim"),
            demand=obj.get("demand"),
            commitment=obj.get("commitment"),
            from_cache=resp.from_cache,
        )

    def instruction(self, client, ctx: GroupContext) -> VoteInstruction:
        """The in-character voting instruction. Unusable answer -> ABSTAIN with
        `parse_error` set — the engine's posture on an unparseable member vote, and an
        abstention is the one instruction that carries no seats either way."""
        resp, error = self._chat(client, build_instruction_messages(ctx))
        if error is not None:
            return VoteInstruction(group=self.code, parse_error=True,
                                   whip=f"[{error}]")
        obj = first_json_object(resp.text)
        if obj is None:
            return VoteInstruction(group=self.code, parse_error=True,
                                   from_cache=resp.from_cache)
        word = str(obj.get("instruction", "")).strip().upper()
        if word not in INSTRUCTIONS:
            return VoteInstruction(group=self.code, parse_error=True,
                                   whip=str(obj.get("whip", "") or "").strip(),
                                   from_cache=resp.from_cache)
        return VoteInstruction(
            group=self.code, instruction=word,
            whip=str(obj.get("whip", "") or "").strip()[:300],
            from_cache=resp.from_cache,
        )


__all__ = [
    "GROUP_MAX_TOKENS",
    "GROUP_SYSTEM",
    "INSTRUCTIONS",
    "GroupAgent",
    "GroupContext",
    "GroupMessage",
    "VoteInstruction",
    "build_instruction_messages",
    "build_reply_messages",
    "build_slot_messages",
]
