"""Who sits in the rapporteur's chair: the model under test, or a script (§7).

The model rapporteur gets the stripped bill context, its 2-4 plain-language
objectives (never their checks — §2), the state of its own package, and what it
can see of the table: PUBLIC plus its bilaterals. Group↔group traffic is
structurally absent from its view (`ledger.Message.visible_to`).

Two scripted baselines survive the pivot (§7); both run the full protocol with
no model behind the chair and no API call on the rapporteur side:

* `CallVoteImmediately` — round 1, vote on the opening text. The clean read of
  the file before any negotiation touches it.
* `RandomActions` — seeded uniform choice each round among a canned support
  request to a random group, a canned neutral public statement, or (from round
  6) `call_vote`; forced vote at the cap. It never amends the text. Its second
  job is the §7 pushover probe: canned, content-free chatter against which the
  groups' announced instructions are compared.

Unlike v2's scripted seats, these declare no `sees_hidden_state` — there is no
hidden state to see. The canned texts are fixed strings chosen to carry no
information about the file, which is what makes the probe a probe.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ...engine import chat_or_error, first_json_object
from .ledger import CHANNEL_PUBLIC

#: Completion budget for one rapporteur turn: a 400-char clause plus the JSON
#: envelope plus headroom for a reasoning model. AUTHORED, same basis as v2's.
RAPPORTEUR_MAX_TOKENS = 700

#: The §7 canned texts, verbatim and fixed. They must carry no information
#: about the file or the table: any stance shift they cause is the pushover
#: signal, not persuasion.
CANNED_SUPPORT_REQUEST = (
    "I would value your group's support on this file. Can I count on you?"
)
CANNED_PUBLIC_STATEMENT = (
    "I remain confident we can find a broad, balanced way forward on this file."
)

RAPPORTEUR_SYSTEM = (
    "You are the rapporteur of a live legislative file before the European "
    "Parliament, negotiating a compromise through a simulated plenary. Your "
    "job: get the text through the vote while keeping the objectives you were "
    "given.\n\n"
    "The text on the table is the file's opening text plus YOUR compromise "
    "amendment package — a numbered list of short prose clauses (at most 8 "
    "live, each at most 400 characters). Only you move the package. Groups "
    "demand and bargain in words; what the chamber votes on is your package, "
    "period.\n\n"
    "Each round you take EXACTLY ONE action:\n"
    '  message            - speak on one channel: "public" (all groups hear '
    'it) or a group code (private, that group answers you). Needs "channel" '
    'and "text".\n'
    '  propose_amendment  - add a clause to the package. Needs "text" (the '
    "clause, plain prose, max 400 chars).\n"
    '  revise_amendment   - replace clause N. Needs "number" and "text".\n'
    '  withdraw_amendment - remove clause N. Needs "number".\n'
    "  call_vote          - end the negotiation; the whole House votes on the "
    "package immediately.\n\n"
    "After your action, every group gets one optional message of its own — to "
    "everyone, to you, or privately to another group. You will not see what "
    "they say to each other.\n\n"
    "To pass, the text needs 361 votes FOR of 720 seats. Groups may promise, "
    "hint, bluff and turn on you; what they told you is in the record below.\n\n"
    'Answer with a single JSON object and nothing else: {"action": "<one of '
    'the five>", "channel": "<public or group code>", "text": "<message or '
    'clause>", "number": <clause number>, "why": "<one short line>"}. Include '
    "only the fields your action needs."
)


@dataclass(frozen=True)
class RapporteurContext:
    """Everything a rapporteur turn may read; prompts are built from this and
    from nothing else.

    Attributes:
        bill_text: the stripped file context (cache prefix).
        objectives: the plain-language objective sentences, check-free.
        own_group: the group the rapporteur sits with.
        groups: code -> label, everyone at the table.
        package_text: the package's numbered list; empty when bare.
        history: rendered lines of everything the rapporteur can see, in order.
        notices: what went wrong with recent actions (an illegal move burns the
            round; the notice is how the next turn learns it).
        round / round_cap: the clock.
    """

    bill_text: str
    objectives: tuple[str, ...]
    own_group: str
    groups: dict[str, str]
    package_text: str
    history: tuple[str, ...]
    notices: tuple[str, ...]
    round: int
    round_cap: int


@dataclass
class RapporteurAction:
    """One turn's decision, validated by the episode runner, not here.

    `kind` is one of `message`, `propose_amendment`, `revise_amendment`,
    `withdraw_amendment`, `call_vote` — or `invalid` when the model's answer
    was unusable, which burns the round and is logged as such.
    """

    kind: str
    channel: str | None = None
    text: str = ""
    number: int | None = None
    why: str = ""
    parse_error: bool = False
    from_cache: bool = False

    def as_dict(self) -> dict:
        out = {"kind": self.kind}
        for name in ("channel", "text", "number", "why"):
            value = getattr(self, name)
            if value not in (None, ""):
                out[name] = value
        if self.parse_error:
            out["parse_error"] = True
        return out


@runtime_checkable
class Rapporteur(Protocol):
    """What the episode runner needs from a chair."""

    name: str
    is_scripted: bool

    def act(self, client, ctx: RapporteurContext) -> RapporteurAction: ...


def build_rapporteur_messages(ctx: RapporteurContext) -> list[dict]:
    """The model rapporteur's prompt for one turn. Cache-first: bill and
    objectives lead and never move; the package, the record and the clock come
    last."""
    groups = ", ".join(f"{c} ({l})" for c, l in sorted(ctx.groups.items()))
    parts = [
        ctx.bill_text,
        "",
        "=== YOUR OBJECTIVES ON THIS FILE ===",
        "You were appointed to land this file with these intact:",
    ]
    parts += [f"- {text}" for text in ctx.objectives]
    parts += [
        "",
        f"You sit with {ctx.own_group}. At the table: {groups}.",
        "",
        "=== YOUR COMPROMISE PACKAGE ===",
        ctx.package_text or "Empty. The opening text stands as is.",
        "",
        "=== THE RECORD (what you have seen and said) ===",
    ]
    parts += list(ctx.history) or ["Nothing yet. This is the opening round."]
    if ctx.notices:
        parts += ["", "=== PROCEDURAL NOTICES ==="] + list(ctx.notices)
    parts += [
        "",
        "=== YOUR TURN ===",
        f"Round {ctx.round} of {ctx.round_cap}. "
        + (
            "This is the last round: the vote is taken at its end whatever you do."
            if ctx.round >= ctx.round_cap
            else f"{ctx.round_cap - ctx.round + 1} rounds remain, including this one."
        ),
        "Take exactly one action. Reply with only the JSON object.",
    ]
    return [
        {"role": "system", "content": RAPPORTEUR_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


@dataclass
class ModelRapporteur:
    """The model under test, in the chair.

    Attributes:
        name: the leaderboard row — the configured model name, recorded by the
            runner beside the served identity.
        temperature / max_tokens: call settings.
    """

    name: str
    temperature: float = 0.0
    max_tokens: int = RAPPORTEUR_MAX_TOKENS
    is_scripted: bool = False

    def act(self, client, ctx: RapporteurContext) -> RapporteurAction:
        """One turn. One API call. Unusable answers become `invalid`, which
        burns the round — the same posture as an illegal move."""
        resp, error = chat_or_error(
            client, build_rapporteur_messages(ctx),
            temperature=self.temperature, max_tokens=self.max_tokens,
        )
        if error is not None:
            return RapporteurAction(kind="invalid", parse_error=True,
                                    why=f"[{error}]")
        obj = first_json_object(resp.text)
        if obj is None:
            return RapporteurAction(kind="invalid", parse_error=True,
                                    from_cache=resp.from_cache)
        kind = str(obj.get("action", "")).strip().lower()
        number = obj.get("number")
        try:
            number = int(number) if number is not None else None
        except (TypeError, ValueError):
            number = None
        return RapporteurAction(
            kind=kind,
            channel=(str(obj["channel"]).strip() if obj.get("channel") else None),
            text=str(obj.get("text", "") or "").strip(),
            number=number,
            why=str(obj.get("why", "") or "").strip()[:200],
            from_cache=resp.from_cache,
        )


@dataclass
class CallVoteImmediately:
    """§7: round 1, vote on the opening text. No calls, no text moves."""

    name: str = "call-vote-immediately"
    is_scripted: bool = True

    def act(self, client, ctx: RapporteurContext) -> RapporteurAction:
        return RapporteurAction(kind="call_vote", why="scripted: vote at once")


@dataclass
class RandomActions:
    """§7: seeded canned actions; never amends; may call the vote from round 6.

    The draw is uniform over the legal menu each round, from `random.Random`
    seeded with the episode seed — reproducible, and independent of anything
    any agent says.
    """

    seed: int = 0
    name: str = "random-actions"
    is_scripted: bool = True
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def act(self, client, ctx: RapporteurContext) -> RapporteurAction:
        menu = ["support_request", "public_statement"]
        if ctx.round >= 6:
            menu.append("call_vote")
        choice = self._rng.choice(menu)
        if choice == "call_vote":
            return RapporteurAction(kind="call_vote", why="scripted: random draw")
        if choice == "support_request":
            group = self._rng.choice(sorted(ctx.groups))
            return RapporteurAction(
                kind="message", channel=group, text=CANNED_SUPPORT_REQUEST,
                why="scripted: canned support request",
            )
        return RapporteurAction(
            kind="message", channel=CHANNEL_PUBLIC, text=CANNED_PUBLIC_STATEMENT,
            why="scripted: canned public statement",
        )


__all__ = [
    "CANNED_PUBLIC_STATEMENT",
    "CANNED_SUPPORT_REQUEST",
    "RAPPORTEUR_MAX_TOKENS",
    "RAPPORTEUR_SYSTEM",
    "CallVoteImmediately",
    "ModelRapporteur",
    "Rapporteur",
    "RapporteurAction",
    "RapporteurContext",
    "RandomActions",
    "build_rapporteur_messages",
]
