"""One MEP, one bill, one vote. The prompt and the answer parser.

The model is asked for strict JSON and nothing else:

    {"position": "FOR|AGAINST|ABSTENTION", "reason": "<one line>"}

Real models still wrap JSON in prose, in code fences, or in a reasoning
preamble. The parser therefore hunts for the first balanced JSON object in the
reply rather than trusting the whole string. If that fails, the model gets one
terse reminder and one more chance. If it fails again the prediction is recorded
as ABSTENTION with a `parse_error` flag, and the number of parse errors is
reported at the end of the run — a config that only scores well because half its
answers defaulted to ABSTENTION is a config we need to be able to see.

Nothing in the prompt asks the model not to use outcome information. Prompts are
not controls; the stripping in `context.py` is.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .context import BillContext
from .llm import OpenRouterClient, chat_or_error
from .profile import MEPProfile

POSITIONS = ("FOR", "AGAINST", "ABSTENTION")

_SYNONYMS = {
    "FOR": "FOR", "YES": "FOR", "IN FAVOUR": "FOR", "IN FAVOR": "FOR", "AYE": "FOR",
    "AGAINST": "AGAINST", "NO": "AGAINST", "OPPOSE": "AGAINST", "NAY": "AGAINST",
    "ABSTENTION": "ABSTENTION", "ABSTAIN": "ABSTENTION", "ABSTAINED": "ABSTENTION",
}

SYSTEM_PROMPT = (
    "You are simulating one named Member of the European Parliament during a roll-call "
    "vote in plenary. You are given who that member is, how they have voted in the past, "
    "what their political family stands for, and what the text in front of the House "
    "says. Decide how this specific member casts their vote.\n\n"
    "Vote as this member would, not as you would. Members usually follow their group, "
    "but not always: national party interests, committee expertise and personal record "
    "all pull against the group line sometimes.\n\n"
    'Answer with a single JSON object and nothing else: '
    '{"position": "FOR", "reason": "<one short line>"}. '
    'The "position" field must be exactly one of FOR, AGAINST, ABSTENTION.'
)

RETRY_REMINDER = (
    'Your reply was not valid JSON. Reply with only the JSON object, no other text: '
    '{"position": "FOR|AGAINST|ABSTENTION", "reason": "<one short line>"}'
)


@dataclass
class Prediction:
    vote_id: int
    member_id: int
    predicted_position: str
    reason: str = ""
    parse_error: bool = False
    retried: bool = False
    from_cache: bool = False
    api_error: str | None = None


def build_messages(profile: MEPProfile, bill: BillContext) -> list[dict]:
    """Cache-first: system + bill, then the MEP profile. Order is load-bearing.

    Every one of the 719 MEPs voting on a given bill gets a byte-identical
    prefix - same system prompt, same bill context - and only the profile at the
    end differs. Providers with automatic prefix caching bill that shared span at
    a fraction of the input price, so putting the per-MEP part last turns 719
    full-price prompts into one full-price prompt and 718 mostly-cached ones.
    Profile-first would defeat it entirely.

    Fixed under the score-equivalence rule: this ordering scored 0.499
    macro-balanced accuracy against the real recorded votes on the calibration
    sample, against 0.504 for profile-first — inside the pre-registered +/-0.02
    noise gate — and is ~1.6x cheaper. Cost decides only when the scores tie, and
    both numbers are recorded so the basis of the pick stays inspectable.

    The priming call is part of this config, not an optimisation detail:
    without it every request in a vote's fan-out races for a prefix none of them
    has written yet, and the hit share falls from ~47% to ~10%.
    """
    user = (
        f"{bill.render()}\n\n"
        "=== YOUR TASK ===\n"
        "You will be told which Member of the European Parliament you are. "
        "Decide how that member casts their vote on the text above.\n\n"
        f"{profile.render()}\n\n"
        "=== THE QUESTION ===\n"
        "How do you cast your vote on this text?\n"
        'Reply with only: {"position": "FOR|AGAINST|ABSTENTION", "reason": "<one short line>"}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# -------------------------------------------------------------- parsing


def _json_objects(text: str):
    """Yield every balanced {...} span in the text, outermost first."""
    depth = 0
    start = -1
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start : i + 1]
                start = -1
            elif depth < 0:
                depth = 0


def normalise_position(value) -> str | None:
    if not isinstance(value, str):
        return None
    key = re.sub(r"[^A-Z ]", "", value.strip().upper()).strip()
    return _SYNONYMS.get(key)


def parse_answer(text: str) -> tuple[str | None, str]:
    """Return (position, reason). position is None when nothing usable was found."""
    if not text:
        return None, ""
    for blob in _json_objects(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        pos = normalise_position(obj.get("position") or obj.get("vote") or obj.get("answer"))
        if pos:
            reason = obj.get("reason") or obj.get("reasoning") or ""
            return pos, str(reason).strip().replace("\n", " ")[:300]

    # No JSON at all. Fall back to a bare keyword, but only if exactly one of the
    # three appears — an answer that mentions two of them is not an answer.
    found = {p for p in POSITIONS if re.search(rf"\b{p}\b", text.upper())}
    if len(found) == 1:
        return found.pop(), ""
    return None, ""


# -------------------------------------------------------------- the call


def predict_one(
    client: OpenRouterClient,
    profile: MEPProfile,
    bill: BillContext,
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> Prediction:
    messages = build_messages(profile, bill)
    first, error = chat_or_error(
        client, messages, temperature=temperature, max_tokens=max_tokens
    )
    if error is not None:
        return Prediction(
            vote_id=bill.vote_id,
            member_id=profile.member_id,
            predicted_position="ABSTENTION",
            parse_error=True,
            api_error=error,
        )

    position, reason = parse_answer(first.text)
    if position:
        return Prediction(
            vote_id=bill.vote_id,
            member_id=profile.member_id,
            predicted_position=position,
            reason=reason,
            from_cache=first.from_cache,
        )

    retry_messages = messages + [
        {"role": "assistant", "content": first.text[:2000]},
        {"role": "user", "content": RETRY_REMINDER},
    ]
    second, error = chat_or_error(
        client, retry_messages, temperature=temperature, max_tokens=max_tokens
    )
    if error is not None:
        return Prediction(
            vote_id=bill.vote_id,
            member_id=profile.member_id,
            predicted_position="ABSTENTION",
            parse_error=True,
            retried=True,
            api_error=error,
        )

    position, reason = parse_answer(second.text)
    if position:
        return Prediction(
            vote_id=bill.vote_id,
            member_id=profile.member_id,
            predicted_position=position,
            reason=reason,
            retried=True,
            from_cache=second.from_cache,
        )

    return Prediction(
        vote_id=bill.vote_id,
        member_id=profile.member_id,
        predicted_position="ABSTENTION",
        reason="unparseable reply",
        parse_error=True,
        retried=True,
    )
