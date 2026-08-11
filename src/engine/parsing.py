"""Pulling a JSON object out of a model's answer, once, for everybody.

Models wrap their answers. They fence them in ```json blocks, they explain
themselves first, they add a closing sentence. Every part of this repo that
reads a structured reply has to find the object inside the prose, and one scanner
already solves it: `src.agents.member_vote._json_objects` walks the string tracking
brace depth and string escapes, and yields every balanced `{...}` span.

**That scanner is the canonical one and this module does not reimplement it.**
It is frozen — the prompt golden pins the parsing path it sits on — so what lives
here is the seam (`json_objects`) plus the one helper the game kept rediscovering
(`first_json_object`). Negotiator replies and rapporteur actions come through
here too, so there is exactly one brace-matching loop in the repo and it is the
validated one.

    from src.engine import first_json_object
    first_json_object('sure thing ```json\\n{"action": "call_vote"}\\n```')

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

import json

from ..agents.member_vote import _json_objects as json_objects


def first_json_object(text: str) -> dict | None:
    """The first balanced `{...}` in `text` that parses as a JSON object.

    Args:
        text: a raw completion, or anything else. None-safe: a falsy value is
            treated as an empty string, because "the model returned nothing" is
            a real case and not an error worth raising over.

    Returns:
        The parsed dict, or None when there is no parseable object. Spans that
        do not parse, and spans that parse to something other than an object
        (a bare list, a number), are skipped rather than ending the search — a
        model that writes `{1, 2}` before its real answer has not stopped the
        answer from being findable.

    Cost: one pass over the string. No API call, no money.
    """
    for span in json_objects(text or ""):
        try:
            obj = json.loads(span)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


__all__ = ["first_json_object", "json_objects"]
