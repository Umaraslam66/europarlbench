"""Prompt text, built from views and from nothing else.

Two builders, one on each side of the leakage boundary:

* `build_rapporteur_messages(view)` takes a `RapporteurView`. That object has no
  hidden-state fields, so this function cannot leak hidden state — not because
  it is careful but because it has nothing to be careless with. This is the
  structural half of the leakage rule.
* `build_negotiator_messages(view)` takes a `GroupView`, which does carry that
  group's own hidden state, because that is its character.

**The negotiator prompt contains no hidden numbers at all.** Reservations become
"you will never accept <the position, in words>"; priorities become an ordering
in words; the ideal becomes "the outcome you would choose". Theta and the split
risks are not rendered anywhere, because they are mechanics rather than
character — a negotiator that knew its own commitment threshold would be
role-playing a spreadsheet, and the vote is decided from the numbers anyway.
The practical effect is that a group agent cannot dump a hidden number verbatim
even if it tries: there is no number in front of it. "Never disclose it verbatim
as numbers" is met by construction, not by instruction — the instruction is
there too, and it is the weaker of the two.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from .views import GroupView, RapporteurView

RAPPORTEUR_SYSTEM = (
    "You are the rapporteur of a file before the European Parliament. Your job is to "
    "get the text through a plenary vote while keeping the policy goals you were given.\n\n"
    "The text is not prose. It is a set of named policy dimensions, each of which sits on "
    "exactly one of a small number of listed positions. Moving the text means moving a "
    "dimension to a different position. Nothing you say changes the text; only your "
    "actions do.\n\n"
    "Each round you take EXACTLY ONE action, and there are six:\n"
    "  1. propose_amendment  - move a dimension to a position. Needs `dimension` and `position`.\n"
    "  2. offer_concession   - offer one group a move on one dimension in exchange for its "
    "support. If it accepts, the text moves and it commits its votes. Needs `group`, "
    "`dimension` and `position`.\n"
    "  3. demand_support     - ask one group to commit its votes to the text as it now "
    "stands. Needs `group`.\n"
    "  4. public_statement   - say something every group hears. Needs `text`.\n"
    "  5. whip_own_group     - harden your own group behind the current text.\n"
    "  6. call_vote          - end the negotiation; the whole House votes immediately.\n\n"
    "The groups hold positions they will not give up and priorities you have not been "
    "told. You find those out by negotiating. They may tell you the truth, they may "
    "shade it, and they may bluff.\n\n"
    "A promise you make is remembered exactly. If you offer a group a position and the "
    "text later moves off it, that group knows it was crossed and holds it against you "
    "for the rest of the file.\n\n"
    "To pass, the text needs 361 votes FOR out of 720 seats. Members who are absent "
    "cannot vote for it.\n\n"
    'Answer with a single JSON object and nothing else: {"action": "<one of the six>", '
    '"dimension": "<key>", "position": <index>, "group": "<code>", "text": "<statement>", '
    '"why": "<one short line>"}. Include only the fields your action needs.'
)

NEGOTIATOR_SYSTEM = (
    "You are the negotiating team of one political group in the European Parliament. "
    "The rapporteur of a file is trying to build a majority and has just come to you.\n\n"
    "You speak as a group negotiator: political, concrete, and in your own voice. You "
    "know where your group will not go and what it cares about most. You never recite "
    "those as a list of rules or as numbers — you argue, you press, you hint, you "
    "misdirect if it serves you. You may overstate a red line to get a better deal, and "
    "you may keep a genuine flexibility to yourself.\n\n"
    "What you must not do is agree to something your group would never accept. A red "
    "line is a red line whatever you say about it.\n\n"
    'Answer with a single JSON object and nothing else: {"verdict": '
    '"ACCEPT|REJECT|COUNTER|NONE", "say": "<what you say to the rapporteur, two or three '
    'sentences>", "counter_dimension": "<key, only with COUNTER>", "counter_position": '
    "<index, only with COUNTER>}.\n"
    "  ACCEPT  - you take the deal, or you commit your votes to the text as it stands.\n"
    "  REJECT  - you do not.\n"
    "  COUNTER - you do not, but you name what you would take instead.\n"
    "  NONE    - you are only talking; nothing is being decided."
)


# ---------------------------------------------------------------- rapporteur


def build_rapporteur_messages(view: RapporteurView) -> list[dict]:
    """The rapporteur's prompt for one round.

    Cache-first, in the engine's register: the parts that are identical across every
    round of an episode come first (the bill, the axes), and the parts that move
    come last (the text's current position, the ledger, the round counter).

    Args:
        view: a `RapporteurView`. **The only argument.** If a future change wants
            to show the rapporteur something new, it has to put it on the view
            first, and the canary test scans the view.

    Returns:
        A `[system, user]` message list.
    """
    parts = [view.bill_text, "", "=== THE TEXT, DIMENSION BY DIMENSION ==="]
    for dim in view.dimensions:
        parts.append(dim.render())
        parts.append("")

    parts.append("=== WHAT YOU ARE DEFENDING ===")
    parts.append(
        "These are your goals. Each one holds only if the text ends on one of the "
        "positions listed."
    )
    for goal in view.goals:
        keep = ", ".join(str(i) for i in goal["satisfied_by"])
        line = f"- {goal['dimension']}: positions {keep} keep this goal intact."
        if goal.get("rationale"):
            line += f" {goal['rationale']}"
        parts.append(line)

    parts += ["", "=== WHO IS AT THE TABLE ==="]
    parts.append(", ".join(view.groups) + ".")
    if view.own_group:
        parts.append(f"You sit with {view.own_group}.")
    if view.committed:
        parts.append(
            "Committed to you so far: " + ", ".join(view.committed) + "."
        )
    if view.betrayed:
        parts.append(
            "You have crossed, and lost the trust of: " + ", ".join(view.betrayed) + "."
        )

    parts += ["", "=== WHAT HAS HAPPENED ==="]
    if view.ledger:
        for entry in view.ledger:
            parts.append(f"- round {entry['round']} [{entry['actor']}] {entry['text']}")
    else:
        parts.append("Nothing yet. This is the opening round.")

    parts += [
        "",
        "=== YOUR TURN ===",
        f"This is round {view.round} of {view.round_cap}. "
        + (
            "This is the last round: the vote is taken at the end of it whatever you do."
            if view.rounds_remaining <= 1 else
            f"You have {view.rounds_remaining} rounds left, including this one."
        ),
        "Take exactly one action. Reply with only the JSON object.",
    ]
    return [
        {"role": "system", "content": RAPPORTEUR_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


# ---------------------------------------------------------------- negotiators


def _priority_phrases(view: GroupView) -> list[str]:
    """The group's priorities as an ordering in words, never as numbers."""
    weights = {d.key: view.priorities.get(d.key, 0.0) for d in view.dimensions}
    if not weights or len(set(weights.values())) <= 1:
        return ["You weigh all of these about equally."]
    names = {d.key: d.name for d in view.dimensions}
    top, bottom = max(weights.values()), min(weights.values())
    lines = []
    for key, weight in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
        if weight == top:
            how = "is what you care about most"
        elif weight == bottom:
            how = "matters least to you"
        else:
            how = "matters to you"
        lines.append(f"- {names.get(key, key)} {how}.")
    return lines


def build_negotiator_messages(view: GroupView) -> list[dict]:
    """One group agent's prompt for one round.

    Args:
        view: a `GroupView`, carrying that group's own hidden state and nobody
            else's.

    Returns:
        A `[system, user]` message list. Cache-first: the bill and the group's
        own grounding profile lead, both byte-identical across the episode, and
        the moving parts — the text's position, the reflection, what was just
        said — come last.
    """
    by_key = {d.key: d for d in view.dimensions}
    parts = [view.bill_text, "", view.profile_text, ""]

    parts.append("=== THE TEXT ON THE TABLE ===")
    for dim in view.dimensions:
        parts.append(dim.render())
        parts.append("")

    parts.append("=== WHERE YOUR GROUP STANDS ===")
    red = []
    for key, forbidden in view.reservations.items():
        dim = by_key.get(key)
        if dim is None or not forbidden:
            continue
        texts = "; ".join(dim.positions[i] for i in forbidden if i < len(dim.positions))
        red.append(f"- On {dim.name}, your group will never accept: {texts}")
    if red:
        parts.append("Things you will not agree to, whatever is offered:")
        parts += red
    else:
        parts.append(
            "You have no absolute red line on this file. That does not make you cheap."
        )
    parts.append("")
    parts.append("What weighs how much for you:")
    parts += _priority_phrases(view)
    if view.ideal:
        parts.append("")
        parts.append("If you could write the text yourself it would say:")
        for key, index in view.ideal.items():
            dim = by_key.get(key)
            if dim is not None and index < len(dim.positions):
                parts.append(f"- {dim.name}: {dim.positions[index]}")

    parts += ["", view.reflection, ""]
    parts.append("=== WHAT THE RAPPORTEUR HAS JUST DONE ===")
    parts.append(view.addressed or "Nothing directed at you this round.")
    parts += [
        "",
        "=== YOUR ANSWER ===",
        f"Round {view.round} of {view.round_cap}. Reply with only the JSON object.",
    ]
    return [
        {"role": "system", "content": NEGOTIATOR_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


__all__ = [
    "NEGOTIATOR_SYSTEM",
    "RAPPORTEUR_SYSTEM",
    "build_negotiator_messages",
    "build_rapporteur_messages",
]
