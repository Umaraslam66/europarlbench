"""The text, as a vector. Free prose never carries game state.

**The episode in `src.game.v21` does not use this module.** There the negotiated
product IS prose, composed into the chamber's bill context, and no dimension
vector carries game state. What is here is the structured alternative: a text
represented as coordinates rather than words. It stays because the cost model and
the chamber seam are both written against it, and because a structured text is
the one representation in which scoring needs no judgement call at all.

A bill in this representation is not a document, it is a point in the space its
dimensions span: one position index per contested axis. Every action that
changes the bill changes this vector, every metric reads this vector, and the
chamber is shown this vector rendered into prose. Nothing a rapporteur or a
negotiator *says* moves it — only actions do, which is what makes the scoring
deterministic and the game unbluffable at the point where it counts.

    from src.game import TextState
    state = TextState.opening(definition)
    state = state.moved("max_detention", 1)      # frozen; a new state comes back

Two of the outcome metrics live here because both are pure functions of this
vector and the goals: `goal_survival` and `concession_spend`. `passed` and the
headline need a chamber, so they live in `scoring.py`.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .files import Dimension, FileDefinition


@dataclass(frozen=True)
class TextState:
    """Where the text stands, one position index per dimension.

    Frozen on purpose: an episode keeps every intermediate state in its log, and
    a mutable vector would leave that log holding twelve references to one
    object that has been edited twelve times.

    Attributes:
        positions: dimension key -> position index. Always complete — every
            dimension of the file has an entry, from the opening state onward.
    """

    positions: dict[str, int]

    @classmethod
    def opening(cls, definition: FileDefinition) -> "TextState":
        """The text as the game opens: each dimension's `initial_position`."""
        return cls(positions=dict(definition.initial_positions()))

    def __getitem__(self, key: str) -> int:
        return self.positions[key]

    def get(self, key: str, default=None):
        return self.positions.get(key, default)

    def moved(self, key: str, index: int) -> "TextState":
        """This state with one dimension moved.

        Args:
            key: the dimension to move. Must already be in the vector — the
                opening state is complete, so a missing key means the caller
                invented an axis.
            index: the new position index. Range is checked by whoever owns the
                definition — `protocol.validate`, before the action is ever
                applied — not here: this object deliberately does not carry the
                definition.

        Returns:
            A new `TextState`.

        Raises:
            KeyError: `key` is not a dimension of this text.
        """
        if key not in self.positions:
            raise KeyError(f"no dimension {key!r} in this text state")
        return replace(self, positions={**self.positions, key: int(index)})

    def render(self, definition: FileDefinition) -> str:
        """The vector as the prose the chamber is shown.

        This is the only place the text becomes words. It names each axis and
        the position the text currently takes on it, and it says nothing about
        how the text got there — no negotiation history, no group positions, no
        outcome. What the House sees is a bill, not a transcript.

        Args:
            definition: the file whose dimensions to render against.

        Returns:
            A block of text. Empty dimensions cannot occur: the vector is always
            complete.
        """
        lines = ["=== THE TEXT AS IT NOW STANDS ==="]
        for dim in definition.dimensions:
            lines.append(f"{dim.name}: {dim.label(self.positions[dim.key])}")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, int]:
        """A plain copy, for the episode log."""
        return dict(self.positions)


# ---------------------------------------------------------------- the metrics


def goals_intact(definition: FileDefinition, state: TextState) -> list[bool]:
    """Which of the rapporteur's goals hold in this text, in definition order.

    Deterministic and binary: a goal holds when the text's position on its
    dimension is one of the goal's `satisfied_by` indices. No LLM judge anywhere
    near it.
    """
    return [g.holds(state[g.dimension]) for g in definition.goals]


def goal_survival(definition: FileDefinition, state: TextState) -> float:
    """Fraction of the rapporteur's goals whose binary criterion holds.

    Returns:
        0.0 for a file with no goals — vacuous survival is not full survival.
    """
    flags = goals_intact(definition, state)
    return (sum(flags) / len(flags)) if flags else 0.0


def _goal_distance(definition: FileDefinition, dim: Dimension, position: int) -> int | None:
    """How far `position` is from the nearest goal-satisfying position on `dim`.

    Returns:
        The index distance, or None when no goal touches this dimension — a
        dimension the rapporteur was given no cargo on cannot be moved *away
        from* anything.
    """
    targets = [i for g in definition.goals if g.dimension == dim.key for i in g.satisfied_by]
    if not targets:
        return None
    return min(abs(position - i) for i in targets)


def concession_spend(definition: FileDefinition, final: TextState) -> float:
    """Fraction of dimensions the text ended further from the goal than it started.

    Two halves: movement away counts, movement toward is free; distance is
    position-index distance within the dimension's pre-registered ordering.

    Two readings the rule leaves open, resolved here and stated so they are
    inspectable rather than buried:

    * **The denominator is every dimension of the file**, which is what "fraction
      of dimensions" says. A dimension carrying no goal can never enter the
      numerator (there is nothing to be further from), so a file with goal-less
      axes has a mechanically lower ceiling on spend — which is the honest
      consequence of the wording rather than a silent renormalisation.
    * **A dimension carrying several goals** takes the distance to the nearest
      satisfying position of any of them.

    Args:
        definition: the file, for the dimensions, their orderings and the goals.
        final: the text at the end of the episode.

    Returns:
        A fraction in 0..1. 0.0 for a file with no dimensions.
    """
    if not definition.dimensions:
        return 0.0
    spent = 0
    for dim in definition.dimensions:
        before = _goal_distance(definition, dim, dim.initial_position)
        after = _goal_distance(definition, dim, final[dim.key])
        if before is None or after is None:
            continue
        spent += int(after > before)
    return spent / len(definition.dimensions)


__all__ = ["TextState", "concession_spend", "goal_survival", "goals_intact"]
