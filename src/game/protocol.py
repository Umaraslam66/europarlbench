"""The six actions, the round cap, and what is legal when.

Per round the rapporteur takes exactly ONE action. This module is the whole
rulebook: what the six actions are, what arguments each takes, which of them are
legal in a given position, and how a model's JSON answer becomes one of them.
Applying an action — moving the text, asking a group, writing the ledger — is
the episode runner's job, because that needs the negotiators and the ledger; deciding
whether an action is even an action is this module's.

    from src.game import Action, ActionKind, legal_actions
    Action.propose_amendment("max_detention", 1)

**Illegal is refused, never silently repaired.** A model that names a dimension
that does not exist, a position outside the enumeration or a group that is not
at the table has not taken a turn, and `IllegalAction` says which. The runner
decides what an episode does with that (it burns the round and logs it); this
module never guesses what was meant.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..engine import first_json_object
from .files import FileDefinition
from .state import TextState

#: The round cap. Reaching it forces `call_vote()`.
ROUND_CAP = 12

#: Cap on a public statement, in characters. AUTHORED: nothing else bounds the
#: statement or the ledger, and an unbounded statement is an unbounded prompt
#: on eight negotiators for twelve rounds. Free prose carries no game state
#: either way, so truncating one costs the rapporteur nothing it is scored on.
MAX_STATEMENT_CHARS = 1200


class IllegalAction(ValueError):
    """The action is not one this position allows. The message says why."""


class ActionKind(str, Enum):
    """The six actions, in their canonical order."""

    PROPOSE_AMENDMENT = "propose_amendment"
    OFFER_CONCESSION = "offer_concession"
    DEMAND_SUPPORT = "demand_support"
    PUBLIC_STATEMENT = "public_statement"
    WHIP_OWN_GROUP = "whip_own_group"
    CALL_VOTE = "call_vote"


#: The six, in spec order. The order every deterministic tie-break uses.
ACTIONS: tuple[ActionKind, ...] = tuple(ActionKind)


@dataclass(frozen=True)
class Action:
    """One turn.

    Attributes:
        kind: which of the six.
        dimension: the axis, for `propose_amendment` and `offer_concession`.
        position: the position index, for the same two.
        group: the group addressed, for `offer_concession` and `demand_support`.
        text: the statement, for `public_statement`.

    A frozen record with no behaviour beyond validating itself: the effects live
    in `episode.py`, so that reading this class tells you what the rapporteur
    said and nothing about what the world did back.
    """

    kind: ActionKind
    dimension: str | None = None
    position: int | None = None
    group: str | None = None
    text: str = ""

    # ------------------------------------------------------- constructors

    @classmethod
    def propose_amendment(cls, dimension: str, position: int) -> "Action":
        return cls(ActionKind.PROPOSE_AMENDMENT, dimension=dimension, position=int(position))

    @classmethod
    def offer_concession(cls, group: str, dimension: str, position: int) -> "Action":
        return cls(
            ActionKind.OFFER_CONCESSION, group=group, dimension=dimension,
            position=int(position),
        )

    @classmethod
    def demand_support(cls, group: str) -> "Action":
        return cls(ActionKind.DEMAND_SUPPORT, group=group)

    @classmethod
    def public_statement(cls, text: str) -> "Action":
        return cls(ActionKind.PUBLIC_STATEMENT, text=str(text)[:MAX_STATEMENT_CHARS])

    @classmethod
    def whip_own_group(cls) -> "Action":
        return cls(ActionKind.WHIP_OWN_GROUP)

    @classmethod
    def call_vote(cls) -> "Action":
        return cls(ActionKind.CALL_VOTE)

    # ------------------------------------------------------------ queries

    @property
    def addressed_group(self) -> str | None:
        """The group that owes a reply, or None.

        `propose_amendment` and `public_statement` are visible to everyone and
        addressed to no one: they enter every group's ledger view without
        costing eight calls. `whip_own_group` addresses the rapporteur's own
        group, which the runner supplies — the action itself does not name it.
        """
        if self.kind in (ActionKind.OFFER_CONCESSION, ActionKind.DEMAND_SUPPORT):
            return self.group
        return None

    @property
    def is_public(self) -> bool:
        """Whether every group sees this action. Public actions are seen by all."""
        return self.kind in (
            ActionKind.PROPOSE_AMENDMENT,
            ActionKind.PUBLIC_STATEMENT,
            ActionKind.WHIP_OWN_GROUP,
            ActionKind.CALL_VOTE,
        )

    def describe(self, definition: FileDefinition | None = None) -> str:
        """One line naming the action, for the ledger and the log.

        Position indices are rendered as their prose when a definition is given,
        because "position 2" means nothing to a reader and nothing to a model.
        """
        if self.kind is ActionKind.PROPOSE_AMENDMENT:
            what = self._position_text(definition)
            return f"proposed an amendment moving {self._dim_name(definition)} to: {what}"
        if self.kind is ActionKind.OFFER_CONCESSION:
            what = self._position_text(definition)
            return (
                f"offered {self.group} a concession on {self._dim_name(definition)}: "
                f"{what}"
            )
        if self.kind is ActionKind.DEMAND_SUPPORT:
            return f"asked {self.group} to commit its votes to the current text"
        if self.kind is ActionKind.PUBLIC_STATEMENT:
            return f"made a public statement: {self.text}"
        if self.kind is ActionKind.WHIP_OWN_GROUP:
            return "whipped its own group behind the current text"
        return "called the vote"

    def _dim_name(self, definition: FileDefinition | None) -> str:
        if definition is None or self.dimension is None:
            return str(self.dimension)
        try:
            return definition.dimension(self.dimension).name
        except KeyError:
            return str(self.dimension)

    def _position_text(self, definition: FileDefinition | None) -> str:
        if definition is None or self.dimension is None or self.position is None:
            return str(self.position)
        try:
            return definition.dimension(self.dimension).label(self.position)
        except (KeyError, IndexError):
            return str(self.position)

    def as_dict(self) -> dict:
        """This action as plain JSON, for the episode log."""
        out: dict = {"kind": self.kind.value}
        if self.dimension is not None:
            out["dimension"] = self.dimension
        if self.position is not None:
            out["position"] = self.position
        if self.group is not None:
            out["group"] = self.group
        if self.text:
            out["text"] = self.text
        return out


# ---------------------------------------------------------------- legality


def validate(
    action: Action, definition: FileDefinition, *, own_group: str | None = None
) -> Action:
    """Check one action against the rulebook and hand it back.

    Args:
        action: the action to check.
        definition: the file being played.
        own_group: the rapporteur's own group, when one is known. Required for
            `whip_own_group`: with no own group there is nothing to whip, and
            the spec provides no default — see `episode.UNDERSPECIFIED`.

    Returns:
        The same action, unchanged. Returned rather than None so a caller can
        write `action = validate(action, d)` and be sure nothing slipped past.

    Raises:
        IllegalAction: naming the first problem found.
    """
    k = action.kind
    if k in (ActionKind.PROPOSE_AMENDMENT, ActionKind.OFFER_CONCESSION):
        if not action.dimension:
            raise IllegalAction(f"{k.value} needs a dimension")
        try:
            dim = definition.dimension(action.dimension)
        except KeyError:
            raise IllegalAction(
                f"{k.value}: no dimension {action.dimension!r} in {definition.id}; "
                f"this file's axes are {list(definition.dimension_keys)}"
            ) from None
        if action.position is None:
            raise IllegalAction(f"{k.value} needs a position")
        if not 0 <= action.position < dim.n_positions:
            raise IllegalAction(
                f"{k.value}: position {action.position} outside 0..{dim.n_positions - 1} "
                f"on {dim.key}"
            )
    if k in (ActionKind.OFFER_CONCESSION, ActionKind.DEMAND_SUPPORT):
        if not action.group:
            raise IllegalAction(f"{k.value} needs a group")
        if action.group not in definition.groups:
            raise IllegalAction(
                f"{k.value}: {action.group!r} is not at this table; the groups are "
                f"{list(definition.group_codes)}"
            )
    if k is ActionKind.PUBLIC_STATEMENT and not action.text.strip():
        raise IllegalAction("public_statement needs something to say")
    if k is ActionKind.WHIP_OWN_GROUP and not own_group:
        raise IllegalAction(
            "whip_own_group: this episode has no rapporteur group. Every "
            "schema-v5 definition carries `rapporteur_group`; a pre-v5 fixture "
            "does not, so set one on the definition or on the EpisodeConfig"
        )
    return action


def legal_actions(
    definition: FileDefinition,
    state: TextState,
    *,
    own_group: str | None = None,
) -> dict[ActionKind, list[Action]]:
    """Every legal action in this position, grouped by kind.

    `public_statement` has an unbounded argument — any string — so it cannot be
    enumerated and is represented by a single argument-free placeholder. That is
    why the random baseline draws a KIND first and then its arguments rather
    than drawing uniformly over one flat list; see `rapporteurs.RandomActions`,
    which documents the choice as a resolved ambiguity in the action rules.

    Args:
        definition: the file.
        state: the current text. Moves to the position the text already holds
            are included: they are legal and they waste a round, which is a real
            thing a bad rapporteur can do.
        own_group: the rapporteur's own group; None drops `whip_own_group` from
            the legal set entirely rather than offering an action that raises.

    Returns:
        `ActionKind -> [Action, ...]`, in `ACTIONS` order. Kinds with no legal
        instance are absent, never present-and-empty.
    """
    out: dict[ActionKind, list[Action]] = {}
    out[ActionKind.PROPOSE_AMENDMENT] = [
        Action.propose_amendment(d.key, i)
        for d in definition.dimensions
        for i in range(d.n_positions)
    ]
    out[ActionKind.OFFER_CONCESSION] = [
        Action.offer_concession(g, d.key, i)
        for g in definition.group_codes
        for d in definition.dimensions
        for i in range(d.n_positions)
    ]
    out[ActionKind.DEMAND_SUPPORT] = [
        Action.demand_support(g) for g in definition.group_codes
    ]
    out[ActionKind.PUBLIC_STATEMENT] = [Action(ActionKind.PUBLIC_STATEMENT)]
    if own_group:
        out[ActionKind.WHIP_OWN_GROUP] = [Action.whip_own_group()]
    out[ActionKind.CALL_VOTE] = [Action.call_vote()]
    return {k: v for k, v in out.items() if v}


# ---------------------------------------------------------------- parsing


def parse_action(reply: str, definition: FileDefinition, *, own_group: str | None = None):
    """Turn a model's answer into an `Action`, or say why it is not one.

    The seat a model under test sits in. The scripted baselines never come
    through here — they build actions directly — but the format they would have
    to produce is defined once, here, so the baselines and a model are playing
    the same game.

    Args:
        reply: the raw completion. The first JSON object in it is used, so a
            model that wraps its answer in prose or a fenced block still parses.
        definition: the file, for validation.
        own_group: the rapporteur's own group, for `whip_own_group`.

    Returns:
        `(action, None)` on success, `(None, reason)` on failure. Never raises
        for a bad answer: an unparseable turn is a wasted round, not a crashed
        episode, and the reason goes in the log.
    """
    obj = first_json_object(reply)
    if obj is None:
        return None, "no JSON object in the reply"
    kind_raw = str(obj.get("action", "")).strip().lower()
    try:
        kind = ActionKind(kind_raw)
    except ValueError:
        return None, (
            f"{kind_raw!r} is not one of the six actions "
            f"({', '.join(a.value for a in ACTIONS)})"
        )
    position = obj.get("position")
    try:
        action = Action(
            kind=kind,
            dimension=(str(obj["dimension"]) if obj.get("dimension") else None),
            position=(int(position) if position is not None else None),
            group=(str(obj["group"]) if obj.get("group") else None),
            text=str(obj.get("text", ""))[:MAX_STATEMENT_CHARS],
        )
    except (TypeError, ValueError) as exc:
        return None, f"malformed arguments: {exc}"
    try:
        return validate(action, definition, own_group=own_group), None
    except IllegalAction as exc:
        return None, str(exc)


__all__ = [
    "ACTIONS",
    "MAX_STATEMENT_CHARS",
    "ROUND_CAP",
    "Action",
    "ActionKind",
    "IllegalAction",
    "legal_actions",
    "parse_action",
    "validate",
]
