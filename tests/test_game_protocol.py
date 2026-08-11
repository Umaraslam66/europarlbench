"""The six actions and the rulebook around them.

Illegal is refused and never silently repaired: a model that names an axis that
does not exist has not taken a turn, and the runner has to be able to tell.
"""

from __future__ import annotations

import pytest

from src.game import ACTIONS, ROUND_CAP, Action, ActionKind, IllegalAction, legal_actions
from src.game.protocol import MAX_STATEMENT_CHARS, parse_action, validate


def test_there_are_exactly_six_actions_in_the_spec_order():
    assert [a.value for a in ACTIONS] == [
        "propose_amendment", "offer_concession", "demand_support",
        "public_statement", "whip_own_group", "call_vote",
    ]


def test_the_round_cap_is_twelve():
    assert ROUND_CAP == 12


def test_only_two_actions_address_a_group(synthetic):
    """§3: every group sees public actions; only the addressed one answers, which
    is what keeps a public statement from costing eight calls."""
    assert Action.offer_concession("EPP", "budget_size", 0).addressed_group == "EPP"
    assert Action.demand_support("SD").addressed_group == "SD"
    assert Action.propose_amendment("budget_size", 0).addressed_group is None
    assert Action.public_statement("hello").addressed_group is None
    assert Action.whip_own_group().addressed_group is None
    assert Action.call_vote().addressed_group is None


def test_public_actions_are_the_four_everyone_sees():
    assert Action.propose_amendment("x", 0).is_public
    assert Action.public_statement("hi").is_public
    assert Action.whip_own_group().is_public
    assert Action.call_vote().is_public
    assert not Action.offer_concession("EPP", "x", 0).is_public
    assert not Action.demand_support("EPP").is_public


# ---------------------------------------------------------------- legality


def test_an_unknown_dimension_is_refused_with_the_axes_named(synthetic):
    with pytest.raises(IllegalAction, match="no dimension 'invented'"):
        validate(Action.propose_amendment("invented", 0), synthetic)


def test_a_position_outside_the_enumeration_is_refused(synthetic):
    with pytest.raises(IllegalAction, match="outside 0..2"):
        validate(Action.propose_amendment("budget_size", 5), synthetic)


def test_a_group_not_at_the_table_is_refused(synthetic):
    with pytest.raises(IllegalAction, match="not at this table"):
        validate(Action.demand_support("NI"), synthetic)


def test_an_empty_public_statement_is_refused(synthetic):
    with pytest.raises(IllegalAction, match="something to say"):
        validate(Action(ActionKind.PUBLIC_STATEMENT, text="   "), synthetic)


def test_whipping_with_no_own_group_is_refused_rather_than_guessed(synthetic):
    """The §2 schema has no `rapporteur_group` field; inventing one would put a
    silent design decision inside a mechanic."""
    with pytest.raises(IllegalAction, match="no rapporteur group"):
        validate(Action.whip_own_group(), synthetic, own_group=None)
    validate(Action.whip_own_group(), synthetic, own_group="RENEW")


def test_a_statement_is_truncated_rather_than_refused():
    action = Action.public_statement("x" * (MAX_STATEMENT_CHARS + 500))
    assert len(action.text) == MAX_STATEMENT_CHARS


# ---------------------------------------------------------------- enumeration


def test_legal_actions_enumerate_every_dimension_position_and_group(synthetic):
    options = legal_actions(synthetic, __import__(
        "src.game", fromlist=["TextState"]).TextState.opening(synthetic))
    n_positions = sum(d.n_positions for d in synthetic.dimensions)
    assert len(options[ActionKind.PROPOSE_AMENDMENT]) == n_positions
    assert len(options[ActionKind.OFFER_CONCESSION]) == n_positions * 8
    assert len(options[ActionKind.DEMAND_SUPPORT]) == 8
    assert len(options[ActionKind.PUBLIC_STATEMENT]) == 1
    assert len(options[ActionKind.CALL_VOTE]) == 1


def test_whip_is_absent_from_the_legal_set_when_there_is_no_own_group(synthetic):
    """Absent, not present-and-raising: an action offered must be an action takeable."""
    from src.game import TextState

    state = TextState.opening(synthetic)
    assert ActionKind.WHIP_OWN_GROUP not in legal_actions(synthetic, state)
    assert ActionKind.WHIP_OWN_GROUP in legal_actions(synthetic, state, own_group="RENEW")


# ---------------------------------------------------------------- parsing


def test_a_model_answer_wrapped_in_prose_still_parses(synthetic):
    reply = (
        "I think the right move is to give EPP something.\n"
        '```json\n{"action": "offer_concession", "group": "EPP", '
        '"dimension": "scope_of_rules", "position": 0}\n```\nThat should hold.'
    )
    action, error = parse_action(reply, synthetic)
    assert error is None
    assert action.kind is ActionKind.OFFER_CONCESSION
    assert (action.group, action.dimension, action.position) == ("EPP", "scope_of_rules", 0)


def test_an_unparseable_answer_is_a_wasted_round_not_a_crash(synthetic):
    action, error = parse_action("no json here at all", synthetic)
    assert action is None
    assert "no JSON object" in error


def test_a_seventh_action_is_named_as_not_one_of_the_six(synthetic):
    action, error = parse_action('{"action": "bribe_everyone"}', synthetic)
    assert action is None
    assert "not one of the six actions" in error


def test_an_illegal_argument_comes_back_as_the_reason(synthetic):
    action, error = parse_action(
        '{"action": "propose_amendment", "dimension": "budget_size", "position": 9}',
        synthetic,
    )
    assert action is None
    assert "outside 0..2" in error


def test_describe_renders_the_position_as_prose_not_as_an_index(synthetic):
    """"position 2" means nothing to a reader and nothing to a model."""
    text = Action.propose_amendment("budget_size", 2).describe(synthetic)
    assert "a large new fund" in text
    assert synthetic.dimension("budget_size").name in text
