"""The file definition and the text vector: `src.game.files` and `src.game.state`.

The two metrics that are pure functions of the vector — goal survival and
concession spend — are pinned here, including the two readings of the spend rule
that `concession_spend` had to resolve. Everything is arithmetic; no database,
no model, no money.
"""

from __future__ import annotations

import json

import pytest

from src.game import (
    GROUP_CODES, IdealMissing, TextState, concession_spend, goal_survival, goals_intact,
    load_definition,
)
from src.game.files import from_dict


# ---------------------------------------------------------------- the fixture


def test_the_fixture_is_labelled_as_a_fixture_everywhere_it_could_be_mistaken():
    """A synthetic definition loose in `evals/v2/files` would be a fabricated result."""
    from tests.conftest import SYNTHETIC_PATH

    raw = json.loads(SYNTHETIC_PATH.read_text())
    assert raw["NOT_A_REAL_FILE"] is True
    assert "SYNTHETIC TEST FIXTURE" in raw["_warning"]
    assert "NOT" in raw["_warning"]
    assert "SYNTHETIC" in raw["title"]
    assert SYNTHETIC_PATH.parent.parts[-3:] == ("tests", "fixtures", "v2")


def test_the_synthetic_definition_loads_with_both_in_flight_fields(synthetic):
    """`ideal` and `enacted_positions` are what the frozen spec added; the
    fixture carries both so the full episode can be played end to end."""
    assert synthetic.enacted_positions is not None
    assert all(synthetic.group(c).ideal is not None for c in synthetic.group_codes)
    assert synthetic.group_codes == GROUP_CODES


def test_the_committed_definitions_all_load(real_definitions):
    """Whatever the authoring task has landed, the loader reads it."""
    for d in real_definitions:
        assert d.id
        assert d.dimensions and d.goals
        assert set(d.group_codes) <= set(GROUP_CODES)
        assert d.initial_positions().keys() == {x.key for x in d.dimensions}


def test_episode_seeds_are_the_file_seed_plus_the_episode_index(synthetic):
    """Episode e of file f uses seed(f) + e."""
    assert synthetic.episode_seed(0) == synthetic.seed
    assert synthetic.episode_seed(2) == synthetic.seed + 2


# ---------------------------------------------------------------- refusal


def _mutate(raw: dict, **changes) -> dict:
    out = json.loads(json.dumps(raw))
    out.update(changes)
    return out


def test_a_goal_on_an_unknown_dimension_is_refused(synthetic_raw):
    bad = json.loads(json.dumps(synthetic_raw))
    bad["rapporteur_goals"][0]["dimension"] = "no_such_axis"
    with pytest.raises(ValueError, match="unknown dimension"):
        from_dict(bad)


def test_an_ideal_outside_the_enumeration_is_refused(synthetic_raw):
    """Silently loading it would distort every satisfaction figure in the episode."""
    bad = json.loads(json.dumps(synthetic_raw))
    bad["groups"]["EPP"]["ideal"]["budget_size"] = 99
    with pytest.raises(ValueError, match="ideal index 99 out of range"):
        from_dict(bad)


def test_a_reservation_outside_the_enumeration_is_refused(synthetic_raw):
    bad = json.loads(json.dumps(synthetic_raw))
    bad["groups"]["SD"]["reservations"]["budget_size"] = [7]
    with pytest.raises(ValueError, match="reservation index 7 out of range"):
        from_dict(bad)


def test_a_rapporteur_group_not_at_the_table_is_refused(synthetic_raw):
    bad = _mutate(synthetic_raw, rapporteur_group="NI")
    with pytest.raises(ValueError, match="rapporteur_group"):
        from_dict(bad)


def test_a_definition_without_ideal_still_loads(synthetic_raw):
    """The three committed exemplars predate the `ideal` completion; refusing to
    load them would make the loader unusable on the current slate."""
    bad = json.loads(json.dumps(synthetic_raw))
    for group in bad["groups"].values():
        group.pop("ideal")
    d = from_dict(bad)
    assert d.group("EPP").ideal is None


# ---------------------------------------------------------------- the vector


def test_the_opening_state_is_every_dimensions_initial_position(synthetic):
    state = TextState.opening(synthetic)
    assert state.positions == {d.key: d.initial_position for d in synthetic.dimensions}


def test_moving_the_text_leaves_the_original_alone(synthetic):
    """The log keeps every intermediate state; a mutable vector would keep one."""
    a = TextState.opening(synthetic)
    b = a.moved("budget_size", 2)
    assert a["budget_size"] == 1
    assert b["budget_size"] == 2


def test_moving_a_dimension_that_does_not_exist_raises(synthetic):
    with pytest.raises(KeyError):
        TextState.opening(synthetic).moved("invented_axis", 0)


def test_rendering_names_the_axis_and_the_position_and_nothing_else(synthetic):
    """What the House reads is a bill, not a transcript."""
    text = TextState.opening(synthetic).render(synthetic)
    for dim in synthetic.dimensions:
        assert dim.name in text
        assert dim.label(dim.initial_position) in text
    for word in ("reservation", "priority", "theta", "satisfaction"):
        assert word not in text.lower()


# ---------------------------------------------------------------- the metrics


def test_the_opening_text_keeps_every_goal_on_the_fixture(synthetic):
    """The rapporteur defends the initial text."""
    assert goal_survival(synthetic, TextState.opening(synthetic)) == 1.0
    assert all(goals_intact(synthetic, TextState.opening(synthetic)))


def test_goal_survival_is_the_fraction_of_binary_criteria_that_hold(synthetic):
    state = TextState.opening(synthetic).moved("scope_of_rules", 2)
    assert goal_survival(synthetic, state) == pytest.approx(3 / 4)
    assert goals_intact(synthetic, state) == [True, False, True, True]


def test_movement_toward_the_goal_is_free(synthetic):
    """§5.4: movement away counts, movement toward is free."""
    # review_clause opens at 1 and the goal allows 1 or 2; moving to 2 is toward.
    state = TextState.opening(synthetic).moved("review_clause", 2)
    assert concession_spend(synthetic, state) == 0.0


def test_movement_away_from_the_goal_counts(synthetic):
    state = TextState.opening(synthetic).moved("scope_of_rules", 2)
    assert concession_spend(synthetic, state) == pytest.approx(1 / 4)


def test_moving_within_the_satisfying_set_is_not_spend(synthetic):
    """Distance is to the NEAREST satisfying position, so a move inside the set
    is a distance of zero before and after."""
    state = TextState.opening(synthetic).moved("review_clause", 2)
    assert concession_spend(synthetic, state) == 0.0
    assert goal_survival(synthetic, state) == 1.0


def test_the_denominator_is_every_dimension_including_goal_less_ones(synthetic_raw):
    """The resolved reading of "fraction of dimensions": all of them. A file with
    a goal-less axis has a mechanically lower ceiling on spend, and that is the
    consequence of the wording rather than a silent renormalisation."""
    raw = json.loads(json.dumps(synthetic_raw))
    raw["rapporteur_goals"] = [g for g in raw["rapporteur_goals"]
                               if g["dimension"] != "review_clause"]
    d = from_dict(raw)
    worst = TextState(positions={
        "budget_size": 0, "scope_of_rules": 2, "enforcement_teeth": 2, "review_clause": 0,
    })
    # Three goal-bearing axes all moved away; the fourth cannot count.
    assert concession_spend(d, worst) == pytest.approx(3 / 4)


def test_concession_spend_of_the_opening_text_is_zero(synthetic):
    assert concession_spend(synthetic, TextState.opening(synthetic)) == 0.0


def test_load_definition_records_where_it_came_from():
    from tests.conftest import SYNTHETIC_PATH

    d = load_definition(SYNTHETIC_PATH)
    assert d.source_path == SYNTHETIC_PATH
