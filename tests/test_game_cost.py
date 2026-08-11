"""The pre-run cost estimate and the 70% balance gate.

Two things are being pinned. First, that the estimate reuses the engine's
machinery rather than growing a second copy of it — the arithmetic, the calibration
against the last recorded run of the same shape, and the gate threshold all come
from modules that already exist, and this suite asserts they are the same
objects. Second, that the estimate is measured on real prompts rather than
guessed, rather than being "a guess about prompt length".

Machine-local: measuring real prompts needs the database. No API call is made —
`remaining_balance()` is stubbed out, because a test that reached the network to
price a run would be a test that behaves differently depending on the account.
"""

from __future__ import annotations

import pytest

from src.engine import EngineConfig
from src.game import EpisodeChamber, estimate_episode, print_episode_estimate
from src.game.cost import BASELINE_NEGOTIATOR_CALLS, CHARS_PER_TOKEN
from tests.conftest import skip_without_db


@pytest.fixture(scope="module")
def chamber():
    """The DB guard for this module: everything that measures real prompts hangs
    off this fixture, so one skip here takes the whole group with it. The tests
    below that need no database — the gate, the module boundary, the recorded
    usage rates — keep running on a clean clone."""
    skip_without_db()
    from src.agents.profile import ProfileStore

    store = ProfileStore(manifesto_chars=0)
    try:
        yield EpisodeChamber(
            store=store, conn=store.conn,
            config=EngineConfig(set="pilot", deliberate=True),
        )
    finally:
        store.close()


@pytest.fixture
def no_network(monkeypatch):
    """Stub the two lookups that touch the network.

    The estimator makes no model call, but it does read live prices and the live
    balance — the same two the engine's own estimator reads. A test that let either
    through would price a run differently depending on the account and the day.
    """
    import src.game.cost as cost

    class _Balance:
        remaining = 40.0
        live = False

        def render(self):
            return "  balance: $40.00 (stub)"

    monkeypatch.setattr(cost, "remaining_balance", lambda: _Balance())
    monkeypatch.setattr(cost, "model_prices", lambda name: (0.25, 1.00))
    return _Balance


@pytest.fixture(scope="module")
def synthetic_module():
    from src.game import load_definition
    from tests.conftest import SYNTHETIC_PATH

    return load_definition(SYNTHETIC_PATH)


# ---------------------------------------------------------------- reuse


def test_there_is_exactly_one_spend_gate_and_the_game_uses_it():
    """"Reuse, don't duplicate" — asserted as object identity, not by reading.

    A second copy of a spend gate is how a spend gate stops being a gate, so
    the threshold has exactly one definition (`src.engine.MAX_BALANCE_SHARE`),
    exactly one reader (`balance_gate()`), and `src/game/cost.py` reaches both
    through the engine seam instead of writing 0.70 down again.
    """
    import src.engine
    import src.game.cost as cost
    from src.engine import balance_gate, estimate_cost, render_cost
    from src.evals.cost import estimate, render

    assert estimate_cost is estimate
    assert render_cost is render
    assert balance_gate() == src.engine.MAX_BALANCE_SHARE == 0.70

    # the game holds the gate through the seam — the same function object, not
    # a threshold of its own
    assert cost.balance_gate is src.engine.balance_gate
    assert cost.check_spend is src.engine.check_spend

    # ...and the game writes the threshold down nowhere. `EpisodeCostEstimate`
    # defaults its `gate` by CALLING `balance_gate()`, so an estimate built
    # under a changed `EPB_MAX_BALANCE_SHARE` reports the gate actually in
    # force. A literal here would be a second copy that silently disagrees with
    # the gate the run was refused by, so the source is checked for one.
    import inspect

    from src.game.cost import EpisodeCostEstimate

    assert not hasattr(cost, "MAX_BALANCE_SHARE")
    assert not hasattr(cost, "balance_share")
    assert EpisodeCostEstimate(
        episodes=1, member_calls=0, negotiator_calls=0, total_calls=0,
        avg_member_prompt_tokens=0.0, avg_negotiator_prompt_tokens=0.0,
        list_price_usd=0.0,
    ).gate == src.engine.balance_gate()

    source = inspect.getsource(cost)
    assert "0.70" not in source and "0.7\n" not in source, (
        "src/game/cost.py writes the spend threshold down as a literal; it must "
        "only ever call balance_gate()"
    )


def test_the_game_reaches_the_lower_layers_only_through_the_engine_seam():
    """Module boundary, checked on the source rather than trusted.

    `src/game` may import `src.engine`; it may not reach past it into
    `src.agents` or `src.evals`. The engine is where those get wrapped, and a
    deep import is how that seam quietly stops being one.
    """
    import pathlib
    import re

    game = pathlib.Path("src/game")
    offenders = []
    for path in sorted(game.glob("*.py")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"^\s*(from \.\.(agents|evals)|from src\.(agents|evals)|import src\.(agents|evals))", line):
                offenders.append(f"{path}:{n}: {line.strip()}")
    assert offenders == [], "deep imports past the engine seam:\n" + "\n".join(offenders)


def test_the_baseline_call_counts_are_bounded_by_the_round_cap():
    from src.game import ROUND_CAP

    assert BASELINE_NEGOTIATOR_CALLS["call-vote-immediately"] == 0.0
    for name, calls in BASELINE_NEGOTIATOR_CALLS.items():
        assert 0.0 <= calls <= ROUND_CAP, name


# ---------------------------------------------------------------- measuring


def test_the_estimate_measures_real_prompts_rather_than_guessing(
    synthetic_module, chamber, no_network
):
    est = estimate_episode(synthetic_module, chamber, episodes=1)
    # A real member prompt on this file is thousands of characters, not a guess.
    assert est.avg_member_prompt_tokens > 200
    assert est.avg_negotiator_prompt_tokens > 200
    assert CHARS_PER_TOKEN == 4.0


def test_the_calls_are_one_per_present_member_plus_the_negotiation(
    synthetic_module, chamber, no_network
):
    """Absent members are never asked, so attendance is a real reduction in
    calls and not a rounding."""
    est = estimate_episode(
        synthetic_module, chamber, episodes=3, negotiator_calls_per_episode=12
    )
    seats = len(chamber.roster(synthetic_module).members)
    assert est.negotiator_calls == 36
    assert 0 < est.member_calls < seats * 3
    assert est.total_calls == est.member_calls + est.negotiator_calls
    assert est.episodes == 3


def test_the_immediate_baseline_costs_nothing_on_the_negotiation_side(
    synthetic_module, chamber, no_network
):
    est = estimate_episode(
        synthetic_module, chamber, episodes=1,
        negotiator_calls_per_episode=BASELINE_NEGOTIATOR_CALLS["call-vote-immediately"],
    )
    assert est.negotiator_calls == 0
    assert est.member_calls > 0


def test_more_episodes_cost_proportionally_more(synthetic_module, chamber, no_network):
    one = estimate_episode(synthetic_module, chamber, episodes=1)
    three = estimate_episode(synthetic_module, chamber, episodes=3)
    assert three.member_calls == one.member_calls * 3
    assert three.list_price_usd == pytest.approx(one.list_price_usd * 3, rel=1e-6)


def test_the_gate_figure_prefers_the_calibrated_cost_when_there_is_one(
    synthetic_module, chamber, no_network
):
    est = estimate_episode(synthetic_module, chamber, episodes=1)
    if est.calibrated_usd is None:
        assert est.cost_for_gate == est.list_price_usd
        assert any("NOT calibrated" in n or "No dollar figure" in n for n in est.notes)
    else:
        assert est.cost_for_gate == est.calibrated_usd
        assert est.calibration_source


def test_the_share_of_balance_is_computed_against_the_gate(
    synthetic_module, chamber, no_network
):
    est = estimate_episode(synthetic_module, chamber, episodes=1)
    assert est.gate == 0.70
    assert est.balance_remaining == 40.0
    assert est.share_of_balance == pytest.approx(est.cost_for_gate / 40.0)


def test_the_estimate_prints_before_anything_is_spent(
    synthetic_module, chamber, no_network, capsys
):
    """§9: a cost estimate is printed before any call, always — including when
    there is nothing to calibrate it against, because which recorded run an
    estimate leans on is money-critical information."""
    printed = print_episode_estimate(synthetic_module, chamber, episodes=3)
    out = capsys.readouterr().out
    assert "Episode plan" in out
    assert synthetic_module.id in out
    assert "measured on real prompts" in out
    # NOT "share of balance": the label names the pool the gate actually
    # divides, which on an account with a grant is not the whole balance.
    assert "share of the remaining balance" in out and "hard limit 70%" in out
    assert printed["calls"] == printed["member_calls"] + printed["negotiator_calls"]
    assert printed["gate"] == 0.70


def test_a_spent_grant_beside_a_live_top_up_gets_its_own_honest_note(
    synthetic_module, chamber, monkeypatch
):
    """It used to print the missing-exchange-rate note, because the share came
    back None and the code guessed why. An empty pool is not a missing rate, and
    sending the reader to set USD_PER_CNY would be sending them to fix the wrong
    thing.

    The balance here is explicitly gated on a spent grant. The DeepSeek parser no
    longer returns that for a topped-up account — with no grant the gate divides
    everything there — but the estimator must still describe whatever basis it is
    given.
    """
    import src.game.cost as cost

    class SpentGrant:
        remaining = 100.0
        currency = "USD"
        granted = 0.0
        topped_up = 100.0
        live = True
        note = ""
        remaining_usd = 100.0
        gate_amount_usd = 0.0
        gate_basis = "granted"
        gate_basis_label = "the free grant"

        def render(self):
            return "  balance: grant spent, $100 topped up"

    monkeypatch.setattr(cost, "remaining_balance", SpentGrant)
    monkeypatch.setattr(cost, "model_prices", lambda name: (0.25, 1.00))
    est = estimate_episode(synthetic_module, chamber, episodes=1)
    joined = " ".join(est.notes)
    assert "USD_PER" not in joined
    assert "the free grant is empty" in joined
    assert "which this exercise does not spend" in joined
    assert est.share_of_balance is None


def test_the_estimate_dict_carries_everything_a_gate_needs(
    synthetic_module, chamber, no_network
):
    est = estimate_episode(synthetic_module, chamber, episodes=1).as_dict()
    assert set(est) >= {
        "episodes", "calls", "member_calls", "negotiator_calls", "cost_usd",
        "cost_usd_list_price", "balance_remaining", "share_of_balance", "gate",
        "calibration_source", "notes",
    }


def test_nothing_but_the_two_price_lookups_reaches_the_network(
    synthetic_module, chamber, no_network
):
    """The estimator prices a run; it must not be able to start one.

    With the price and balance lookups stubbed, the socket layer sees nothing at
    all — so the prompt measuring, the roster read and the arithmetic are all
    genuinely local, and there is no path from this module to a completion.

    `offline.attempts()` accumulates for the life of the process and the guard
    cannot be uninstalled, so this compares its own delta rather than the whole
    list: another test in the suite deliberately attempts a connection, and
    asserting on the total would make this test pass or fail on collection order.
    """
    from src.evals import offline

    offline.block_network()
    before = len(offline.attempts())
    estimate_episode(synthetic_module, chamber, episodes=1)
    assert offline.attempts()[before:] == [], offline.attempts()[before:]


# ------------------------------------------------- measured game rates (§9)


@pytest.fixture
def synthetic_cache(tmp_path):
    """A response-cache namespace with known usage numbers.

    Four responses, 1,000 prompt tokens each, 600 of them prefix-cache hits,
    50 completion tokens each — so the measured hit share is exactly 0.6 and
    the completion mean exactly 50. Two of the four report the hit through
    DeepSeek's `prompt_cache_hit_tokens`, two through OpenAI-style
    `prompt_tokens_details.cached_tokens`, because both shapes are on disk.
    """
    import json

    d = tmp_path / "testprov" / "ab"
    d.mkdir(parents=True)
    for i in range(4):
        usage = {"prompt_tokens": 1000, "completion_tokens": 50}
        if i % 2:
            usage["prompt_cache_hit_tokens"] = 600
        else:
            usage["prompt_tokens_details"] = {"cached_tokens": 600}
        (d / f"entry{i}.json").write_text(json.dumps({"usage": usage}))
    return tmp_path


def test_game_rates_measure_the_recorded_usage_not_an_assumption(synthetic_cache):
    from src.game.cost import game_empirical_rates

    class Row:
        input_per_m = 0.14
        cached_input_per_m = 0.0028
        as_of = "2026-08-01"

    class Prov:
        name = "testprov"

        def resolve_model(self):
            return "some-model"

    import src.game.cost as cost

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cost, "provider_pricing", lambda model, provider=None: Row())
        rates = game_empirical_rates(Prov(), cache_root=synthetic_cache)
    assert rates["n_responses"] == 4
    assert rates["prefix_cache_hit_share"] == pytest.approx(0.6)
    # 0.4 * 0.14 + 0.6 * 0.0028 — the blend, not the miss price
    assert rates["usd_per_m_prompt_effective"] == pytest.approx(0.05768)
    assert rates["completion_tokens_per_call"] == pytest.approx(50.0)
    assert "4 recorded testprov responses" in rates["source"]
    assert "60%" in rates["source"]


def test_game_rates_return_none_when_nothing_is_recorded(tmp_path):
    from src.game.cost import game_empirical_rates

    class Prov:
        name = "emptyprov"

        def resolve_model(self):
            return "some-model"

    assert game_empirical_rates(Prov(), cache_root=tmp_path) is None


def test_the_estimate_prefers_measured_game_rates_over_the_prediction_run(
    synthetic_module, chamber, no_network, monkeypatch
):
    """The §9 recalibration: with recorded responses to measure, the calibrated
    figure prices prompt tokens at the measured effective rate and names the
    measurement as its basis — not the recorded deliberation run."""
    import src.game.cost as cost

    monkeypatch.setattr(
        cost, "game_empirical_rates",
        lambda *a, **kw: {
            "source": "measured on 9,999 recorded responses (stub)",
            "n_responses": 9999,
            "prompt_tokens": 1,
            "prefix_cache_hit_share": 0.6,
            "usd_per_m_prompt_effective": 0.05768,
            "completion_tokens_per_call": 50.0,
        },
    )
    est = estimate_episode(synthetic_module, chamber, episodes=1)
    assert est.calibrated_usd is not None
    assert "measured on 9,999 recorded responses" in est.calibration_source
    # the calibrated figure is the effective-rate arithmetic, reproduced
    prompt_tokens = (
        est.member_calls * est.avg_member_prompt_tokens
        + est.negotiator_calls * est.avg_negotiator_prompt_tokens
    )
    completion_tokens = est.member_calls * 45.0 + est.negotiator_calls * 200.0
    expected = prompt_tokens / 1e6 * 0.05768 + completion_tokens / 1e6 * 1.00
    assert est.calibrated_usd == pytest.approx(expected, rel=1e-6)
    assert est.cost_for_gate == est.calibrated_usd


def test_local_replay_is_an_explicit_assertion_not_a_baked_in_discount(
    synthetic_module, chamber, no_network, monkeypatch
):
    """A fresh workload pays full freight by default; a caller claiming replay
    gets the discount it asserted, and the assertion lands in the notes."""
    import src.game.cost as cost

    monkeypatch.setattr(
        cost, "game_empirical_rates",
        lambda *a, **kw: {
            "source": "stub", "n_responses": 1, "prompt_tokens": 1,
            "prefix_cache_hit_share": 0.6,
            "usd_per_m_prompt_effective": 0.05768,
            "completion_tokens_per_call": 50.0,
        },
    )
    fresh = estimate_episode(synthetic_module, chamber, episodes=1)
    replayed = estimate_episode(
        synthetic_module, chamber, episodes=1, local_replay_share=0.8
    )
    assert replayed.calibrated_usd == pytest.approx(fresh.calibrated_usd * 0.2)
    assert any("80% of calls replay" in n for n in replayed.notes)
    assert not any("replay" in n for n in fresh.notes)
    with pytest.raises(ValueError):
        estimate_episode(synthetic_module, chamber, episodes=1, local_replay_share=1.0)


def test_an_unmeasured_provider_says_the_figure_is_not_calibrated(
    synthetic_module, chamber, no_network, monkeypatch
):
    """With nothing recorded to measure, the estimate is list price and says so.

    There is no second calibration basis to fall back on. An estimate that
    quietly substituted one measured on a different workload would be a number
    the reader could not place, so the honest output is the uncalibrated figure
    plus a note saying which direction it is wrong in.
    """
    import src.game.cost as cost

    monkeypatch.setattr(cost, "game_empirical_rates", lambda *a, **kw: None)
    est = estimate_episode(synthetic_module, chamber, episodes=1)
    assert est.calibrated_usd is None
    assert est.calibration_source is None
    assert any("NOT calibrated" in n for n in est.notes)
    assert any("floor" in n for n in est.notes)


def test_the_price_lookups_are_the_only_network_the_estimator_does(
    synthetic_module, chamber, monkeypatch
):
    """The control for the test above: unstubbed, the two documented lookups are
    what reach out, and nothing else joins them."""
    import src.game.cost as cost

    seen = []
    monkeypatch.setattr(cost, "model_prices", lambda name: seen.append("prices") or None)
    monkeypatch.setattr(
        cost, "remaining_balance",
        lambda: seen.append("balance") or type("B", (), {"remaining": None, "live": False})(),
    )
    estimate_episode(synthetic_module, chamber, episodes=1)
    assert sorted(seen) == ["balance", "prices"]
