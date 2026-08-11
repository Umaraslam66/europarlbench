"""The estimator must not redo per-file work, or re-ask the network, per seat.

A full baseline table is 12 files x 3 seats = 36 estimate blocks. The three seats
of one file differ ONLY in how many negotiator calls they make: the roster, the
group profiles, the bill text and the prompts they would build are identical. And
the model's prices and the account balance are account-wide facts that do not
vary by file or by seat at all.

Before this, every block rebuilt the per-file work and made two network requests
of its own — 72 requests over a full table for two numbers. These tests pin the
reuse. `tests/test_game_cost.py` continues to pin the arithmetic; nothing here
asserts a cost figure, because the point is that the figures did not change.

Stubs only. No network, no cost.
"""

from __future__ import annotations

import pytest

from src.game import cost as cost_module


class _Balance:
    def __init__(self, remaining=10.0):
        self.remaining = remaining
        self.live = True
        self.note = ""


def test_estimate_makes_no_network_call_when_prices_and_balance_are_supplied(
    monkeypatch, chamber_or_skip, first_file
):
    """The whole point of the two parameters."""
    def explode(*a, **k):  # pragma: no cover - only runs on regression
        raise AssertionError("estimate_episode reached the network")

    monkeypatch.setattr(cost_module, "model_prices", explode)
    monkeypatch.setattr(cost_module, "remaining_balance", explode)

    est = cost_module.estimate_episode(
        first_file, chamber_or_skip, episodes=1,
        prices=(0.09, 0.18), balance=_Balance(),
    )
    assert est.list_price_usd > 0
    assert est.balance_remaining == 10.0


def test_estimate_still_looks_them_up_when_they_are_not_supplied(
    monkeypatch, chamber_or_skip, first_file
):
    """Omitting them must keep the standalone behaviour, not silently zero out."""
    calls = {"prices": 0, "balance": 0}

    def prices(*a, **k):
        calls["prices"] += 1
        return (0.09, 0.18)

    def balance(*a, **k):
        calls["balance"] += 1
        return _Balance(7.0)

    monkeypatch.setattr(cost_module, "model_prices", prices)
    monkeypatch.setattr(cost_module, "remaining_balance", balance)

    est = cost_module.estimate_episode(first_file, chamber_or_skip, episodes=1)
    assert calls == {"prices": 1, "balance": 1}
    assert est.balance_remaining == 7.0


def test_prompt_sampling_is_measured_once_per_file_not_once_per_seat(
    monkeypatch, chamber_or_skip, first_file
):
    # The chamber fixture is module-scoped, so an earlier test may have warmed
    # the memo. Start cold, or this asserts nothing.
    chamber_or_skip._prompt_chars_memo = {}

    measured = []
    real = cost_module._measure_prompt_chars

    def counting(definition, chamber, n_members):
        measured.append(definition.id)
        return real(definition, chamber, n_members)

    monkeypatch.setattr(cost_module, "_measure_prompt_chars", counting)

    seats = (0.0, 0.0, 4.0)          # the three scripted seats' negotiator counts
    results = [
        cost_module.estimate_episode(
            first_file, chamber_or_skip, episodes=1,
            negotiator_calls_per_episode=n,
            prices=(0.09, 0.18), balance=_Balance(),
        )
        for n in seats
    ]
    assert measured == [first_file.id], "measured once per file, not once per seat"
    # and the seats still differ where they should: only the negotiator half.
    assert results[0].member_calls == results[2].member_calls
    assert results[0].negotiator_calls == 0
    assert results[2].negotiator_calls == 4


def test_the_memo_lives_on_the_chamber_and_dies_with_it(chamber_or_skip, first_file):
    cost_module._sample_prompt_chars(first_file, chamber_or_skip)
    assert getattr(chamber_or_skip, "_prompt_chars_memo", None)
    other = type(chamber_or_skip)(
        store=chamber_or_skip.store, conn=chamber_or_skip.conn,
        config=chamber_or_skip.config,
    )
    assert not getattr(other, "_prompt_chars_memo", None), (
        "a fresh chamber must not inherit another chamber's measurements"
    )


def test_sampling_still_works_on_a_chamber_that_refuses_attributes(first_file):
    """A slotted or frozen chamber is not memoized, and must not raise."""
    class Slotted:
        __slots__ = ()

        def bill(self, *a, **k):
            raise AssertionError("not reached in this test")

    with pytest.raises(AssertionError, match="not reached"):
        cost_module._sample_prompt_chars(first_file, Slotted())


def test_group_profiles_are_built_once_per_file(chamber_or_skip, first_file):
    first = chamber_or_skip.group_profiles(first_file)
    again = chamber_or_skip.group_profiles(first_file)
    assert first is again, "the second call rebuilt the profiles"


def test_brief_text_is_built_once_per_file(chamber_or_skip, first_file):
    assert (
        chamber_or_skip.brief_text(first_file)
        is chamber_or_skip.brief_text(first_file)
    ), "the second call rebuilt the bill context"


# ------------------------------------------------------------------ fixtures


@pytest.fixture(scope="module")
def first_file():
    from src.game.files import load_slate

    return load_slate()[0]


@pytest.fixture(scope="module")
def chamber_or_skip():
    """A real `EpisodeChamber`, or skip: these are about database-backed reuse.

    The guard comes first because `ProfileStore` connects read-write: on a clean
    clone, letting it try leaves a 0-byte `data/europarl.db` behind that the
    next run would mistake for a built database.
    """
    from tests.conftest import skip_without_db

    skip_without_db()
    from src.engine import EngineConfig, ProfileStore
    from src.game.chamber import EpisodeChamber

    try:
        store = ProfileStore()
    except Exception as exc:  # pragma: no cover - environment without the db
        pytest.skip(f"no profile store available: {exc}")
    chamber = EpisodeChamber(
        store=store, conn=store.conn,
        config=EngineConfig(set="pilot", deliberate=True, concurrency=1),
    )
    yield chamber
    store.close()
