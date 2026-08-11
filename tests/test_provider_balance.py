"""Reading an account, and turning it into the number the 70% gate divides.

Two providers keep their balance in different shapes and possibly in different
currencies, and one of them keeps a free grant that is spent before anything
else. The gate is unchanged — it is still 70% of what is left — but "what is
left" now has to be read out of two response shapes and, when it is not in
dollars, converted or refused.

The refusal matters as much as the conversion. A guessed exchange rate in front
of a spend gate is worse than no gate, so a balance in a currency nobody
configured a rate for yields None, and None is reported rather than treated as
"fine".

No network: every response is a canned fixture.
"""

from __future__ import annotations

import json

import pytest

from src.agents import llm
from src.engine import share_of_balance, usd_remaining

#: The provider's own documented response, kept as a file rather than typed out
#: here, so the parser is tested against what the endpoint returns and not
#: against somebody's memory of it. Every amount in it is a string.
DOC_EXAMPLE = json.loads(
    (__import__("pathlib").Path(__file__).parent / "fixtures"
     / "deepseek_user_balance.json").read_text(encoding="utf-8")
)


class FakeGet:
    """Stands in for `requests.get`. One canned reply, and it records the call."""

    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status
        self.urls: list[str] = []
        self.headers: list[dict] = []

    def __call__(self, url, headers=None, timeout=None):
        self.urls.append(url)
        self.headers.append(headers or {})
        return FakeResp(self.payload, self.status)


class FakeResp:
    def __init__(self, payload, status):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    @property
    def status(self):
        return self.status_code

    def json(self):
        return json.loads(json.dumps(self._payload))


@pytest.fixture(autouse=True)
def quiet_env(monkeypatch):
    monkeypatch.setattr(llm, "load_env", lambda: None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("USD_PER_CNY", raising=False)
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "deepseek/deepseek-v4-flash-0731")


# ---------------------------------------------------------------- parsing


def test_the_documented_response_parses_with_its_amounts_as_strings():
    b = llm.parse_deepseek_balance(DOC_EXAMPLE)
    assert b.currency == "CNY"
    assert b.granted == 10.0
    assert b.topped_up == 100.0
    assert b.is_available is True
    assert b.live is True


def test_the_spendable_pool_is_grant_plus_topped_up():
    """Both are real money to this account, and the provider decides which it
    draws down first — grant first, by its own rule. The gate applies to the
    sum, not to either half."""
    assert llm.parse_deepseek_balance(DOC_EXAMPLE).remaining == 110.0


def test_a_grant_only_account_is_read_the_same_way():
    payload = {
        "is_available": True,
        "balance_infos": [{"currency": "USD", "total_balance": "8.40",
                           "granted_balance": "8.40", "topped_up_balance": "0.00"}],
    }
    b = llm.parse_deepseek_balance(payload)
    assert (b.remaining, b.granted, b.topped_up) == (8.40, 8.40, 0.0)
    assert b.remaining_usd == 8.40


def test_a_usd_account_needs_no_conversion():
    payload = {"balance_infos": [{"currency": "USD", "total_balance": "5.00",
                                  "granted_balance": "5.00", "topped_up_balance": "0.00"}]}
    assert llm.parse_deepseek_balance(payload).usd_per_unit == 1.0


def test_a_non_usd_balance_has_no_dollar_figure_until_someone_configures_a_rate():
    """The gate is a division of a dollar cost. An invented rate in front of it
    would be worse than no gate at all."""
    b = llm.parse_deepseek_balance(DOC_EXAMPLE)
    assert b.usd_per_unit is None
    assert b.remaining_usd is None
    assert usd_remaining(b) is None
    assert share_of_balance(1.0, b) is None
    assert "no USD rate configured" in b.render()


def test_a_configured_rate_gives_the_dollar_equivalent(monkeypatch):
    monkeypatch.setenv("USD_PER_CNY", "0.14")
    b = llm.parse_deepseek_balance(DOC_EXAMPLE)
    assert b.remaining_usd == pytest.approx(110.0 * 0.14)
    # the gate divides the GRANT, not the pool: 10 CNY at 0.14 = $1.40
    assert b.gate_amount_usd == pytest.approx(1.40)
    assert share_of_balance(0.70, b) == pytest.approx(0.5)
    rendered = b.render()
    assert "110.00 CNY" in rendered and "~$15.40" in rendered


def test_the_printed_line_always_splits_grant_from_topped_up():
    """Which pool a run is eating is the operator's main question while a grant
    is live."""
    line = llm.parse_deepseek_balance(DOC_EXAMPLE).render()
    assert "grant / topped-up: 10.00 / 100.00 CNY" in line
    assert "spent first" in line


def test_the_gate_arithmetic_works_in_the_grants_own_unit(monkeypatch):
    """Same division either way — but the printed line is in the account's own
    currency and the dollar figure sits beside it, so nobody has to guess which
    number the 70% was taken of."""
    monkeypatch.setenv("USD_PER_CNY", "0.14")
    b = llm.parse_deepseek_balance(DOC_EXAMPLE)
    cost_usd = 1.0
    share_in_usd = cost_usd / b.gate_amount_usd
    share_in_native = (cost_usd / b.usd_per_unit) / b.gate_amount
    assert share_in_usd == pytest.approx(share_in_native)
    assert share_of_balance(cost_usd, b) == pytest.approx(share_in_native)


def test_the_gate_divides_the_grant_alone_and_never_the_top_up(monkeypatch):
    """Owner ruling. The exercise is spending a free grant; a top-up sitting on
    the same account is earmarked for something else, and a gate that
    counted it would let a run eat 70% of a pool it was never given."""
    monkeypatch.setenv("USD_PER_CNY", "1.0")
    b = llm.parse_deepseek_balance(DOC_EXAMPLE)
    assert b.gate_basis == "granted"
    assert b.remaining == 110.0          # what is spendable, and what is printed
    assert b.gate_amount == 10.0         # what the 70% is taken of
    assert usd_remaining(b) == 10.0
    # a run that fits inside the pool but not inside the grant is refused
    from src.engine import check_spend

    assert check_spend(50.0, b).allowed is False
    assert check_spend(5.0, b).allowed is True


def test_the_printed_line_says_which_pool_the_gate_used():
    line = llm.parse_deepseek_balance(DOC_EXAMPLE).render()
    assert "the 70% gate is applied to the free grant: 10.00 CNY alone" in line


# ------------------------------------------- no grant: the real account, today


#: What the account actually returned once the DeepSeek grant failed to
#: materialise and it was topped up directly (2026-08-09). The shape that
#: made the grant-only rule wrong for this case.
TOPPED_UP_NO_GRANT = {
    "is_available": True,
    "balance_infos": [{"currency": "USD", "total_balance": "8.00",
                       "granted_balance": "0.00", "topped_up_balance": "8.00"}],
}


def test_an_account_with_no_grant_is_gated_on_everything_that_is_there():
    """Owner directive, 2026-08-09: the 70% applies to whatever is there.

    The grant-only rule exists to stop a grant exercise quietly eating a top-up
    that was meant for something else. An account with NO grant is an ordinary
    account, and refusing to spend a deliberate top-up was never the intent — the
    old rule would have gated every run against 0.00 and refused all of them.
    """
    b = llm.parse_deepseek_balance(TOPPED_UP_NO_GRANT)
    assert b.granted == 0.0 and b.topped_up == 8.0
    assert b.gate_basis == "total"
    assert b.gate_amount == 8.0
    assert usd_remaining(b) == 8.0
    assert b.is_available is True


def test_the_no_grant_account_gates_normally_at_seventy_percent():
    from src.engine import check_spend

    b = llm.parse_deepseek_balance(TOPPED_UP_NO_GRANT)
    tiny = check_spend(0.000006, b)
    assert tiny.allowed is True
    assert tiny.basis == "the remaining balance"
    assert check_spend(5.0, b).allowed is True      # 63%
    assert check_spend(7.0, b).allowed is False     # 88%


def test_the_no_grant_account_says_which_pool_it_gated_on():
    """The line prints on both bases. A reader who only ever saw it when it said
    "grant" would learn to read its absence as "no gate"."""
    line = llm.parse_deepseek_balance(TOPPED_UP_NO_GRANT).render()
    assert "grant / topped-up: 0.00 / 8.00 USD" in line
    assert "the 70% gate is applied to the remaining balance: 8.00 USD" in line
    assert "no grant on this account, so the gate divides what is there" in line


def test_an_account_with_nothing_on_it_is_still_refused():
    """The change is about which pool, not about spending money that is not
    there."""
    from src.engine import EMPTY_POOL, check_spend

    empty = llm.parse_deepseek_balance({
        "is_available": False,
        "balance_infos": [{"currency": "USD", "total_balance": "0.00",
                           "granted_balance": "0.00", "topped_up_balance": "0.00"}],
    })
    assert empty.gate_basis == "total"
    assert empty.gate_amount == 0.0
    verdict = check_spend(0.000006, empty)
    assert verdict.allowed is False
    assert verdict.kind == EMPTY_POOL


def test_a_live_grant_still_shields_the_top_up_beside_it():
    """The narrower rule is unchanged wherever a grant actually exists."""
    both = llm.parse_deepseek_balance({
        "balance_infos": [{"currency": "USD", "total_balance": "18.00",
                           "granted_balance": "10.00", "topped_up_balance": "8.00"}],
    })
    assert both.gate_basis == "granted"
    assert both.gate_amount == 10.0
    assert both.remaining == 18.0


def test_openrouter_still_gates_on_the_whole_balance(monkeypatch):
    """There is no grant there, and nothing about this ruling changes it."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    fake = FakeGet({"data": {"total_credits": 10.0, "total_usage": 4.0}})
    monkeypatch.setattr(llm.requests, "get", fake)
    b = llm.remaining_balance()
    assert b.gate_basis == "total"
    assert b.gate_amount == 6.0 == b.remaining


def test_a_disagreeing_total_keeps_the_parts_and_says_so():
    payload = {"balance_infos": [{"currency": "USD", "total_balance": "999.00",
                                  "granted_balance": "1.00", "topped_up_balance": "2.00"}]}
    b = llm.parse_deepseek_balance(payload)
    assert b.remaining == 3.0
    assert "differs from granted+topped-up" in b.note


def test_an_empty_balance_response_is_an_error_not_a_zero():
    with pytest.raises(ValueError):
        llm.parse_deepseek_balance({"is_available": False, "balance_infos": []})


# ---------------------------------------------------------------- dispatch


def test_the_deepseek_balance_is_read_from_its_own_endpoint(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
    fake = FakeGet(DOC_EXAMPLE)
    monkeypatch.setattr(llm.requests, "get", fake)
    b = llm.remaining_balance(provider="deepseek-direct")
    assert fake.urls == ["https://api.deepseek.com/user/balance"]
    assert fake.headers[0]["Authorization"] == "Bearer sk-ds"
    assert b.provider == "deepseek-direct"
    assert b.remaining == 110.0


def test_the_openrouter_balance_is_read_exactly_as_before(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    fake = FakeGet({"data": {"total_credits": 10.0, "total_usage": 4.0}})
    monkeypatch.setattr(llm.requests, "get", fake)
    b = llm.remaining_balance()
    assert fake.urls == ["https://openrouter.ai/api/v1/credits"]
    assert (b.remaining, b.total_credits, b.total_usage) == (6.0, 10.0, 4.0)
    assert b.currency == "USD" and b.remaining_usd == 6.0
    assert b.render() == "  remaining balance  : $6.00 (live, from openrouter)"


def test_a_missing_key_names_the_variable_that_is_missing(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    b = llm.remaining_balance(provider="deepseek-direct")
    assert b.remaining is None and b.live is False
    assert "DEEPSEEK_API_KEY" in b.note


def test_an_unreachable_endpoint_is_a_non_live_balance_not_an_exception(monkeypatch):
    """The callers are cost estimators; they must still be able to print."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")

    def boom(*a, **k):
        raise OSError("no route to host")

    monkeypatch.setattr(llm.requests, "get", boom)
    b = llm.remaining_balance(provider="deepseek-direct")
    assert b.remaining is None and b.live is False
    assert "unreachable" in b.note


def test_the_openrouter_tracked_fallback_does_not_leak_to_the_other_provider(monkeypatch):
    """A tracked OpenRouter figure is not a statement about a DeepSeek grant."""
    monkeypatch.setenv("OPENROUTER_TRACKED_BALANCE", "3.48")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")

    def boom(*a, **k):
        raise OSError("down")

    monkeypatch.setattr(llm.requests, "get", boom)
    assert llm.remaining_balance(provider="openrouter").remaining == 3.48
    assert llm.remaining_balance(provider="deepseek-direct").remaining is None


# ---------------------------------------------------------------- prices


def test_deepseek_prices_come_from_the_table_without_touching_the_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a price lookup reached the network")

    monkeypatch.setattr(llm.requests, "get", boom)
    assert llm.model_prices("deepseek-v4-flash", provider="deepseek-direct") == (0.14, 0.28)
    # and the OpenRouter spelling of the same model resolves to the same row
    assert llm.model_prices(
        "deepseek/deepseek-v4-flash-0731", provider="deepseek-direct"
    ) == (0.14, 0.28)


def test_openrouter_prices_still_come_off_its_models_endpoint(monkeypatch):
    monkeypatch.delenv("OPENROUTER_PRICE_INPUT_PER_M", raising=False)
    monkeypatch.delenv("OPENROUTER_PRICE_OUTPUT_PER_M", raising=False)
    fake = FakeGet({"data": [{"id": "x/y", "pricing": {"prompt": "0.00000015",
                                                       "completion": "0.0000006"}}]})
    monkeypatch.setattr(llm.requests, "get", fake)
    got = llm.model_prices("x/y", provider="openrouter")
    assert got[0] == pytest.approx(0.15) and got[1] == pytest.approx(0.60)
    assert fake.urls == ["https://openrouter.ai/api/v1/models"]


def test_the_full_price_row_carries_the_cache_hit_column_and_its_date():
    row = llm.provider_pricing("deepseek-v4-flash", provider="deepseek-direct")
    assert row.cached_input_per_m == 0.0028
    assert row.as_of == "2026-08-09"
    assert row.off_peak_input_per_m is None


# ---------------------------------------------------------------- the seam


def test_a_stub_balance_without_the_new_field_still_works():
    """Half the suite hands the estimator an object with only `remaining`. The
    seam must keep taking those, or every money-guard test would need rewriting
    and would then be guarding something the runner does not use."""

    class Stub:
        remaining = 40.0

    assert usd_remaining(Stub()) == 40.0
    assert share_of_balance(20.0, Stub()) == 0.5
    assert usd_remaining(None) is None
    assert share_of_balance(1.0, None) is None


def test_no_balance_is_never_a_pass():
    class Nothing:
        remaining = None

    assert share_of_balance(1_000_000.0, Nothing()) is None
