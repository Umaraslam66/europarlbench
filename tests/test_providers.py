"""The provider registry: two OpenAI-compatible endpoints, told apart by config.

Nothing here opens a socket. The registry is tables and pure functions, and that
is itself one of the things being pinned — a provider table that needed a key or
a network to be read would make every estimate and every dry run conditional on
an account.

The openrouter row is not new code: it is what was hardcoded in `llm.py` before
the registry existed. Several tests below pin its values byte for byte, because
two of them (the thinking-off body and the model spelling) are inputs to the
response cache key of every call this project has ever paid for.
"""

from __future__ import annotations

import pytest

from src.agents.providers import (
    DEFAULT_PROVIDER, PROVIDERS, Pricing, RetiredModel, UnknownProvider,
    configured_provider_name, get_provider, provider_names,
)


def test_the_default_provider_is_the_one_every_recorded_run_used(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert DEFAULT_PROVIDER == "openrouter"
    assert configured_provider_name() == "openrouter"
    assert provider_names() == ["deepseek-direct", "openrouter"]


def test_the_provider_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek-direct")
    assert configured_provider_name() == "deepseek-direct"
    assert get_provider().name == "deepseek-direct"


def test_a_typo_in_the_provider_name_is_refused_rather_than_defaulted(monkeypatch):
    """Falling back would spend the wrong account's balance."""
    monkeypatch.setenv("LLM_PROVIDER", "deepsek-direct")
    with pytest.raises(UnknownProvider):
        configured_provider_name()
    with pytest.raises(UnknownProvider):
        get_provider("nope")


def test_each_provider_reads_its_own_key_variable_and_never_the_others(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-stub")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert get_provider("openrouter").api_key() == "sk-or-stub"
    assert get_provider("deepseek-direct").api_key() == ""


def test_the_openrouter_row_is_exactly_what_v1_hardcoded():
    p = get_provider("openrouter")
    assert p.resolve_base_url() == "https://openrouter.ai/api/v1"
    assert p.models_url() == "https://openrouter.ai/api/v1/models"
    assert p.balance_url() == "https://openrouter.ai/api/v1/credits"
    assert p.key_env == "OPENROUTER_API_KEY"
    assert p.model_env == "OPENROUTER_MODEL_NAME"


def test_the_openrouter_thinking_off_body_is_frozen():
    """These bytes are in the cache key of every response ever paid for.

    `{"enabled": False}` was chosen by probing: it and `{"effort": "none"}` drive
    reasoning_tokens to 0, while `{"exclude": True}` and `{"max_tokens": 0}` bill
    full reasoning and only hide it. Changing this dict would orphan the cache.
    """
    p = get_provider("openrouter")
    assert p.thinking_params("off") == {"reasoning": {"enabled": False}}
    # thinking ON sends nothing, which is what the cache was keyed on: the model's own default.
    assert p.thinking_params("on") == {}


def test_deepseek_sends_an_explicit_thinking_object_in_both_directions():
    """Its default is thinking ON at high effort — 4x cost, 42% parse failures
    when it was measured — and thinking mode ignores temperature, so a
    temperature-0 config means nothing until it is off."""
    p = get_provider("deepseek-direct")
    assert p.thinking_params("off") == {"thinking": {"type": "disabled"}}
    assert p.thinking_params("on") == {"thinking": {"type": "enabled"}}


def test_thinking_params_hands_back_a_copy_nobody_can_mutate_into_the_registry():
    p = get_provider("deepseek-direct")
    first = p.thinking_params("off")
    first["thinking"]["type"] = "enabled"
    assert p.thinking_params("off") == {"thinking": {"type": "disabled"}}


def test_the_deepseek_endpoints_are_the_documented_ones():
    p = get_provider("deepseek-direct")
    assert p.resolve_base_url() == "https://api.deepseek.com"
    assert p.models_url() == "https://api.deepseek.com/models"
    assert p.balance_url() == "https://api.deepseek.com/user/balance"
    assert p.key_env == "DEEPSEEK_API_KEY"


def test_a_base_url_can_be_repointed_without_a_code_change(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://127.0.0.1:9/beta/")
    assert get_provider("deepseek-direct").resolve_base_url() == "http://127.0.0.1:9/beta"


# ------------------------------------------------------------- model names


def test_one_env_line_drives_both_providers(monkeypatch):
    """The OpenRouter slug for the model resolves to DeepSeek's own id for it."""
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "deepseek/deepseek-v4-flash-0731")
    monkeypatch.delenv("DEEPSEEK_MODEL_NAME", raising=False)
    assert get_provider("openrouter").resolve_model() == "deepseek/deepseek-v4-flash-0731"
    assert get_provider("deepseek-direct").resolve_model() == "deepseek-v4-flash"


def test_the_routing_tilde_does_not_defeat_the_mapping(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "~deepseek/deepseek-v4-flash-latest")
    monkeypatch.delenv("DEEPSEEK_MODEL_NAME", raising=False)
    assert get_provider("deepseek-direct").resolve_model() == "deepseek-v4-flash"
    # and the prefix survives on the side where it means something
    assert get_provider("openrouter").resolve_model() == "~deepseek/deepseek-v4-flash-latest"


def test_a_providers_own_model_variable_wins(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "deepseek/deepseek-v4-flash-0731")
    monkeypatch.setenv("DEEPSEEK_MODEL_NAME", "deepseek-v4-pro")
    assert get_provider("deepseek-direct").resolve_model() == "deepseek-v4-pro"


def test_an_unknown_model_name_is_passed_through_and_not_guessed_at():
    """A wrong-looking name must fail at the API, not be rewritten into
    something that costs money."""
    assert get_provider("deepseek-direct").resolve_model("some/other-model") == "some/other-model"


def test_a_retired_model_name_fails_loudly_instead_of_being_remapped():
    """They used to select the two thinking modes of the model they retired
    into. Substituting that silently would bill an experiment against a model
    nobody chose, under a name that would then appear in a results table."""
    p = get_provider("deepseek-direct")
    for dead in ("deepseek-chat", "deepseek-reasoner"):
        with pytest.raises(RetiredModel, match="retired"):
            p.resolve_model(dead)
    with pytest.raises(RetiredModel):
        p.resolve_model("~deepseek-chat")


def test_a_retired_name_on_the_other_provider_is_not_this_providers_business():
    """Retirement is a fact about one endpoint. OpenRouter can still route it."""
    assert get_provider("openrouter").resolve_model("deepseek-chat") == "deepseek-chat"


def test_each_provider_carries_a_timeout_that_fits_how_it_behaves_when_busy():
    """DeepSeek queues a request and holds the connection open with blank lines,
    hanging up only after ten minutes. Giving up first abandons a request the
    account is already being billed for, and the retry pays for it twice."""
    assert get_provider("deepseek-direct").request_timeout == 660
    assert get_provider("openrouter").request_timeout == 180


def test_deepseek_cannot_pin_a_snapshot_and_says_so():
    """`-0731` is a version label in prose. GET /models returns two ids and no
    dated one, so every run through this provider is against a moving target."""
    assert get_provider("deepseek-direct").supports_snapshot_pinning is False
    assert get_provider("openrouter").supports_snapshot_pinning is True
    assert "system_fingerprint" in get_provider("deepseek-direct").identity_fields


# ------------------------------------------------------------- pricing


def test_the_deepseek_table_is_the_published_one():
    p = get_provider("deepseek-direct")
    flash = p.pricing("deepseek-v4-flash")
    assert (flash.input_per_m, flash.output_per_m) == (0.14, 0.28)
    assert flash.cached_input_per_m == 0.0028
    # the 50x hit/miss ratio is the whole reason prompt order matters here
    assert flash.input_per_m / flash.cached_input_per_m == pytest.approx(50.0)
    assert flash.as_tuple() == (0.14, 0.28)
    assert flash.as_of == "2026-08-09"


def test_off_peak_fields_exist_and_are_null_because_the_discounts_ended():
    """Present-and-None, not missing: "we checked, there is none" has to be
    expressible. DeepSeek ended off-peak windows on 2025-09-05."""
    flash = get_provider("deepseek-direct").pricing("deepseek-v4-flash")
    assert flash.off_peak_input_per_m is None
    assert flash.off_peak_output_per_m is None
    assert flash.off_peak_window_utc is None


def test_an_env_price_overrides_the_table(monkeypatch):
    """The only way to keep working the day a provider changes its prices."""
    monkeypatch.setenv("DEEPSEEK_PRICE_INPUT_PER_M", "0.20")
    monkeypatch.setenv("DEEPSEEK_PRICE_OUTPUT_PER_M", "0.40")
    row = get_provider("deepseek-direct").pricing("deepseek-v4-flash")
    assert row.as_tuple() == (0.20, 0.40)
    assert "DEEPSEEK_PRICE_INPUT_PER_M" in row.as_of
    # the cache-hit column is not something the two override vars can express,
    # so it is kept rather than dropped
    assert row.cached_input_per_m == 0.0028


def test_openrouter_carries_no_frozen_price_table():
    """It publishes live prices per model and this repo has always read them from
    /models; a table here would go stale in silence."""
    assert PROVIDERS["openrouter"].prices == {}
    assert get_provider("openrouter").pricing("anything") is None


def test_a_pricing_row_with_a_hole_in_it_has_no_tuple():
    assert Pricing(None, 0.28).as_tuple() is None
    assert Pricing(0.14, None).as_tuple() is None


def test_the_registry_is_free_to_import_and_read(monkeypatch):
    """No key, no network, no file. An estimate must be runnable on a machine
    with no account at all."""
    from src.evals import offline

    offline.block_network()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    before = len(offline.attempts())
    for name in provider_names():
        p = get_provider(name)
        p.resolve_base_url(), p.resolve_model("x"), p.pricing("x"), p.as_dict()
    assert offline.attempts()[before:] == []
