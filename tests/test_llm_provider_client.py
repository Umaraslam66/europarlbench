"""The client against two providers: cache identity, thinking, and quirks.

The load-bearing test in this file is the cache one. Every response this repo bought
sits on disk under a key that had no provider in it, those responses cost real
money, and `make verify-frozen` plus every replay proof in the repo depend on
them still being found. So: an openrouter lookup must still hit a legacy entry,
and a deepseek-direct lookup of the same prompt must NOT — otherwise a run that
was supposed to measure a second provider would silently replay the first one's
answers and the parity comparison would be meaningless.

No network. Every request is intercepted at the session boundary and answered
from a canned body, and the cache is a tmp directory.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from src.agents.llm import OpenRouterClient
from src.agents.providers import get_provider

MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]


def _body(text="ok", model="deepseek/deepseek-v4-flash-0731", **extra) -> dict:
    body = {
        "id": "x",
        "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }
    body.update(extra)
    return body


class FakeSession:
    """Stands in for `requests.Session`. Records what was sent, replies canned."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent: list[dict] = []
        self.urls: list[str] = []

    def post(self, url, json=None, timeout=None):
        self.sent.append(json)
        self.urls.append(url)
        status, body_text = self.replies.pop(0) if self.replies else (200, "{}")
        return FakeResponse(status, body_text)


class FakeResponse:
    def __init__(self, status_code, text):
        self.status_code = status_code
        self.text = text

    def json(self):
        return json.loads(self.text)  # raises ValueError exactly like requests


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A key and a model for both providers, and a cache nobody else shares."""
    monkeypatch.setattr("src.agents.llm.load_env", lambda: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-stub")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-stub")
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "deepseek/deepseek-v4-flash-0731")
    monkeypatch.delenv("DEEPSEEK_MODEL_NAME", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENROUTER_REASONING", raising=False)
    return tmp_path / "llm"


def client_for(provider, cache_dir, replies=((200, json.dumps(_body())),)):
    c = OpenRouterClient(provider=provider, cache_dir=cache_dir)
    session = FakeSession(replies)
    c._session = lambda: session
    c.last_session = session
    return c


def legacy_key_the_old_way(configured_model: str, messages, params) -> str:
    """The pre-registry hash, recomputed here from first principles.

    Deliberately a second implementation rather than a call into the client: if
    the client's own legacy key ever changes, this must go red. It is the only
    thing standing between a refactor and an orphaned cache full of paid-for
    responses.
    """
    payload = json.dumps(
        {
            "model": configured_model.lstrip("~"),
            "messages": messages,
            "params": {k: params[k] for k in sorted(params)},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def seed_legacy_entry(cache_dir, key: str, body: dict) -> None:
    """Write a response where the pre-registry client would have put it."""
    path = cache_dir / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


# ---------------------------------------------------------------- cache identity


def test_a_legacy_entry_still_replays_for_openrouter(env):
    """(a) The whole reason the legacy read path exists."""
    params = {"temperature": 0.0, "max_tokens": 400, "reasoning": {"enabled": False}}
    key = legacy_key_the_old_way("deepseek/deepseek-v4-flash-0731", MESSAGES, params)
    seed_legacy_entry(env, key, _body("the answer already paid for"))

    c = client_for("openrouter", env, replies=[])  # no reply available: a miss would raise
    out = c.chat(MESSAGES)
    assert out.from_cache is True
    assert out.text == "the answer already paid for"
    assert c.last_session.sent == [], "a cached prompt reached the network"


def test_the_clients_legacy_key_is_the_pre_registry_hash(env):
    """Pinned against an independent re-implementation of the old algorithm."""
    params = {"temperature": 0.0, "max_tokens": 400, "reasoning": {"enabled": False}}
    c = client_for("openrouter", env, replies=[])
    assert c.legacy_cache_key(MESSAGES, params) == legacy_key_the_old_way(
        "deepseek/deepseek-v4-flash-0731", MESSAGES, params
    )


def test_the_same_prompt_on_deepseek_does_not_see_the_legacy_entry(env):
    """(b) Otherwise a parity run would replay the other provider's answers and
    compare a model against itself."""
    params = {"temperature": 0.0, "max_tokens": 400, "reasoning": {"enabled": False}}
    key = legacy_key_the_old_way("deepseek/deepseek-v4-flash-0731", MESSAGES, params)
    seed_legacy_entry(env, key, _body("the answer already paid for"))

    c = client_for("deepseek-direct", env,
                   replies=[(200, json.dumps(_body("a fresh deepseek answer")))])
    out = c.chat(MESSAGES)
    assert out.from_cache is False
    assert out.text == "a fresh deepseek answer"
    assert len(c.last_session.sent) == 1


def test_deepseek_has_no_legacy_key_at_all(env):
    c = client_for("deepseek-direct", env, replies=[])
    assert c.legacy_cache_key(MESSAGES, {"temperature": 0.0}) is None


def test_every_write_goes_to_the_namespaced_key_on_every_provider(env):
    for provider in ("openrouter", "deepseek-direct"):
        c = client_for(provider, env, replies=[(200, json.dumps(_body(provider)))])
        c.chat(MESSAGES)
        written = sorted(p.name for p in (env / provider).rglob("*.json"))
        assert len(written) == 1, f"{provider} wrote {written}"
    # and nothing landed at a legacy path
    assert sorted(p.name for p in env.glob("??/*.json")) == []


def test_two_providers_answering_the_same_prompt_keep_separate_entries(env):
    c1 = client_for("openrouter", env, replies=[(200, json.dumps(_body("from openrouter")))])
    c1.chat(MESSAGES)
    c2 = client_for("deepseek-direct", env, replies=[(200, json.dumps(_body("from deepseek")))])
    c2.chat(MESSAGES)

    assert client_for("openrouter", env, replies=[]).chat(MESSAGES).text == "from openrouter"
    assert client_for("deepseek-direct", env, replies=[]).chat(MESSAGES).text == "from deepseek"


def test_a_namespaced_hit_is_preferred_over_the_legacy_entry(env):
    """A re-run after this change writes namespaced; that copy must win, so the
    fallback can never resurrect an older answer for the same prompt."""
    params = {"temperature": 0.0, "max_tokens": 400, "reasoning": {"enabled": False}}
    seed_legacy_entry(
        env,
        legacy_key_the_old_way("deepseek/deepseek-v4-flash-0731", MESSAGES, params),
        _body("stale"),
    )
    c = client_for("openrouter", env, replies=[])
    c._cache_write(c.cache_key(MESSAGES, params), _body("current"))
    assert c.chat(MESSAGES).text == "current"


def test_cached_only_uses_the_same_two_step_lookup(env):
    params = {"temperature": 0.0, "max_tokens": 400, "reasoning": {"enabled": False}}
    seed_legacy_entry(
        env,
        legacy_key_the_old_way("deepseek/deepseek-v4-flash-0731", MESSAGES, params),
        _body("legacy"),
    )
    assert client_for("openrouter", env, []).cached_only(MESSAGES).text == "legacy"
    assert client_for("deepseek-direct", env, []).cached_only(MESSAGES) is None


# ---------------------------------------------------------------- thinking


def test_deepseek_requests_carry_thinking_disabled(env):
    """The single most expensive silent failure available: thinking is ON by
    default there, which was measured at ~4x cost and 42% parse failures, and it
    makes temperature 0 a no-op because thinking mode ignores temperature."""
    c = client_for("deepseek-direct", env, replies=[(200, json.dumps(_body()))])
    c.chat(MESSAGES)
    sent = c.last_session.sent[0]
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["model"] == "deepseek-v4-flash"
    assert c.last_session.urls[0] == "https://api.deepseek.com/chat/completions"


def test_deepseek_requests_say_thinking_enabled_when_the_run_asks_for_it(env):
    c = OpenRouterClient(provider="deepseek-direct", cache_dir=env, reasoning="on")
    session = FakeSession([(200, json.dumps(_body()))])
    c._session = lambda: session
    c.chat(MESSAGES)
    assert session.sent[0]["thinking"] == {"type": "enabled"}


def test_openrouter_requests_are_byte_for_byte_what_v1_sent(env):
    c = client_for("openrouter", env, replies=[(200, json.dumps(_body()))])
    c.chat(MESSAGES, temperature=0.0, max_tokens=300)
    assert c.last_session.sent[0] == {
        "model": "deepseek/deepseek-v4-flash-0731",
        "messages": MESSAGES,
        "temperature": 0.0,
        "max_tokens": 300,
        "reasoning": {"enabled": False},
    }
    assert c.last_session.urls[0] == "https://openrouter.ai/api/v1/chat/completions"


def test_openrouter_with_thinking_on_sends_no_reasoning_field(env):
    c = OpenRouterClient(provider="openrouter", cache_dir=env, reasoning="on")
    session = FakeSession([(200, json.dumps(_body()))])
    c._session = lambda: session
    c.chat(MESSAGES)
    assert "reasoning" not in session.sent[0]


# ---------------------------------------------------------------- quirks


def test_keepalive_blank_lines_before_the_body_do_not_break_a_reply(env):
    """A queued request is held open by writing blank lines before the JSON.
    Choking on them would turn "waiting its turn" into a failed call."""
    c = client_for("deepseek-direct", env,
                   replies=[(200, "\n\n\n" + json.dumps(_body("survived")))])
    assert c.chat(MESSAGES).text == "survived"


def test_no_capacity_is_a_retry_and_never_reaches_the_answer_parser(env, monkeypatch):
    """DeepSeek's `insufficient_system_resource` is a 200 with no answer in it.
    An OpenAI-shaped client would hand the empty message to the parser and
    record a manufactured ABSTENTION."""
    monkeypatch.setattr("src.agents.llm.time.sleep", lambda *_: None)
    starved = _body("", model="deepseek-v4-flash")
    starved["choices"][0]["finish_reason"] = "insufficient_system_resource"
    c = client_for("deepseek-direct", env, replies=[
        (200, json.dumps(starved)),
        (200, json.dumps(_body("served on the retry", model="deepseek-v4-flash"))),
    ])
    out = c.chat(MESSAGES)
    assert out.text == "served on the retry"
    assert c.usage.resource_retries == 1
    assert len(c.last_session.sent) == 2


def test_the_same_finish_reason_is_not_special_on_openrouter(env):
    """It is a DeepSeek value. Providers own their own quirk lists."""
    c = client_for("openrouter", env, replies=[])
    starved = _body("")
    starved["choices"][0]["finish_reason"] = "insufficient_system_resource"
    assert c.is_resource_retry(starved) is False


def test_both_spellings_of_prefix_cache_tokens_are_read(env):
    c = client_for("deepseek-direct", env, replies=[])
    assert c.cached_prompt_tokens({"prompt_tokens_details": {"cached_tokens": 7}}) == 7
    assert c.cached_prompt_tokens({"prompt_cache_hit_tokens": 9}) == 9
    assert c.cached_prompt_tokens({}) == 0


def test_the_run_records_which_build_served_which_calls(env):
    """A provider whose model id is a rolling alias cannot be pinned any other
    way, so the fingerprint is counted per call."""
    c = client_for("deepseek-direct", env, replies=[
        (200, json.dumps(_body("a", model="deepseek-v4-flash", system_fingerprint="fp_1"))),
    ])
    out = c.chat(MESSAGES)
    assert out.system_fingerprint == "fp_1"
    assert out.provider == "deepseek-direct"
    assert c.usage.served == {"deepseek-direct:deepseek-v4-flash#fp_1": 1}


def test_a_provider_that_reports_no_cost_gets_one_derived_from_its_table(env):
    """DeepSeek returns no `usage.cost`. Kept in its own counter so a reader can
    always tell a measured figure from a derived one."""
    c = client_for("deepseek-direct", env, replies=[(200, json.dumps(_body()))])
    c.chat(MESSAGES)
    # 100 prompt tokens at $0.14/M + 10 completion at $0.28/M
    assert c.usage.reported_cost == 0.0
    assert c.usage.derived_cost == pytest.approx(100 / 1e6 * 0.14 + 10 / 1e6 * 0.28)
    assert "DERIVED" in c.usage_report()


def test_a_missing_key_is_refused_by_name_before_any_request(env, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    c = client_for("deepseek-direct", env, replies=[])
    from src.agents.llm import LLMError

    with pytest.raises(LLMError, match="DEEPSEEK_API_KEY"):
        c.chat(MESSAGES)
    assert c.last_session.sent == []


def test_the_model_name_is_never_hardcoded(env, monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL_NAME", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL_NAME", raising=False)
    from src.agents.llm import LLMError

    with pytest.raises(LLMError, match="DEEPSEEK_MODEL_NAME"):
        OpenRouterClient(provider="deepseek-direct", cache_dir=env)


def test_the_provider_is_recorded_on_the_client_for_run_metadata(env):
    c = client_for("deepseek-direct", env, replies=[])
    assert c.provider.as_dict() == {
        "provider": "deepseek-direct",
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
        "balance_kind": "deepseek_user_balance",
        "supports_snapshot_pinning": False,
    }


def test_no_call_site_can_turn_thinking_back_on_through_extra(env):
    """Thinking is the default at that endpoint and costs about four times as
    much, so an accidental `thinking=` in a call site would be an expensive
    silent override. The directive is merged last."""
    c = client_for("deepseek-direct", env, replies=[(200, json.dumps(_body()))])
    c.chat(MESSAGES, thinking={"type": "enabled"})
    assert c.last_session.sent[0]["thinking"] == {"type": "disabled"}


def test_the_same_is_true_of_the_openrouter_reasoning_field(env):
    c = client_for("openrouter", env, replies=[(200, json.dumps(_body()))])
    c.chat(MESSAGES, reasoning={"enabled": True})
    assert c.last_session.sent[0]["reasoning"] == {"enabled": False}


def test_the_client_takes_its_timeout_from_the_provider(env):
    assert OpenRouterClient(provider="deepseek-direct", cache_dir=env).timeout == 660
    assert OpenRouterClient(provider="openrouter", cache_dir=env).timeout == 180
    assert OpenRouterClient(provider="deepseek-direct", cache_dir=env,
                            timeout=5).timeout == 5


def test_the_default_client_is_still_openrouter(env):
    assert OpenRouterClient(cache_dir=env).provider.name == "openrouter"


def test_llm_provider_in_the_environment_repoints_the_default_client(env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek-direct")
    c = OpenRouterClient(cache_dir=env)
    assert c.provider.name == "deepseek-direct"
    assert c.configured_model == "deepseek-v4-flash"
