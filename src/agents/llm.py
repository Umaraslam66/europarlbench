"""Chat client for any OpenAI-compatible provider: cached, retried, agnostic.

Four things this module guarantees.

**Never a hardcoded model, and never a hardcoded endpoint.** The provider comes
from ``LLM_PROVIDER`` (default ``openrouter``) and the model from that
provider's own model variable in `.env`; both are tables in `providers.py`, not
literals here. Some OpenRouter model slugs are written with a leading ``~`` (a
routing prefix). If the configured name is rejected as unknown, we retry exactly
once with the ``~`` stripped, log which form worked, and use that form for the
rest of the process.

**Re-runs are free.** Every response is cached on disk under data/cache/llm/,
keyed by the full request. A run that dies halfway through resumes without
paying for the calls it already made. Entries are namespaced by (provider,
model) — see `cache_key` for the one compatibility rule that keeps every
response this project has already paid for replayable.

**Reasoning models and plain models both work.** Some models return a
``reasoning`` field next to ``content``. We read ``content`` and ignore the
reasoning; if a model puts everything in ``reasoning`` and leaves ``content``
empty *and stopped of its own accord*, we fall back to the reasoning text
rather than returning nothing.

The exception matters, and it cost us a pilot run. A reasoning model bills its
thinking inside ``completion_tokens``, so a budget that is merely tight
produces **no answer at all** rather than a short one: ``finish_reason:
"length"`` with empty ``content``. Handing the truncated reasoning trace to the
answer parser turns a fixable budget problem into a wall of parse errors. So a
cut-off-before-answering reply is detected (`is_empty_truncation`), never
parsed, and retried once with a much larger budget.

**Thinking is switched off explicitly, per provider.** How you do that differs
by endpoint and one of the two defaults to thinking ON, so the request body is
built from the provider's table rather than from a constant here.

Token usage is accumulated per client instance from the API's own ``usage``
block, so the post-run number is what the provider counted, not our guess. Which
build actually served each call is accumulated too (`Usage.served`), because a
provider whose model id is a rolling alias cannot be pinned any other way.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field

import requests

from ..data.paths import CACHE
from .providers import Provider, get_provider

LLM_CACHE = CACHE / "llm"

#: Kept as module constants because several call sites and one test import them.
#: The authoritative values live in `providers.PROVIDERS["openrouter"]`; these
#: are derived from it so the two can never drift apart.
DEFAULT_BASE_URL = get_provider("openrouter").base_url
CREDITS_URL = DEFAULT_BASE_URL + "/credits"
MODELS_URL = DEFAULT_BASE_URL + "/models"

DEFAULT_TIMEOUT = 180
DEFAULT_MAX_RETRIES = 5

#: Budget for the one retry after a model was cut off before it answered.
TRUNCATION_RETRY_TOKENS = 3000

#: How to ask OpenRouter to turn a hybrid model's thinking off. Probed against
#: this endpoint: ``{"enabled": False}`` and ``{"effort": "none"}`` both drive
#: reasoning_tokens to 0. ``{"exclude": True}`` and ``{"max_tokens": 0}`` do
#: NOT - they still bill full reasoning, they only hide it from the response.
#: Kept for readers; the client reads it from the provider table.
REASONING_OFF = get_provider("openrouter").thinking_off_params["reasoning"]

#: Substrings that mean "this model slug does not exist", as opposed to any
#: other 4xx. Only these trigger the ``~``-stripping retry.
_MODEL_NOT_FOUND_MARKERS = (
    "not a valid model",
    "no endpoints found",
    "model not found",
    "unknown model",
    "no allowed providers",
    "invalid model",
)


def load_env() -> None:
    """Load .env if python-dotenv is installed; otherwise rely on the shell."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is in requirements
        return
    from ..data.paths import ROOT

    load_dotenv(ROOT / ".env")


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    #: OpenRouter sometimes returns its own cost in the usage block. Kept when present.
    reported_cost: float = 0.0
    errors: int = 0
    #: Replies cut off before any answer was written, then retried with more room.
    truncations: int = 0
    #: HTTP 429s absorbed by the backoff. Watched when ramping concurrency.
    rate_limited: int = 0
    #: Prompt tokens the provider served from its own prefix cache (billed cheaper).
    cached_prompt_tokens: int = 0
    #: Replies the provider could not serve and asked us to retry, e.g. DeepSeek's
    #: `insufficient_system_resource`. Never handed to the answer parser.
    resource_retries: int = 0
    #: Cost worked out from the provider's published price table, used only when
    #: the provider reports none of its own. Never mixed with `reported_cost`:
    #: one is measured and one is derived, and a reader must be able to tell.
    derived_cost: float = 0.0
    #: Which build served which calls: `"provider:model#fingerprint" -> count`,
    #: covering every call including cache hits. A histogram rather than a list
    #: of 14,000 rows, but it is per-call attribution: every call is in exactly
    #: one bucket, so a run served by two builds cannot look like one.
    served: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class LLMResponse:
    text: str
    from_cache: bool
    model_used: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: bool = False
    raw: dict = field(default_factory=dict)
    #: Which endpoint served it. Defaulted so that every stub client in the test
    #: suite and every call site that builds one by hand keeps working.
    provider: str = ""
    #: The provider's own build identifier for this reply, when it publishes one.
    #: On an endpoint whose model id is a rolling alias this is the only evidence
    #: of what actually answered.
    system_fingerprint: str = ""


class LLMError(RuntimeError):
    pass


class FatalLLMError(LLMError):
    """An error no retry can fix: no credit, bad key, forbidden.

    These must kill the run. A batch that swallows them writes a
    prediction file full of manufactured ABSTENTIONs that looks complete
    and is not - which is how a depleted account turns into a silently
    corrupt result set.
    """


#: Statuses that end the run immediately instead of being retried.
FATAL_STATUSES = (401, 402, 403)


class OpenRouterClient:
    """A thread-safe OpenAI-compatible chat client with an on-disk cache.

    Named for the provider it was written against and kept that way: it is the
    type every module in this repo already imports, and renaming it would churn
    a dozen call sites and the engine's public surface for no behaviour change.
    It talks to whichever provider `providers.py` hands it.

    Args:
        model: model name in any provider's spelling; mapped to the configured
            provider's own id. None reads the provider's model variable.
        api_key: overrides the provider's key variable. Rarely wanted.
        base_url: overrides the provider's endpoint. Rarely wanted.
        cache_dir: root of the on-disk response cache.
        reasoning: `"on"` or `"off"`. None reads `OPENROUTER_REASONING`, whose
            name is historical and which governs both providers; default off,
            a fixed cost policy of this project.
        max_retries: attempts per model candidate before giving up.
        timeout: per-request seconds. None takes the provider's own figure, which
            is the right answer: one endpoint holds a queued request open with
            blank lines and hangs up only after ten minutes, so a shorter timeout
            abandons a request the account is already being billed for and then
            sends a second one.
        use_cache: False bypasses the response cache. **This is the field that
            turns a $0 replay into a paid run.**
        provider: a name or a `Provider`. None reads `LLM_PROVIDER`.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_dir=None,
        reasoning: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: int | None = None,
        use_cache: bool = True,
        provider: "str | Provider | None" = None,
    ):
        load_env()
        self.provider = provider if isinstance(provider, Provider) else get_provider(provider)
        self.configured_model = self.provider.resolve_model(model)
        if not self.configured_model:
            raise LLMError(
                f"{self.provider.model_env} is not set. Put it in .env; no model "
                "name is hardcoded anywhere in this repo."
            )
        self.api_key = api_key or self.provider.api_key()
        self.base_url = (base_url or self.provider.resolve_base_url()).rstrip("/")
        self.cache_dir = cache_dir or LLM_CACHE

        # Thinking on or off, from config, never from a hardcoded model name.
        # Default off: a fixed cost policy of this project.
        self.reasoning_mode = (
            reasoning or os.environ.get("OPENROUTER_REASONING") or "off"
        ).strip().lower()
        if self.reasoning_mode not in ("on", "off"):
            raise LLMError(
                f"OPENROUTER_REASONING must be 'on' or 'off', got {self.reasoning_mode!r}"
            )
        #: Merged into every request body. Empty means "send nothing and take the
        #: endpoint's own default", which is right for OpenRouter with thinking
        #: on and wrong for DeepSeek, where the default is thinking ON at high
        #: effort — so that provider carries an explicit value for both modes.
        #: These bytes land in the cache key, so a reasoning-on run and a
        #: reasoning-off run can never share a cached answer.
        self.thinking_params = self.provider.thinking_params(self.reasoning_mode)
        self.max_retries = max_retries
        self.timeout = timeout if timeout is not None else self.provider.request_timeout
        self.use_cache = use_cache

        #: The form of the model name that actually works. Resolved on the first
        #: live call and reused for the rest of the process.
        self._effective_model = self.configured_model
        self._model_resolved = False

        self.usage = Usage()
        #: Set once a fatal status is seen; every later call fails without a request.
        self._fatal: str | None = None
        self._lock = threading.Lock()
        self._local = threading.local()

    # -- plumbing ----------------------------------------------------------

    @property
    def effective_model(self) -> str:
        return self._effective_model

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "X-Title": "EuroParlBench",
                }
            )
            self._local.session = s
        return s

    # -- the response cache -------------------------------------------------
    #
    # Two answers to the same prompt from two different endpoints are two
    # different answers, and a cache that could not tell them apart would let a
    # DeepSeek reply be served as an OpenRouter one — which would quietly
    # invalidate a parity run, the one measurement whose whole purpose is to
    # compare them. So entries are namespaced by (provider, model): the pair is
    # in the hash AND in the path, and reading a directory listing tells you
    # which endpoint paid for what.
    #
    # The compatibility rule, and it is not negotiable: responses bought before
    # namespacing sit at an un-namespaced key, and those cost real money and back
    # every published number. So for the openrouter provider ONLY, a lookup that
    # misses the namespaced key falls back to the legacy one. Writes always go to
    # the namespaced key, for every provider. deepseek-direct neither reads nor
    # writes a legacy key, ever — see `legacy_cache_key`.

    def cache_key(self, messages: list[dict], params: dict) -> str:
        """hash(provider + model + the full request). Stable across ~-stripping.

        The key deliberately uses the model name *as written in .env*, not the
        form that ended up working. ``~x/y`` and ``x/y`` are the same model with
        different routing, so they must not produce two cache entries.
        """
        payload = json.dumps(
            {
                "provider": self.provider.name,
                "model": self.configured_model.lstrip("~"),
                "messages": messages,
                "params": {k: params[k] for k in sorted(params)},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def legacy_cache_key(self, messages: list[dict], params: dict) -> str | None:
        """The pre-registry key, for reading only, and only on openrouter.

        Every response this project bought before providers existed is filed
        under a hash that had no provider in it. Those entries are the reason
        `make verify-frozen` and every replay proof cost nothing, so they stay
        readable forever.

        Returns:
            The old hash for the openrouter provider; None for any other, which
            is what makes "deepseek-direct never touches a legacy entry" a
            property of the code rather than a promise.
        """
        if self.provider.name != "openrouter":
            return None
        payload = json.dumps(
            {
                "model": self.configured_model.lstrip("~"),
                "messages": messages,
                "params": {k: params[k] for k in sorted(params)},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str):
        d = self.cache_dir / self.provider.name / key[:2]
        return d / f"{key}.json"

    def _legacy_cache_path(self, key: str):
        d = self.cache_dir / key[:2]
        return d / f"{key}.json"

    @staticmethod
    def _read_json(path) -> dict | None:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _cache_read(self, key: str) -> dict | None:
        return self._read_json(self._cache_path(key))

    def _cache_lookup(self, messages: list[dict], params: dict) -> dict | None:
        """A cached response for this request, namespaced first, then legacy.

        Returns:
            The cached body, or None. The legacy leg is skipped entirely unless
            this client is on openrouter.
        """
        hit = self._cache_read(self.cache_key(messages, params))
        if hit is not None:
            return hit
        old = self.legacy_cache_key(messages, params)
        if old is None:
            return None
        return self._read_json(self._legacy_cache_path(old))

    def _cache_write(self, key: str, body: dict) -> None:
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    # -- response reading --------------------------------------------------

    @staticmethod
    def is_empty_truncation(body: dict) -> bool:
        """True when the model ran out of budget before writing any answer.

        A reasoning model bills its thinking inside ``completion_tokens``. With
        the budget set too low it burns the lot on reasoning, returns
        ``finish_reason: "length"`` and an empty ``content``, and never writes
        the answer at all. That is a truncation, not a bad answer, and it must
        never be handed to the answer parser: the reasoning trace looks like
        text and parses like garbage.
        """
        choices = body.get("choices") or []
        if not choices:
            return False
        choice = choices[0]
        reason = choice.get("finish_reason") or choice.get("native_finish_reason")
        if reason != "length":
            return False
        content = (choice.get("message") or {}).get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return not (isinstance(content, str) and content.strip())

    def is_resource_retry(self, body: dict) -> bool:
        """True when the provider said "I could not serve this", not "here it is".

        DeepSeek returns `finish_reason: "insufficient_system_resource"`, which no
        OpenAI-shaped client knows about. Left unhandled it looks like a normal
        finish with a short or empty message, so the answer parser would be
        handed a stub and record a manufactured ABSTENTION. It is a retry, and
        the list of such values is per provider.
        """
        for choice in body.get("choices") or []:
            reason = choice.get("finish_reason") or choice.get("native_finish_reason")
            if reason in self.provider.retryable_finish_reasons:
                return True
        return False

    @classmethod
    def answer_text(cls, body: dict) -> str:
        """The text to give the parser. Empty for a truncated-before-answering reply."""
        if cls.is_empty_truncation(body):
            return ""
        return cls.extract_text(body)

    @staticmethod
    def extract_text(body: dict) -> str:
        """Final assistant text, whether or not the model emits reasoning.

        Reasoning fields are ignored when there is real content. They are used
        only as a last resort, for models that leave ``content`` empty *and*
        stopped of their own accord — see `is_empty_truncation` for the case
        where an empty content means the budget ran out instead.
        """
        choices = body.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):  # some providers return content parts
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if isinstance(content, str) and content.strip():
            return content
        for alt in ("reasoning", "reasoning_content"):
            value = message.get(alt)
            if isinstance(value, str) and value.strip():
                return value
        return choices[0].get("text") or ""

    @staticmethod
    def cached_prompt_tokens(usage: dict) -> int:
        """Prompt tokens the provider served from its own prefix cache.

        Two spellings, because two providers. OpenRouter reports
        `prompt_tokens_details.cached_tokens`; DeepSeek reports
        `prompt_cache_hit_tokens` alongside `prompt_cache_miss_tokens`. Reading
        only the first would silently report 0% prefix caching on DeepSeek and
        make every estimate there 50x too pessimistic on the input side.
        """
        details = usage.get("prompt_tokens_details") or {}
        for value in (details.get("cached_tokens"), usage.get("prompt_cache_hit_tokens"),
                      usage.get("cached_tokens")):
            if value is not None:
                return int(value)
        return 0

    def _derived_cost(self, prompt_tokens: int, completion_tokens: int, cached: int) -> float:
        """What a call cost according to the provider's published table.

        Used only when the provider reports no cost of its own, which DeepSeek
        does not. Kept in a separate counter from `reported_cost` so a reader can
        always tell a measured figure from a derived one.
        """
        pricing = self.provider.pricing(self.configured_model)
        if pricing is None or pricing.input_per_m is None or pricing.output_per_m is None:
            return 0.0
        hit_rate = pricing.cached_input_per_m
        hit = min(cached, prompt_tokens) if hit_rate is not None else 0
        miss = prompt_tokens - hit
        return (
            miss / 1e6 * pricing.input_per_m
            + hit / 1e6 * (hit_rate or 0.0)
            + completion_tokens / 1e6 * pricing.output_per_m
        )

    def served_identity(self, body: dict) -> str:
        """Which build served a reply, as the key `Usage.served` counts.

        `provider:model#fingerprint`. On an endpoint whose model id is a rolling
        alias this is the only record of what actually answered, and a run whose
        histogram has two entries was served by two builds — which is a fact
        about the measurement, not a detail.
        """
        model = body.get("model") or self.configured_model
        fingerprint = body.get("system_fingerprint") or ""
        return f"{self.provider.name}:{model}#{fingerprint}"

    def _record_usage(self, body: dict, cached: bool) -> tuple[int, int]:
        usage = body.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        cost = float(usage.get("cost") or 0.0)
        cached_pt = self.cached_prompt_tokens(usage)
        identity = self.served_identity(body)
        with self._lock:
            self.usage.calls += 1
            self.usage.served[identity] = self.usage.served.get(identity, 0) + 1
            if cached:
                self.usage.cache_hits += 1
            else:
                self.usage.prompt_tokens += pt
                self.usage.completion_tokens += ct
                self.usage.total_tokens += tt
                self.usage.cached_prompt_tokens += cached_pt
                self.usage.reported_cost += cost
                if not cost:
                    self.usage.derived_cost += self._derived_cost(pt, ct, cached_pt)
        return pt, ct

    # -- the call ----------------------------------------------------------

    def _post(self, model: str, messages: list[dict], params: dict) -> tuple[int, dict | None, str]:
        """One HTTP attempt. Returns (status, json body or None, raw text).

        A queued request on a concurrency-limited endpoint is held open with
        blank lines written *before* the JSON body, so the response text can
        start with any number of newlines. `json.loads` tolerates leading
        whitespace, but the fallback below makes that explicit rather than
        depending on it: a client that choked on a keep-alive would turn "your
        request is waiting its turn" into a failed call.
        """
        payload = {"model": model, "messages": messages, **params}
        resp = self._session().post(
            f"{self.base_url}/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        try:
            body = resp.json()
        except ValueError:
            try:
                body = json.loads((resp.text or "").strip())
            except (ValueError, TypeError):
                body = None
        return resp.status_code, body, resp.text

    @staticmethod
    def _is_model_not_found(status: int, body: dict | None, text: str) -> bool:
        if status not in (400, 404):
            return False
        blob = json.dumps(body) if body else text
        blob = (blob or "").lower()
        return any(m in blob for m in _MODEL_NOT_FOUND_MARKERS)

    def _resolve_and_call(self, messages: list[dict], params: dict) -> dict:
        """Live call with backoff, plus the one-shot ``~``-stripping fallback."""
        if not self.api_key:
            raise LLMError(
                f"{self.provider.key_env} is not set; refusing to make a call."
            )
        if self._fatal:
            raise FatalLLMError(self._fatal)

        candidates = [self._effective_model]
        if not self._model_resolved and self._effective_model.startswith("~"):
            candidates.append(self._effective_model.lstrip("~"))

        last_detail = ""
        for index, model in enumerate(candidates):
            for attempt in range(self.max_retries):
                try:
                    status, body, text = self._post(model, messages, params)
                except requests.RequestException as exc:
                    last_detail = f"transport error: {exc}"
                    time.sleep(min(60, 2**attempt) + random.random())
                    continue

                if status == 200 and body and body.get("choices"):
                    if self.is_resource_retry(body):
                        # The provider answered 200 with "I had no capacity". It
                        # is not content and must never reach the parser.
                        with self._lock:
                            self.usage.resource_retries += 1
                        last_detail = "provider returned finish_reason "
                        last_detail += ", ".join(
                            str((c.get("finish_reason") or c.get("native_finish_reason")))
                            for c in body["choices"]
                        )
                        time.sleep(min(60, 2**attempt) + random.random())
                        continue
                    if not self._model_resolved:
                        self._model_resolved = True
                        self._effective_model = model
                        note = "as configured" if index == 0 else "with the leading '~' stripped"
                        print(
                            f"[llm] model name accepted {note}: configured "
                            f"{self.configured_model!r} -> using {model!r}"
                        )
                    return body

                if status in (408, 429) or status >= 500:
                    if status == 429:
                        with self._lock:
                            self.usage.rate_limited += 1
                    last_detail = f"HTTP {status}: {(text or '')[:200]}"
                    time.sleep(min(60, 2**attempt) + random.random())
                    continue

                if status in FATAL_STATUSES:
                    detail = (
                        f"{self.provider.label} returned HTTP {status}: "
                        f"{(text or '')[:300]}"
                    )
                    with self._lock:
                        self._fatal = detail
                    raise FatalLLMError(detail)

                if self._is_model_not_found(status, body, text):
                    last_detail = f"model {model!r} rejected: HTTP {status}: {(text or '')[:200]}"
                    if index + 1 < len(candidates):
                        print(
                            f"[llm] model {model!r} was rejected as unknown; "
                            f"retrying once as {candidates[index + 1]!r}"
                        )
                    break  # move to the next candidate name

                raise LLMError(
                    f"{self.provider.label} returned HTTP {status}: {(text or '')[:500]}"
                )

            else:
                last_detail = last_detail or f"gave up after {self.max_retries} attempts"

        with self._lock:
            self.usage.errors += 1
        raise LLMError(f"{self.provider.label} call failed. Last detail: {last_detail}")

    def _chat_once(self, messages: list[dict], params: dict) -> tuple[dict, bool]:
        """One request at a fixed budget. Returns (body, came_from_cache)."""
        if self.use_cache:
            cached = self._cache_lookup(messages, params)
            if cached is not None:
                return cached, True
        body = self._resolve_and_call(messages, params)
        if self.use_cache:
            # Always to the namespaced key, on every provider. A legacy entry is
            # something we read, never something we make another of.
            self._cache_write(self.cache_key(messages, params), body)
        return body, False

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 400,
        truncation_retry_tokens: int = TRUNCATION_RETRY_TOKENS,
        **extra,
    ) -> LLMResponse:
        """Ask once; if the model was cut off before it answered, ask again with room.

        Reasoning models bill their thinking inside the completion budget, so a
        budget that is merely tight produces no answer at all rather than a
        short one. One retry at a larger budget, then we take what we get.
        """
        # The thinking directive is merged LAST, so no caller can turn thinking
        # back on through **extra. On one provider thinking is the default and
        # costs about four times as much, so an accidental `reasoning=` or
        # `thinking=` in a call site would be an expensive silent override.
        params = {"temperature": temperature, "max_tokens": max_tokens,
                  **extra, **self.thinking_params}
        body, from_cache = self._chat_once(messages, params)
        truncated = self.is_empty_truncation(body)

        if truncated and truncation_retry_tokens > max_tokens:
            with self._lock:
                self.usage.truncations += 1
            bigger = {**params, "max_tokens": truncation_retry_tokens}
            body, from_cache = self._chat_once(messages, bigger)
            truncated = self.is_empty_truncation(body)

        pt, ct = self._record_usage(body, cached=from_cache)
        return LLMResponse(
            text=self.answer_text(body),
            from_cache=from_cache,
            model_used=body.get("model") or self._effective_model,
            prompt_tokens=pt,
            completion_tokens=ct,
            truncated=truncated,
            raw=body,
            provider=self.provider.name,
            system_fingerprint=body.get("system_fingerprint") or "",
        )

    def cached_only(self, messages: list[dict], temperature: float = 0.0,
                    max_tokens: int = 400, **extra) -> LLMResponse | None:
        """Return a cached response if there is one; never calls the network."""
        # The thinking directive is merged LAST, so no caller can turn thinking
        # back on through **extra. On one provider thinking is the default and
        # costs about four times as much, so an accidental `reasoning=` or
        # `thinking=` in a call site would be an expensive silent override.
        params = {"temperature": temperature, "max_tokens": max_tokens,
                  **extra, **self.thinking_params}
        cached = self._cache_lookup(messages, params)
        if cached is None:
            return None
        return LLMResponse(
            text=self.answer_text(cached),
            from_cache=True,
            model_used=cached.get("model") or self.configured_model,
            truncated=self.is_empty_truncation(cached),
            raw=cached,
            provider=self.provider.name,
            system_fingerprint=cached.get("system_fingerprint") or "",
        )

    def usage_report(self) -> str:
        u = self.usage
        lines = [
            "Token usage this run (from the API's own usage block)",
            f"  provider             : {self.provider.name} ({self.base_url})",
            f"  model requested      : {self.configured_model}",
            f"  thinking             : {self.reasoning_mode}",
            f"  calls                : {u.calls:,} ({u.cache_hits:,} served from cache)",
            f"  prompt tokens        : {u.prompt_tokens:,}",
            f"  ...served from cache : {u.cached_prompt_tokens:,}"
            + (f" ({u.cached_prompt_tokens / u.prompt_tokens:.1%})" if u.prompt_tokens else ""),
            f"  completion tokens    : {u.completion_tokens:,}",
            f"  total tokens         : {u.total_tokens:,}",
        ]
        if u.truncations:
            lines.append(
                f"  truncated, retried   : {u.truncations:,} (model hit the budget "
                "before writing an answer)"
            )
        if u.reported_cost:
            lines.append(f"  cost reported by API : ${u.reported_cost:,.4f}")
        elif u.derived_cost:
            lines.append(
                f"  cost DERIVED         : ${u.derived_cost:,.4f} (this provider "
                "reports none; worked out from its published price table)"
            )
        if u.rate_limited:
            lines.append(f"  429s absorbed         : {u.rate_limited:,}")
        if u.resource_retries:
            lines.append(f"  no-capacity retries  : {u.resource_retries:,}")
        if u.errors:
            lines.append(f"  failed calls         : {u.errors:,}")
        if u.served:
            lines.append("  served by:")
            for identity, n in sorted(u.served.items(), key=lambda kv: -kv[1]):
                lines.append(f"    {n:>7,}  {identity}")
        return "\n".join(lines)


def chat_or_error(
    client,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 400,
    error_chars: int = 200,
    **extra,
) -> tuple[LLMResponse | None, str | None]:
    """One chat call under this project's single error contract.

    Every call site in `src/agents/` used to carry its own copy of the same
    three lines — try, re-raise `FatalLLMError`, absorb `LLMError` — and a copy
    that drifted would either swallow a dead account or kill a run over one bad
    reply. There is one copy now, and it is this.

    The retry *ladder* lives inside `OpenRouterClient.chat`: HTTP backoff on
    408/429/5xx, the one-shot ``~``-stripping model fallback, and the one
    larger-budget retry after a reply that was cut off before it answered. This
    wrapper adds only the decision about what a caller sees.

    A module-level function rather than a client method on purpose: it works with
    anything that has a `chat()`, including the prompt golden's stub client and
    whatever v2 hands in.

    Args:
        client: anything with an `OpenRouterClient`-shaped `chat()`.
        messages: the message list to send.
        temperature: sampling temperature.
        max_tokens: completion budget for this call.
        error_chars: how much of a failure message to keep. 200 is what every
            call site records, and it is what lands in the details CSV.
        **extra: passed straight through to `chat()`.

    Returns:
        `(response, None)` on success, `(None, message)` when the call failed in
        a way a caller is expected to absorb — recording an ABSTENTION with the
        message attached, or falling back to a default group line.

    Raises:
        FatalLLMError: no credit, bad key, forbidden (HTTP 401/402/403). These
            must kill the run: a batch that swallowed them would write a
            prediction file full of manufactured ABSTENTIONs that looks complete
            and is not. Never absorbed here, at any call site.

    Cost: one API call, free if the prompt is already in the response cache.
    """
    try:
        response = client.chat(
            messages, temperature=temperature, max_tokens=max_tokens, **extra
        )
    except FatalLLMError:
        raise
    except LLMError as exc:
        return None, str(exc)[:error_chars]
    return response, None


# --------------------------------------------------------------------------
# Account balance and live prices
#
# The 70%-of-balance gate (fixed project policy) needs two numbers that
# are not ours to invent: what the account has left, and what the model costs
# today. Both come from the provider. When the account endpoint cannot be
# reached we fall back to a tracked figure and label it as such, because a
# balance we merely believe is not a balance we measured.
#
# The gate arithmetic is a division, so it does not care what unit the balance
# is in — but a human reading the line does, and so does anyone comparing a
# projected dollar cost against a grant. A `Balance` therefore carries its own
# currency and, separately, what that currency is worth in dollars, so the share
# is computed honestly and the printout says which pool it came out of.
# --------------------------------------------------------------------------

#: Env var holding what one unit of a non-USD balance currency is worth in USD.
#: There is no default and none is invented: a made-up exchange rate in front of
#: a spend gate is worse than no gate at all. Without it, a non-USD balance
#: yields `remaining_usd is None` and the caller is told the gate could not be
#: applied.
FX_ENV_TEMPLATE = "USD_PER_{currency}"


@dataclass
class Balance:
    """What is left, in whatever unit the provider keeps it.

    Attributes:
        remaining: spendable amount in `currency`. For a provider that splits a
            grant from a top-up this is the sum of both, because both are
            spendable and the provider decides which it draws down first.
        total_credits / total_usage: OpenRouter's two figures, when available.
        live: read from the account just now, as opposed to a tracked fallback.
        note: why it is not live, or anything else the reader must know.
        provider: which account this is.
        currency: ISO code. USD unless a provider says otherwise.
        granted: the free-grant portion, when the provider reports one.
        topped_up: the paid portion, when the provider reports one.
        usd_per_unit: what one unit of `currency` is worth in USD; 1.0 for USD,
            None when the currency is not USD and no rate is configured.
        is_available: the provider's own verdict on whether the account can make
            calls at all, when it publishes one.
        gate_basis: which pool the **spend gate** divides into — `"total"` (the
            whole spendable balance) or `"granted"` (the free grant alone).

            Two project policys, and the second narrows the first. While a free
            grant is live the gate divides the grant alone: the point of that
            exercise is to spend the grant, and a paid top-up on the same account
            is earmarked for something else. **With no grant on the
            account, the gate divides everything there** (fixed policy,
            2026-08-09, after the DeepSeek grant failed to materialise and the
            account was topped up directly): an account with no grant is an
            ordinary account, and refusing to spend a deliberate top-up was never
            what the grant rule was for.

            Both figures are printed either way, and every line that prints a
            share names the pool it is a share of.
    """

    remaining: float | None
    total_credits: float | None = None
    total_usage: float | None = None
    live: bool = True
    note: str = ""
    provider: str = "openrouter"
    currency: str = "USD"
    granted: float | None = None
    topped_up: float | None = None
    usd_per_unit: float | None = 1.0
    is_available: bool | None = None
    gate_basis: str = "total"

    @property
    def remaining_usd(self) -> float | None:
        """The whole spendable balance in dollars.

        None when the currency is not USD and no conversion rate is configured.
        A caller that gets None must say the gate could not be applied rather
        than guess — see `FX_ENV_TEMPLATE`.
        """
        if self.remaining is None or self.usd_per_unit is None:
            return None
        return self.remaining * self.usd_per_unit

    @property
    def gate_amount(self) -> float | None:
        """The pool the spend gate divides into, in `currency`.

        Usually the whole balance. On an account being run down against a free
        grant it is the grant alone, so that a top-up on the same account is not
        quietly counted as money this exercise may spend.
        """
        if self.gate_basis == "granted":
            return self.granted
        return self.remaining

    @property
    def gate_amount_usd(self) -> float | None:
        """`gate_amount` in dollars, or None when it cannot be expressed as one."""
        amount = self.gate_amount
        if amount is None or self.usd_per_unit is None:
            return None
        return amount * self.usd_per_unit

    @property
    def gate_basis_label(self) -> str:
        return "the free grant" if self.gate_basis == "granted" else "the remaining balance"

    def render(self) -> str:
        if self.remaining is None:
            return f"  remaining balance  : unavailable ({self.note})"
        if self.currency == "USD":
            amount = f"${self.remaining:,.2f}"
        else:
            amount = f"{self.remaining:,.2f} {self.currency}"
            usd = self.remaining_usd
            amount += f" (~${usd:,.2f})" if usd is not None else " (no USD rate configured)"
        tag = (
            f"live, from {self.provider}" if self.live
            else f"tracked, not live ({self.note})"
        )
        line = f"  remaining balance  : {amount} ({tag})"
        if self.granted is not None or self.topped_up is not None:
            line += (
                f"\n  ...grant / topped-up: {self.granted or 0.0:,.2f} / "
                f"{self.topped_up or 0.0:,.2f} {self.currency} "
                "(the grant is spent first, by the provider's own rule)"
            )
        if self.granted is not None or self.topped_up is not None:
            # Printed on both bases, not just the narrow one. A reader who only
            # ever sees the line when it says "grant" learns to read its absence
            # as "no gate", which is the opposite of what absence means here.
            line += (
                f"\n  ...the 70% gate is applied to {self.gate_basis_label}: "
                f"{self.gate_amount or 0.0:,.2f} {self.currency}"
                + (" (no grant on this account, so the gate divides what is there)"
                   if self.gate_basis == "total" else " alone")
            )
        return line


def _usd_per_unit(currency: str) -> float | None:
    """What one unit of `currency` is worth in USD, or None if nobody said."""
    if currency.upper() == "USD":
        return 1.0
    raw = os.environ.get(FX_ENV_TEMPLATE.format(currency=currency.upper()))
    try:
        return float(raw) if raw else None
    except ValueError:
        return None


def parse_deepseek_balance(payload: dict, provider_name: str = "deepseek-direct") -> Balance:
    """DeepSeek's `/user/balance` response as a `Balance`.

    The documented shape is one entry per currency, with every amount as a
    **string**, and three figures per entry: `total_balance`, `granted_balance`
    ("the total not expired granted balance") and `topped_up_balance`.

    The spendable pool is granted + topped-up, and that is what `remaining`
    reports. `total_balance` is documented as that same sum and is used only as a
    cross-check: when the two disagree we keep the sum of the parts, because the
    parts are what the printout breaks out.

    **Which pool the spend gate divides depends on whether a grant is live.**
    While `granted_balance` is above zero it divides the grant alone: that
    exercise is about spending a grant, and a top-up on the same account is the
    earmarked for something else. With no grant on the account it divides
    everything there (owner directive, 2026-08-09, after the DeepSeek grant never
    materialised and the account was topped up directly) — an account with no
    grant is an ordinary account, and refusing to spend a deliberate top-up was
    never what the grant rule was for. Both figures are printed either way.

    Args:
        payload: the parsed JSON body.
        provider_name: recorded on the `Balance`.

    Returns:
        A `Balance`. USD entries are preferred when the account reports more than
        one currency, because the rest of this repo prices in dollars.

    Raises:
        ValueError: the payload has no usable balance entry.
    """
    infos = payload.get("balance_infos") or []
    if not infos:
        raise ValueError("balance response carried no balance_infos")
    chosen = next(
        (i for i in infos if str(i.get("currency", "")).upper() == "USD"), infos[0]
    )

    def number(key: str) -> float | None:
        value = chosen.get(key)
        if value is None:
            return None
        return float(str(value))

    currency = str(chosen.get("currency") or "USD").upper()
    granted = number("granted_balance")
    topped = number("topped_up_balance")
    spendable = (granted or 0.0) + (topped or 0.0)
    if granted is None and topped is None:
        spendable = number("total_balance") or 0.0
    note = ""
    total = number("total_balance")
    if total is not None and abs(total - spendable) > 0.005:
        note = (
            f"provider's total_balance {total:,.2f} differs from granted+topped-up "
            f"{spendable:,.2f}; using the parts"
        )
    return Balance(
        remaining=spendable,
        live=True,
        note=note,
        provider=provider_name,
        currency=currency,
        granted=granted,
        topped_up=topped,
        usd_per_unit=_usd_per_unit(currency),
        is_available=payload.get("is_available"),
        # Above zero, not merely present: a reported grant of 0.00 is an
        # account with no grant, and gating on it would refuse every run.
        gate_basis="granted" if (granted or 0.0) > 0 else "total",
    )


def remaining_balance(
    api_key: str | None = None, timeout: int = 30, provider: "str | Provider | None" = None
) -> Balance:
    """What is left on the configured provider's account, live if reachable.

    Args:
        api_key: overrides the provider's key variable.
        timeout: seconds.
        provider: name or `Provider`; None reads `LLM_PROVIDER`.

    Returns:
        A `Balance`, always. Every failure — no key, no network, bad shape —
        comes back as a non-live `Balance` with the reason attached rather than
        as an exception, because the callers are cost estimators that must still
        print something.

    Cost: one free GET. No model call.
    """
    load_env()
    prov = provider if isinstance(provider, Provider) else get_provider(provider)
    key = api_key or prov.api_key()
    if not key:
        return Balance(None, live=False, provider=prov.name,
                       note=f"{prov.key_env} is not set")
    url = prov.balance_url()
    if url is None:
        return Balance(None, live=False, provider=prov.name,
                       note=f"{prov.label} publishes no balance endpoint")
    try:
        resp = requests.get(
            url, headers={"Authorization": f"Bearer {key}"}, timeout=timeout
        )
        resp.raise_for_status()
        payload = resp.json()
        if prov.balance_kind == "deepseek_user_balance":
            return parse_deepseek_balance(payload, prov.name)
        d = payload["data"]
        total, used = float(d["total_credits"]), float(d["total_usage"])
        return Balance(total - used, total, used, live=True, provider=prov.name)
    except Exception as exc:  # network, auth, shape - all mean "not live"
        tracked = os.environ.get("OPENROUTER_TRACKED_BALANCE")
        if tracked and prov.name == "openrouter":
            return Balance(
                float(tracked), live=False, provider=prov.name,
                note=f"credits endpoint unreachable ({type(exc).__name__}); "
                     "OPENROUTER_TRACKED_BALANCE from .env",
            )
        return Balance(None, live=False, provider=prov.name,
                       note=f"balance endpoint unreachable: {exc}")


def model_prices(
    model: str, timeout: int = 30, provider: "str | Provider | None" = None
) -> tuple[float, float] | None:
    """(input, output) USD per million tokens for `model` on this provider.

    Three sources, in order: the provider's env override pair, its published
    price table, then its live models endpoint. OpenRouter keeps no table here
    because it publishes prices per model and a frozen copy would go stale in
    silence; DeepSeek keeps one because its models endpoint returns ids only.

    The signature stays `(model, ...)` positionally because every caller in the
    repo passes exactly one argument and several tests stub it as `lambda name:`.
    The provider is resolved from the environment inside, not threaded through.

    Returns:
        The pair, or None when no price could be established at all — which
        callers turn into "no dollar figure is possible", never into zero.
    """
    load_env()
    prov = provider if isinstance(provider, Provider) else get_provider(provider)
    row = prov.pricing(model)
    if row is not None:
        pair = row.as_tuple()
        if pair is not None:
            return pair
    url = prov.models_url()
    if url is None:
        return None
    native = prov.resolve_model(model) if model else prov.resolve_model()
    try:
        data = requests.get(url, timeout=timeout).json()["data"]
        for entry in data:
            if entry.get("id") in (model, native):
                pr = entry["pricing"]
                return float(pr["prompt"]) * 1e6, float(pr["completion"]) * 1e6
    except Exception:
        return None
    return None


def provider_pricing(model: str = "", provider: "str | Provider | None" = None):
    """The full price row — list, cache-hit and output — not just the pair.

    `model_prices` returns the two numbers every existing estimator consumes.
    This returns the whole `Pricing`, including the cache-hit column, the
    (currently null everywhere) off-peak fields, and the date the table was read.

    Returns:
        A `providers.Pricing`, or None when the provider publishes no table. A
        None here is not "free" and not "unknown output price"; it means look at
        `model_prices`, which can still reach a live endpoint.

    Cost: table lookup and env reads. No network, no money.
    """
    prov = provider if isinstance(provider, Provider) else get_provider(provider)
    return prov.pricing(model)
