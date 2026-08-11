"""Which API a call goes to, and every difference between them, as config.

Both providers this repo can use speak OpenAI-compatible chat completions, so
there is exactly one client (`llm.OpenRouterClient`) and no code fork. What
differs — base URL, which env var holds the key, what the model is called there,
how you turn thinking off, what a balance response looks like, what a token
costs — lives here as data.

    from .providers import get_provider
    p = get_provider()              # LLM_PROVIDER from .env, default "openrouter"
    p = get_provider("deepseek-direct")

Two providers are registered:

* **openrouter** — the default. Everything about it is exactly what was hardcoded
  in `llm.py` before this module existed, moved and not changed. Every committed
  episode, every cached response and every published number came through it.
* **deepseek-direct** — DeepSeek's own API, for spending a grant that only exists
  there. Its facts were read off DeepSeek's live docs on 2026-08-09.

Three things about deepseek-direct are worth reading before using it.

**The model name is a rolling alias.** `deepseek-v4-flash` is the only id the
direct API accepts for that line; the `-0731` build label appears in prose on the
pricing page and is not addressable. So a run through this provider cannot pin a
snapshot, which is a benchmark fact and not a detail: by this project's protocol
it is a NEW MODEL ROW, its identity has to be logged per call
(`system_fingerprint`), and a parity run against the frozen calibration sample is
required before any of its numbers count.

**Thinking is ON by default there, and it is expensive.** Thinking-on was measured
at roughly 4x the cost with 42% parse failures, because a reasoning model bills
its thinking inside the completion budget. DeepSeek's own docs also say thinking
mode ignores `temperature`, so a temperature-0 config means nothing until
thinking is off. This provider therefore sends an explicit `thinking` object on
every single request — disabled when the run's reasoning mode is off, enabled
when it is on — rather than relying on any default at either end.

**JSON mode is not used and must not be.** DeepSeek documents that
`response_format: json_object` "may occasionally return empty content". This
repo parses JSON out of ordinary prose replies and keeps working when a model
wraps its answer in chatter, which is strictly safer. Nothing here sets
`response_format`.

Nothing in this module opens a socket, reads a file or requires a key. It is
tables and small pure functions; importing it is free.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

#: Env var that picks the provider. Absent means `DEFAULT_PROVIDER`.
PROVIDER_ENV = "LLM_PROVIDER"

#: What everything used before this module existed, and what it still is unless
#: something says otherwise. Changing this default would silently repoint every
#: run in the repo, so it is a constant and not a config lookup.
DEFAULT_PROVIDER = "openrouter"


class UnknownProvider(ValueError):
    """A provider name that is not registered."""


class RetiredModel(ValueError):
    """A model name the provider has switched off.

    Raised rather than quietly remapped. A retired alias in a `.env` is somebody
    working from an out-of-date note, and silently substituting whatever the name
    used to point at would run — and bill — an experiment against a model nobody
    asked for, under a name that will end up in a results table.
    """


@dataclass(frozen=True)
class Pricing:
    """What one model costs on one provider, per million tokens, in USD.

    Attributes:
        input_per_m: input tokens the provider had to read fresh — the "cache
            miss" column, and the list price a naive estimate uses.
        output_per_m: completion tokens.
        cached_input_per_m: input tokens served from the provider's own prefix
            cache. On deepseek-v4-flash this is 1/50th of the miss price, which
            is why a cache-first prompt order is worth the trouble. None when the
            provider does not price them separately or we do not know.
        off_peak_input_per_m / off_peak_output_per_m / off_peak_window_utc:
            present and **nullable on purpose**. DeepSeek ran discount windows
            until 2025-09-05 and ended them; OpenRouter never had any. The fields
            stay so that a provider which brings them back has somewhere to put
            them, and so that "we checked, there is none" is expressible as None
            rather than as a missing concept. Nothing builds time-of-day logic
            off them today.
        as_of: the date this row was read off the provider's own pricing page.
            Printed with every estimate. DeepSeek's page carries a notice that a
            significant price rise is planned, so a stale table is a real risk
            and the reader is told how old the numbers are.
        source: where to check it.
    """

    input_per_m: float | None
    output_per_m: float | None
    cached_input_per_m: float | None = None
    off_peak_input_per_m: float | None = None
    off_peak_output_per_m: float | None = None
    off_peak_window_utc: str | None = None
    as_of: str = ""
    source: str = ""

    def as_tuple(self) -> tuple[float, float] | None:
        """`(input, output)` per million, or None when either is unknown.

        This is the shape `model_prices()` has always returned and every
        estimator in the repo consumes. The cache-hit column is deliberately not
        folded in here: the estimator corrects for real cache behaviour by
        reading what the last run of the same shape actually paid
        (`empirical_rates`), which measures the true blend instead of assuming
        one.
        """
        if self.input_per_m is None or self.output_per_m is None:
            return None
        return float(self.input_per_m), float(self.output_per_m)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Provider:
    """One API endpoint and everything that is true of it and not of the other.

    Attributes:
        name: the registry key, and what gets written into run metadata.
        label: how it is printed to a human.
        base_url: default chat-completions root. Overridable per provider by
            `base_url_env`, which is how a proxy or a beta endpoint gets used
            without a code change.
        base_url_env / key_env / model_env: the three env vars this provider
            reads. `key_env` is the one that must never be committed.
        models_path / balance_path: appended to `base_url` for the two
            non-completion endpoints. None means the provider has none.
        balance_kind: which parser reads the balance response —
            `"openrouter_credits"`, `"deepseek_user_balance"`, or `"none"`.
        price_env_in / price_env_out: env vars that force a price, so a price can
            always be pinned without code. They win over the table and over the
            network.
        aliases: foreign model names mapped to this provider's own. This is what
            lets one `.env` drive both providers: the OpenRouter slug for a model
            resolves to DeepSeek's own id for the same model.
        retired: names the provider has switched off, mapped to the sentence
            explaining it. Looked up BEFORE `aliases` and raised, never mapped.
        prices: the published table, by native model name.
        request_timeout: seconds to wait for one chat completion. Per provider
            because the endpoints behave differently while busy: DeepSeek queues
            a request and holds the connection open with blank lines, hanging up
            only after ten minutes, so a client that gave up at three would
            abandon a request the account is already being billed for and then
            send a second one. Under congestion that is paying twice.
        thinking_off_params / thinking_on_params: merged into the request body.
            **These land in the response cache key**, so they are frozen for
            openrouter at exactly the bytes the cache was built on — changing
            them would orphan
            every cached response ever paid for.
        retryable_finish_reasons: non-standard `finish_reason` values that mean
            "the provider could not serve this, ask again" rather than "here is
            your answer". DeepSeek's `insufficient_system_resource` is one; an
            OpenAI-shaped client that did not know it would hand an empty reply
            to the answer parser.
        tolerates_keepalive_blank_lines: the provider holds a queued request open
            by writing blank lines before the JSON body. Documentation for the
            reader; `requests` handles it, and a test pins that it does.
        supports_snapshot_pinning: whether a dated build can be addressed as a
            model id. False means every run through it is against a moving
            target and must say so.
        identity_fields: what the response carries that identifies the served
            build, recorded per call.
        notes: anything an operator has to know, printed by the identity command.
    """

    name: str
    label: str
    base_url: str
    key_env: str
    model_env: str
    base_url_env: str = ""
    models_path: str | None = "/models"
    balance_path: str | None = None
    balance_kind: str = "none"
    price_env_in: str = ""
    price_env_out: str = ""
    aliases: dict[str, str] = field(default_factory=dict)
    retired: dict[str, str] = field(default_factory=dict)
    prices: dict[str, Pricing] = field(default_factory=dict)
    request_timeout: int = 180
    thinking_off_params: dict = field(default_factory=dict)
    thinking_on_params: dict = field(default_factory=dict)
    retryable_finish_reasons: tuple[str, ...] = ()
    tolerates_keepalive_blank_lines: bool = False
    supports_snapshot_pinning: bool = True
    identity_fields: tuple[str, ...] = ("model",)
    notes: tuple[str, ...] = ()

    # -- resolution --------------------------------------------------------

    def resolve_base_url(self) -> str:
        """The chat root to POST to, env override first."""
        override = os.environ.get(self.base_url_env) if self.base_url_env else None
        return (override or self.base_url).rstrip("/")

    def api_key(self) -> str:
        """The key from this provider's own env var. Never a fallback to another's.

        A key that silently fell back to another provider's variable would send
        an OpenRouter key to DeepSeek and get a 401 that reads like a dead
        account. Empty string when unset; the client turns that into a refusal
        before any request is built.
        """
        return os.environ.get(self.key_env) or ""

    def resolve_model(self, name: str | None = None) -> str:
        """The model id **this provider** accepts, from whatever it was called.

        Resolution order: the argument, then this provider's own model env var,
        then the default provider's model env var mapped through `aliases`. That
        last step is what lets one `.env` with a single model line drive both
        providers.

        A leading `~` is an OpenRouter routing prefix and is stripped before the
        alias lookup, so `~deepseek/x` and `deepseek/x` map the same way. The
        prefix is preserved on the OpenRouter side, where it means something.

        Args:
            name: an explicit model name, in any provider's spelling.

        Returns:
            The model id to put in the request body. Unknown names are returned
            unchanged rather than guessed at — a wrong-looking name should fail
            loudly at the API, not be silently rewritten into something that
            costs money.

        Raises:
            RetiredModel: the name is one the provider has switched off. Mapping
                it to whatever it used to point at would bill an experiment
                against a model nobody chose, under a name that would then appear
                in a results table.
        """
        raw = name or os.environ.get(self.model_env) or ""
        if not raw:
            raw = os.environ.get(PROVIDERS[DEFAULT_PROVIDER].model_env) or ""
        raw = raw.strip()
        if not raw:
            return ""
        bare = raw.lstrip("~")
        for candidate in (raw, bare):
            if candidate in self.retired:
                raise RetiredModel(
                    f"{candidate!r} is retired on {self.name}: {self.retired[candidate]}"
                )
        return self.aliases.get(raw) or self.aliases.get(bare) or raw

    def pricing(self, model: str) -> Pricing | None:
        """The published table row for a model, env overrides applied.

        Env wins so a price can always be forced without a code change — which is
        the only way to keep working the day a provider changes its prices and
        the table here has not caught up.
        """
        native = self.resolve_model(model) if model else self.resolve_model()
        row = self.prices.get(native)
        pin = os.environ.get(self.price_env_in) if self.price_env_in else None
        pout = os.environ.get(self.price_env_out) if self.price_env_out else None
        if pin and pout:
            base = row or Pricing(None, None)
            return Pricing(
                input_per_m=float(pin),
                output_per_m=float(pout),
                cached_input_per_m=base.cached_input_per_m,
                off_peak_input_per_m=base.off_peak_input_per_m,
                off_peak_output_per_m=base.off_peak_output_per_m,
                off_peak_window_utc=base.off_peak_window_utc,
                as_of="forced by " + self.price_env_in + " / " + self.price_env_out,
                source="environment",
            )
        return row

    def models_url(self) -> str | None:
        if self.models_path is None:
            return None
        return self.resolve_base_url() + self.models_path

    def balance_url(self) -> str | None:
        if self.balance_path is None:
            return None
        return self.resolve_base_url() + self.balance_path

    def thinking_params(self, reasoning_mode: str) -> dict:
        """What to merge into the request body for thinking on or off.

        Args:
            reasoning_mode: `"on"` or `"off"`, the run's setting.

        Returns:
            A fresh dict, possibly empty. Empty means "send nothing and take the
            provider's default" — which is right for OpenRouter with thinking on,
            because that is precisely what the cached responses were keyed on,
            and wrong for DeepSeek, where the default is thinking
            ON at high effort. DeepSeek therefore has an explicit value for both
            modes.
        """
        source = self.thinking_on_params if reasoning_mode == "on" else self.thinking_off_params
        return {k: dict(v) if isinstance(v, dict) else v for k, v in source.items()}

    def as_dict(self) -> dict:
        """The provider as it gets written into run metadata."""
        return {
            "provider": self.name,
            "base_url": self.resolve_base_url(),
            "key_env": self.key_env,
            "balance_kind": self.balance_kind,
            "supports_snapshot_pinning": self.supports_snapshot_pinning,
        }


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------

#: DeepSeek's published prices, USD per million tokens, read from
#: https://api-docs.deepseek.com/quick_start/pricing/ on 2026-08-09. Off-peak
#: fields are None because DeepSeek ended discount windows on 2025-09-05
#: (https://api-docs.deepseek.com/news/news250821/) — not because nobody looked.
_DEEPSEEK_PRICES_AS_OF = "2026-08-09"
_DEEPSEEK_PRICING_SOURCE = "https://api-docs.deepseek.com/quick_start/pricing/"

PROVIDERS: dict[str, Provider] = {
    "openrouter": Provider(
        name="openrouter",
        label="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        base_url_env="OPENROUTER_BASE_URL",
        key_env="OPENROUTER_API_KEY",
        model_env="OPENROUTER_MODEL_NAME",
        models_path="/models",
        balance_path="/credits",
        balance_kind="openrouter_credits",
        price_env_in="OPENROUTER_PRICE_INPUT_PER_M",
        price_env_out="OPENROUTER_PRICE_OUTPUT_PER_M",
        # No table: OpenRouter publishes live prices per model and this repo has
        # always read them from /models. A frozen table here would go stale silently.
        prices={},
        # Frozen at exactly the bytes the cache was built on. Probed against this endpoint:
        # {"enabled": False} and {"effort": "none"} both drive reasoning_tokens
        # to 0; {"exclude": True} and {"max_tokens": 0} do NOT — they still bill
        # full reasoning and only hide it. These bytes are in the cache key of
        # every response this project has ever paid for.
        thinking_off_params={"reasoning": {"enabled": False}},
        thinking_on_params={},
        supports_snapshot_pinning=True,
        identity_fields=("model",),
        notes=(
            "OpenRouter exposes dated model slugs, so a run through it can name "
            "the build it used.",
        ),
    ),
    "deepseek-direct": Provider(
        name="deepseek-direct",
        label="DeepSeek (direct API)",
        base_url="https://api.deepseek.com",
        base_url_env="DEEPSEEK_BASE_URL",
        key_env="DEEPSEEK_API_KEY",
        model_env="DEEPSEEK_MODEL_NAME",
        models_path="/models",
        balance_path="/user/balance",
        balance_kind="deepseek_user_balance",
        price_env_in="DEEPSEEK_PRICE_INPUT_PER_M",
        price_env_out="DEEPSEEK_PRICE_OUTPUT_PER_M",
        aliases={
            # Every spelling of the V4 Flash line that appears anywhere in this
            # repo or on OpenRouter, mapped to the only id api.deepseek.com
            # accepts. GET /models there returns exactly two ids and no dated
            # ones (https://api-docs.deepseek.com/api/list-models/).
            "deepseek/deepseek-v4-flash-0731": "deepseek-v4-flash",
            "deepseek/deepseek-v4-flash-latest": "deepseek-v4-flash",
            "deepseek/deepseek-v4-flash": "deepseek-v4-flash",
            "deepseek-v4-flash-0731": "deepseek-v4-flash",
            "deepseek-v4-flash-latest": "deepseek-v4-flash",
            "deepseek/deepseek-v4-pro": "deepseek-v4-pro",
            "deepseek-v4-pro-latest": "deepseek-v4-pro",
        },
        retired={
            # Switched off 2026-07-24 15:59 UTC. They used to route to the two
            # thinking modes of the same model. NOT mapped: a run started from a
            # stale .env would otherwise be billed against a model nobody chose,
            # under a name that would then appear in a results table.
            "deepseek-chat": "fully retired on 2026-07-24; it used to select the "
                             "non-thinking mode of deepseek-v4-flash. Set the model "
                             "you actually want.",
            "deepseek-reasoner": "fully retired on 2026-07-24; it used to select the "
                                 "thinking mode of deepseek-v4-flash. Set the model "
                                 "you actually want, and OPENROUTER_REASONING=on if "
                                 "thinking is what you meant.",
        },
        prices={
            "deepseek-v4-flash": Pricing(
                input_per_m=0.14,
                output_per_m=0.28,
                cached_input_per_m=0.0028,
                off_peak_input_per_m=None,
                off_peak_output_per_m=None,
                off_peak_window_utc=None,
                as_of=_DEEPSEEK_PRICES_AS_OF,
                source=_DEEPSEEK_PRICING_SOURCE,
            ),
            "deepseek-v4-pro": Pricing(
                input_per_m=0.435,
                output_per_m=0.87,
                cached_input_per_m=0.003625,
                off_peak_input_per_m=None,
                off_peak_output_per_m=None,
                off_peak_window_utc=None,
                as_of=_DEEPSEEK_PRICES_AS_OF,
                source=_DEEPSEEK_PRICING_SOURCE,
            ),
        },
        # Top-level, and sent on EVERY request in both directions. The default at
        # the far end is thinking ON at high effort, which was measured at ~4x the
        # cost with 42% parse failures, and which makes temperature 0 a no-op
        # because thinking mode ignores temperature.
        thinking_off_params={"thinking": {"type": "disabled"}},
        thinking_on_params={"thinking": {"type": "enabled"}},
        # Ten minutes plus a minute of margin. Their documented behaviour under
        # congestion is to queue the request, hold the connection open with blank
        # lines, and close it only "if the request has not started inference
        # after 10 minutes". Giving up before that abandons a request the account
        # is already being billed for, and the retry pays for it twice.
        request_timeout=660,
        retryable_finish_reasons=("insufficient_system_resource",),
        tolerates_keepalive_blank_lines=True,
        supports_snapshot_pinning=False,
        identity_fields=("model", "system_fingerprint"),
        notes=(
            "deepseek-v4-flash is a ROLLING ALIAS. The -0731 build label is prose "
            "on the pricing page and is not an addressable model id, so a run "
            "here cannot pin a snapshot and must record the served identity per "
            "call instead.",
            "Rate limiting is by concurrency (2500 for v4-flash), not RPM or TPM. "
            "Over the limit is HTTP 429; a queued request is held open with blank "
            "lines, and the server hangs up if inference has not started within "
            "10 minutes.",
            "The free grant is a CURRENCY balance, not a token allowance, and is "
            "spent before any topped-up balance.",
            "JSON mode is documented to occasionally return empty content. This "
            "repo does not use it and must not start.",
        ),
    ),
}


def provider_names() -> list[str]:
    """Every registered provider name, for CLI choices and error messages."""
    return sorted(PROVIDERS)


def configured_provider_name() -> str:
    """The provider name from the environment, or the default.

    Reads `LLM_PROVIDER`. Unknown values raise rather than falling back: a typo
    that silently sent a run to the wrong endpoint would spend the wrong balance.
    """
    name = (os.environ.get(PROVIDER_ENV) or DEFAULT_PROVIDER).strip()
    if name not in PROVIDERS:
        raise UnknownProvider(
            f"{PROVIDER_ENV}={name!r} is not a provider this repo knows. "
            f"Known: {', '.join(provider_names())}."
        )
    return name


def get_provider(name: str | None = None) -> Provider:
    """Look a provider up by name; None means whatever the environment says.

    Args:
        name: a registry key, or None to read `LLM_PROVIDER` (default
            `"openrouter"`).

    Returns:
        The `Provider`.

    Raises:
        UnknownProvider: the name is not registered.

    Cost: a dict lookup and an env read. No network, no money.
    """
    if name is None:
        name = configured_provider_name()
    name = name.strip()
    if name not in PROVIDERS:
        raise UnknownProvider(
            f"unknown provider {name!r}. Known: {', '.join(provider_names())}."
        )
    return PROVIDERS[name]


__all__ = [
    "DEFAULT_PROVIDER",
    "PROVIDERS",
    "PROVIDER_ENV",
    "Pricing",
    "Provider",
    "RetiredModel",
    "UnknownProvider",
    "configured_provider_name",
    "get_provider",
    "provider_names",
]
