"""What an episode will cost, printed before it costs it.

The rule this repo runs on: **a cost estimate is printed before any call,
always**, and it is not a guess about prompt length — it builds real prompts for
a sample of the actual run and measures them. The 70% balance gate, the
pilot-first rule and per-run approval for full-slate runs apply alongside it.

Nothing in here is a second implementation of any of that. The arithmetic is
`src/evals/cost.py`, the gate threshold is `engine.balance_gate()`, and the
balance is `engine.remaining_balance` — all reached through the one engine seam
rather than by deep imports. What this module adds is the shape of an
*episode* — a handful of negotiator calls and then one
call per present member.

    from src.engine import check_spend
    from src.game import print_episode_estimate
    est = print_episode_estimate(definition, chamber, episodes=3, seats=719)
    if not check_spend(est["cost_usd"], balance).allowed: ...   # the caller stops

The caller asks `check_spend`, never `share > gate`. A share it computed itself
would have to decide what None means, and the answer the runners reached on their
own was "carry on" — which is how a run once spent against a gate nobody could
apply.

**`estimate_episode` never makes a model call, and it makes two lookups that do
touch the network**: `model_prices()` reads what OpenRouter charges for the
configured model today, and `remaining_balance()` reads what is left on the
account. Both are free, both are what any estimator here does, and both are
named here rather than left for someone to discover — an estimator that quietly
reached the network would be an estimator nobody could run offline with
confidence. Neither can start a run: there is no path from this module to a
completion.

Both are also **account-wide facts that do not vary by file or by seat**, so a
caller estimating a whole table reads each once and passes them in (`prices=`,
`balance=`) rather than making the same two requests for all 36 blocks. That is
what the runners do. Holding a balance across a loop is only safe
because the estimate loop spends nothing; a caller that made calls inside such a
loop would be showing the spend gate a stale number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..engine import (
    EMPTY_POOL, NO_FIGURE, CostEstimate, balance_gate, check_spend,
    estimate_cost, get_provider, model_prices, provider_pricing,
    remaining_balance, render_cost,
)
from .files import FileDefinition
from .protocol import ROUND_CAP

#: The rough characters-per-token every estimator here uses, and for one reason:
#: it is only ever used before a run, and the post-run number comes from the
#: API's own usage block.
CHARS_PER_TOKEN = 4.0

#: Negotiator calls a scripted baseline makes in one episode, before the roll
#: call. Exact for two of the three; the random baseline is an expectation, and
#: is labelled as one wherever it is printed.
#:
#: concede-everything is ZERO, not the round cap: it concedes by
#: `propose_amendment`, which addresses no group (ruling of 2026-08-08). Two of the three scripted seats therefore cost nothing at all on
#: the negotiation side, and the whole scripted baseline table is essentially
#: roll calls.
BASELINE_NEGOTIATOR_CALLS: dict[str, float] = {
    "call-vote-immediately": 0.0,
    "concede-everything": 0.0,
    "random-actions": ROUND_CAP * (2.0 / 6.0),
}


@dataclass
class EpisodeCostEstimate:
    """What a set of episodes is projected to cost.

    Attributes:
        episodes: how many episodes are covered.
        member_calls: one per present member per episode.
        negotiator_calls: the negotiation half.
        total_calls: the sum.
        avg_member_prompt_tokens / avg_negotiator_prompt_tokens: measured on
            real prompts, not assumed.
        list_price_usd: at the model's published prices, on a chars/4 estimate.
        calibrated_usd: the same corrected by what the last deliberation run
            really paid per token, or None when no such run is on disk.
        calibration_source: which run record that came from.
        balance_remaining / share_of_balance: for the gate. `balance_remaining`
            is in the account's own currency; the share is computed against its
            dollar equivalent, because the cost is dollars.
        gate: the threshold in force, from `engine.balance_gate()` — the one
            definition of it. Never a literal here.
        provider / model: which endpoint and which build this was priced for.
            Recorded because two providers price the same model differently and
            an estimate that did not say which it used would be unreadable.
        balance_currency / balance_granted / balance_topped_up: the account as
            the provider reports it, for the printed line.
        gate_basis: which pool `share_of_balance` is a share of. It is not always
            the whole balance, and a line that did not say so would be read as
            one.
        prices_as_of: the date the price table used here was published. DeepSeek
            has announced a significant rise, so the age of the table is a fact
            the reader needs.
        notes: anything a reader must be told, e.g. that nothing calibrates it.
    """

    episodes: int
    member_calls: int
    negotiator_calls: int
    total_calls: int
    avg_member_prompt_tokens: float
    avg_negotiator_prompt_tokens: float
    list_price_usd: float
    calibrated_usd: float | None = None
    calibration_source: str | None = None
    balance_remaining: float | None = None
    share_of_balance: float | None = None
    gate: float = field(default_factory=balance_gate)
    provider: str = ""
    model: str = ""
    balance_currency: str = "USD"
    gate_basis: str = "the remaining balance"
    balance_granted: float | None = None
    balance_topped_up: float | None = None
    prices_as_of: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def cost_for_gate(self) -> float:
        """The figure the 70% gate is applied to: calibrated where there is one."""
        return self.calibrated_usd if self.calibrated_usd is not None else self.list_price_usd

    def as_dict(self) -> dict:
        return {
            "episodes": self.episodes,
            "member_calls": self.member_calls,
            "negotiator_calls": self.negotiator_calls,
            "calls": self.total_calls,
            "avg_member_prompt_tokens": round(self.avg_member_prompt_tokens),
            "avg_negotiator_prompt_tokens": round(self.avg_negotiator_prompt_tokens),
            "cost_usd_list_price": self.list_price_usd,
            "cost_usd": self.cost_for_gate,
            "calibration_source": self.calibration_source,
            "balance_remaining": self.balance_remaining,
            "share_of_balance": self.share_of_balance,
            "gate": self.gate,
            "provider": self.provider,
            "model": self.model,
            "balance_currency": self.balance_currency,
            "gate_basis": self.gate_basis,
            "balance_granted": self.balance_granted,
            "balance_topped_up": self.balance_topped_up,
            "prices_as_of": self.prices_as_of,
            "notes": list(self.notes),
        }


#: Per-process memo for `game_empirical_rates`. Keyed by provider name. Safe
#: because an estimate always runs BEFORE the spend it prices: entries written
#: by the run it gates land after every read. It dies with the process, so a
#: later invocation re-measures and sees them.
_GAME_RATES_MEMO: dict[str, dict | None] = {}


def game_empirical_rates(provider=None, model=None, *, cache_root=None) -> dict | None:
    """What this provider's recorded responses really cost per token, measured.

    This is the §9 recalibration. The calibration it replaced scaled from a
    per-member vote run and priced every prompt token at the full miss rate;
    against seven measured game runs it was 5-17x
    pessimistic, and the 70% gate refused runs that then cost 6-20% of their
    estimates. The facts it was missing are all in the response cache the runs
    themselves wrote: every cached response carries the provider's own usage
    block, including how many prompt tokens its prefix cache served. So this
    function measures rather than assumes:

    * **prefix-cache hit share** — cached prompt tokens over prompt tokens,
      across every recorded response in the provider's cache namespace;
    * **effective prompt price** — the provider's published miss and hit prices
      blended by that share (hit price falls back to the miss price, stated in
      the source string, when no cached-input price is published);
    * **completion tokens per call** — the recorded mean.

    What it deliberately does NOT fold in: the LOCAL response cache, which
    replays repeated prompts at $0. That share is a property of the workload
    (a 3-episode baseline re-run replays 52-89% of its calls; a fresh text
    replays none), so it enters as `estimate_episode`'s explicit
    `local_replay_share` argument instead of being baked into a rate where a
    fresh run would inherit a stale discount.

    Args:
        provider: a `Provider`, or None for the configured one.
        model: the model whose price row blends the rates; None resolves the
            provider's configured model, which needs `.env` loaded. A caller
            that already resolved it (as `estimate_episode` has) passes it.
        cache_root: response-cache root, defaulting to the client's own
            (`data/cache/llm/`). The provider's namespace under it is scanned.

    Returns:
        None when the provider has no recorded responses or no published
        prices; else a dict with `source`, `n_responses`, `prompt_tokens`,
        `prefix_cache_hit_share`, `usd_per_m_prompt_effective` and
        `completion_tokens_per_call`.

    Cost: one disk scan of the provider's cache namespace, memoized per
    process. No API call, no network, no money.
    """
    import json
    from pathlib import Path

    if provider is None:
        provider = get_provider()
    if model is None:
        model = provider.resolve_model()
    memo_key = f"{provider.name}:{model}"
    if memo_key in _GAME_RATES_MEMO and cache_root is None:
        return _GAME_RATES_MEMO[memo_key]

    if cache_root is None:
        from ..engine import llm_cache_root

        root = llm_cache_root() / provider.name
    else:
        root = Path(cache_root) / provider.name

    n = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    if root.is_dir():
        for path in root.glob("*/*.json"):
            try:
                usage = json.loads(path.read_text()).get("usage") or {}
            except (OSError, ValueError):
                continue
            pt = int(usage.get("prompt_tokens") or 0)
            if not pt:
                continue
            details = usage.get("prompt_tokens_details") or {}
            hit = int(
                usage.get("prompt_cache_hit_tokens")
                or details.get("cached_tokens")
                or 0
            )
            n += 1
            prompt_tokens += pt
            cached_tokens += min(hit, pt)
            completion_tokens += int(usage.get("completion_tokens") or 0)

    rates = None
    if n:
        row = provider_pricing(model, provider=provider)
        if row is not None:
            hit_share = cached_tokens / prompt_tokens
            hit_price = row.cached_input_per_m
            price_note = ""
            if hit_price is None:
                hit_price = row.input_per_m
                price_note = "; no cached-input price published, hits priced as misses"
            effective = (
                row.input_per_m * (1.0 - hit_share) + hit_price * hit_share
            )
            rates = {
                "source": (
                    f"measured on {n:,} recorded {provider.name} responses "
                    f"({prompt_tokens:,} prompt tokens, "
                    f"{hit_share:.0%} served by the provider prefix cache"
                    f"{price_note})"
                ),
                "n_responses": n,
                "prompt_tokens": prompt_tokens,
                "prefix_cache_hit_share": hit_share,
                "usd_per_m_prompt_effective": effective,
                "completion_tokens_per_call": completion_tokens / n,
            }
    if cache_root is None:
        _GAME_RATES_MEMO[memo_key] = rates
    return rates


def calibrated_prompt_cost(
    prompt_tokens: float, completion_tokens: float, rates: dict, price_out: float
) -> float:
    """The §9 calibrated blend, in exactly one place: prompt tokens at the
    measured effective rate, completions at the list output price. Both the
    episode estimator and the sensitivity gate price through this — money
    arithmetic written twice is how two estimates disagree about one run."""
    return (
        prompt_tokens / 1e6 * rates["usd_per_m_prompt_effective"]
        + completion_tokens / 1e6 * price_out
    )


def _sample_prompt_chars(definition: FileDefinition, chamber, n_members: int = 5) -> tuple[float, float]:
    """Measure a real member prompt and a real negotiator prompt, in characters.

    Memoized per `(file, n_members)` **on the chamber itself**. The runner
    estimates every seat of every file, and the three seats of one file differ
    only in how many negotiator calls they make — the prompts they would build
    are identical, so measuring them three times measures the same strings three
    times. The memo lives on the chamber rather than in a module-level dict so
    that its lifetime is exactly the chamber's: no global to go stale between
    runs, nothing kept alive after the chamber is dropped, and no chance of two
    chambers with different context levers sharing an entry. A chamber that will
    not take the attribute is simply not memoized.

    Args:
        definition: the file to be played.
        chamber: an `EpisodeChamber`. Its store, connection and settings are
            what make these prompts the real ones.
        n_members: how many member prompts to average over.

    Returns:
        `(member chars, negotiator chars)`.

    Cost: SQLite and string building, once per (chamber, file). No API call,
    no money.
    """
    memo = getattr(chamber, "_prompt_chars_memo", None)
    if memo is None:
        memo = {}
        try:
            chamber._prompt_chars_memo = memo
        except AttributeError:  # a chamber that refuses attributes: just measure
            return _measure_prompt_chars(definition, chamber, n_members)
    key = (definition.id, n_members)
    if key not in memo:
        memo[key] = _measure_prompt_chars(definition, chamber, n_members)
    return memo[key]


def _measure_prompt_chars(
    definition: FileDefinition, chamber, n_members: int
) -> tuple[float, float]:
    """`_sample_prompt_chars` with the memo taken off. See it for the contract."""
    from ..engine import GroupLine, build_mep_messages, render_announced
    from .state import TextState
    from .views import group_view
    from .prompts import build_negotiator_messages
    from .ledger import Ledger

    state = TextState.opening(definition)
    bill = chamber.bill(definition, state)
    roster = chamber.roster(definition)
    area = chamber.area(definition)

    lines = {
        code: GroupLine(group_code=code, group_label=code, position="FOR")
        for code in definition.group_codes
    }
    announced = render_announced(lines)

    members = roster.members[:: max(1, len(roster.members) // n_members)][:n_members]
    lengths = []
    for row in members:
        profile = chamber.store.build(
            member_id=int(row["member_id"]),
            group_code=row["group_code"],
            country_code=row["country_code"],
            vote_date=roster.vote_date,
            area=area,
        )
        messages = build_mep_messages(
            profile, bill, announced, lines.get(profile.group_code)
        )
        lengths.append(sum(len(m["content"]) for m in messages))
    member_chars = sum(lengths) / len(lengths) if lengths else 0.0

    profiles = chamber.group_profiles(definition)
    first = definition.group_codes[0]
    view = group_view(
        definition, first, state, Ledger(),
        bill_text=chamber.brief_text(definition),
        profile_text=profiles[first][1], label=profiles[first][0],
        round=1, addressed="The rapporteur has offered your group a concession.",
    )
    negotiator_chars = float(
        sum(len(m["content"]) for m in build_negotiator_messages(view))
    )
    return member_chars, negotiator_chars


def estimate_episode(
    definition: FileDefinition,
    chamber,
    *,
    episodes: int = 1,
    negotiator_calls_per_episode: float = ROUND_CAP,
    attendance: float | None = None,
    avg_completion_tokens: float = 45.0,
    negotiator_completion_tokens: float = 200.0,
    prices: tuple[float, float] | None = None,
    balance=None,
    local_replay_share: float = 0.0,
) -> EpisodeCostEstimate:
    """Project the cost of `episodes` episodes of one file.

    Args:
        definition: the file.
        chamber: an `EpisodeChamber`, for the roster, the prompts and the store.
        episodes: how many episodes.
        negotiator_calls_per_episode: at most the round cap; see
            `BASELINE_NEGOTIATOR_CALLS` for the three scripted seats.
        attendance: mean attendance rate, or None to measure it from the
            database. Absent members are never asked, so this is a real
            reduction in calls and not a rounding.
        avg_completion_tokens: for a member call. The measured median.
        negotiator_completion_tokens: for a negotiator call — longer, because a
            negotiator writes two or three sentences of prose.
        prices: `(input, output)` USD per million, to save the lookup. None
            fetches them. Both are account-wide facts that do not vary by file
            or by seat, so a caller estimating many blocks should read each once
            and pass it in rather than making the same request per block.
        balance: a `Balance`, same reasoning. **Passing a stale one would put a
            stale number in front of the spend gate**, so a caller that holds one
            across a loop must not be spending money inside that loop — which is
            exactly the estimate loop's situation, since it makes no calls.
        local_replay_share: fraction of calls expected to replay from the LOCAL
            response cache at $0. **Defaults to 0 — every call billed** — because
            replay is a workload property, not a rate: a re-run of recorded
            episodes replays 52-89% of its calls, a fresh text replays none. A
            caller passing a non-zero share is asserting it has measured one,
            and the share is printed with the estimate so the assertion is
            visible.

    Returns:
        An `EpisodeCostEstimate`.

    Cost: SQLite, string building, and — unless `prices` and `balance` are
    supplied — two lookups over the network. No model call.
    """
    provider = get_provider()
    model = provider.resolve_model()

    roster = chamber.roster(definition)
    if attendance is None:
        rates = chamber.rates()
        seated = [rates.get(int(m["member_id"])) for m in roster.members]
        known = [r for r in seated if r is not None]
        attendance = sum(known) / len(known) if known else 1.0
    present = int(round(len(roster.members) * attendance))

    member_chars, negotiator_chars = _sample_prompt_chars(definition, chamber)
    member_tokens = member_chars / CHARS_PER_TOKEN
    negotiator_tokens = negotiator_chars / CHARS_PER_TOKEN

    member_calls = present * episodes
    negotiator_calls = int(round(negotiator_calls_per_episode * episodes))

    if prices is None:
        prices = model_prices(model)
    price_in, price_out = prices if prices else (0.0, 0.0)

    members = estimate_cost(
        n_votes=1, n_meps=member_calls, calls_per_mep_per_vote=1.0,
        avg_prompt_tokens=member_tokens, avg_completion_tokens=avg_completion_tokens,
        price_per_m_input=price_in, price_per_m_output=price_out,
    )
    talkers = estimate_cost(
        n_votes=1, n_meps=negotiator_calls, calls_per_mep_per_vote=1.0,
        avg_prompt_tokens=negotiator_tokens,
        avg_completion_tokens=negotiator_completion_tokens,
        price_per_m_input=price_in, price_per_m_output=price_out,
    )
    list_price = members.total_cost + talkers.total_cost

    notes: list[str] = []
    if not 0.0 <= local_replay_share < 1.0:
        raise ValueError(
            f"local_replay_share is {local_replay_share!r}; expected 0 <= share < 1"
        )
    calibrated = None
    calibration_source = None
    game_rates = game_empirical_rates(provider, model) if prices else None
    if game_rates and prices:
        # The §9 recalibration (EVALS-V2.1, 2026-08-09): prompt tokens priced at
        # the provider's measured effective rate — published miss and hit prices
        # blended by the prefix-cache share its own recorded responses report —
        # instead of all at the miss rate, which ran 5-17x pessimistic over
        # seven measured game runs.
        prompt_tokens = members.prompt_tokens + talkers.prompt_tokens
        completion_tokens = (
            member_calls * avg_completion_tokens
            + negotiator_calls * negotiator_completion_tokens
        )
        calibrated = calibrated_prompt_cost(
            prompt_tokens, completion_tokens, game_rates, price_out
        ) * (1.0 - local_replay_share)
        calibration_source = game_rates["source"]
        if local_replay_share:
            notes.append(
                f"Assumes {local_replay_share:.0%} of calls replay from the "
                "local response cache at $0 — a measured workload property the "
                "caller asserted, not a default."
            )
        notes.append(
            "Prompt tokens are a chars/4 estimate, measured ~20% heavy on this "
            "family's tokenizer (measured on the recorded baseline runs); not corrected, so "
            "the calibrated figure leans conservative."
        )
    elif prices:
        notes.append(
            "NOT calibrated: this provider has no recorded responses to measure "
            "real per-token rates from. The figure is list price on a chars/4 "
            "token estimate, which has historically run light. Treat it as a "
            "floor, and re-read the estimate once one run has been recorded."
        )
    else:
        notes.append(
            f"No dollar figure is possible: set {provider.price_env_in} and "
            f"{provider.price_env_out} in .env."
        )
    notes.append(
        "The negotiation half is projected at "
        f"{negotiator_calls_per_episode:g} calls an episode. A round in which the "
        "rapporteur proposes an amendment or speaks in public addresses no group "
        "and costs nothing on that side."
    )

    row = provider_pricing(model)
    if row is not None and row.as_of:
        notes.append(
            f"Prices are {provider.name}'s published table as of {row.as_of}"
            + (f", cache-hit input ${row.cached_input_per_m}/M" if row.cached_input_per_m else "")
            + "."
        )

    if balance is None:
        balance = remaining_balance()
    cost = calibrated if calibrated is not None else list_price
    # One division, in one place, and the note comes from the same verdict the
    # runner will act on rather than from a second guess about why the share was
    # None. Guessing got it wrong in a case that will really happen: a spent
    # grant beside a live top-up leaves an empty gate pool, which is not a
    # missing exchange rate, and saying so would send the reader to fix the wrong
    # thing.
    verdict = check_spend(cost, balance)
    share = verdict.share
    if verdict.kind == NO_FIGURE:
        notes.append("The gate could NOT be applied. " + verdict.reason.splitlines()[1].strip())
    elif verdict.kind == EMPTY_POOL:
        notes.append(
            f"The gate has nothing to divide: {verdict.basis} is empty"
            + (f", though {getattr(balance, 'topped_up', 0.0) or 0.0:,.2f} "
               f"{getattr(balance, 'currency', 'USD')} of topped-up balance sits "
               "beside it, which this exercise does not spend"
               if getattr(balance, "topped_up", None) else "")
            + "."
        )

    return EpisodeCostEstimate(
        episodes=episodes,
        member_calls=member_calls,
        negotiator_calls=negotiator_calls,
        total_calls=member_calls + negotiator_calls,
        avg_member_prompt_tokens=member_tokens,
        avg_negotiator_prompt_tokens=negotiator_tokens,
        list_price_usd=list_price,
        calibrated_usd=calibrated,
        calibration_source=calibration_source,
        balance_remaining=getattr(balance, "remaining", None),
        share_of_balance=share,
        gate=balance_gate(),
        provider=provider.name,
        model=model,
        balance_currency=getattr(balance, "currency", "USD"),
        gate_basis=verdict.basis,
        balance_granted=getattr(balance, "granted", None),
        balance_topped_up=getattr(balance, "topped_up", None),
        prices_as_of=(row.as_of if row is not None else ""),
        notes=notes,
    )


def print_episode_estimate(
    definition: FileDefinition, chamber, **kwargs
) -> dict:
    """Print the estimate the way the runner prints it, and return it as a dict.

    The caller applies the gate; this prints what the gate will be applied to,
    including when there is nothing to calibrate against, because which recorded
    run an estimate leans on is money-critical information.

    Returns:
        `EpisodeCostEstimate.as_dict()`.
    """
    est = estimate_episode(definition, chamber, **kwargs)
    print("-" * 66)
    print(
        f"Episode plan: file={definition.id}  episodes={est.episodes}  "
        f"round cap={ROUND_CAP}"
    )
    print(f"  provider / model   : {est.provider} / {est.model}")
    print(
        f"  per episode: up to {est.negotiator_calls / max(est.episodes, 1):.1f} "
        f"negotiator calls + {est.member_calls // max(est.episodes, 1):,} member "
        f"calls at the roll call"
    )
    print(
        f"  measured on real prompts: member ~{est.avg_member_prompt_tokens:,.0f} "
        f"tokens, negotiator ~{est.avg_negotiator_prompt_tokens:,.0f} tokens "
        f"(at {CHARS_PER_TOKEN} chars/token)"
    )
    print()
    print(render_cost(
        CostEstimate(
            total_calls=est.total_calls,
            prompt_tokens=int(
                est.member_calls * est.avg_member_prompt_tokens
                + est.negotiator_calls * est.avg_negotiator_prompt_tokens
            ),
            completion_tokens=0,
            total_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            total_cost=est.list_price_usd,
        ),
        label="Estimated cost at list price",
    ))
    if est.calibrated_usd is not None:
        print(f"  calibration basis  : {est.calibration_source}")
        print(f"  CALIBRATED TOTAL   : ${est.calibrated_usd:,.2f}")
    if est.balance_remaining is not None:
        print(
            f"  balance            : {est.balance_remaining:,.2f} "
            f"{est.balance_currency}"
            + (
                f" (grant {est.balance_granted or 0.0:,.2f} + topped-up "
                f"{est.balance_topped_up or 0.0:,.2f}; the grant is spent first)"
                if est.balance_granted is not None or est.balance_topped_up is not None
                else ""
            )
        )
    if est.share_of_balance is not None:
        # NOT "share of balance": on an account being run down against a free
        # grant this is a share of the grant, and the line above it prints the
        # whole pool. Two different numbers a reader would otherwise assume were
        # one.
        print(
            f"  share of {est.gate_basis:<9}: {est.share_of_balance:.1%} "
            f"(hard limit {est.gate:.0%})"
        )
    for note in est.notes:
        print(f"  {note}")
    print("-" * 66)
    return est.as_dict()


def account_snapshot(model_name: str | None = None):
    """The two account-wide numbers an estimate needs, read once.

    `model_prices` and `remaining_balance` do not vary by file or by seat, so a
    caller estimating a whole table wants them once rather than once per block —
    a full baseline table is 36 blocks, which was 72 requests for two numbers.

    This lives here rather than in the runner on purpose: **`cost` is the money
    module**, and it is the one seam through which the rest of `src/game` reaches
    the engine's pricing and balance. A runner that imported them directly would
    create a second path to the same facts, and a test that stubbed the seam would
    then be stubbing something the runner had stopped going through — which is a
    money guard that silently stops guarding.

    Both are read for **the configured provider**, and that is the whole reason
    this stayed a single seam when a second provider arrived: prices and balance
    have to come from the same account, and a caller that fetched one from each
    would gate a DeepSeek run against an OpenRouter balance.

    Args:
        model_name: which model to price. None asks the configured provider what
            it calls the configured model.

    Returns:
        `(prices, balance)`, ready to hand to `estimate_episode`. `prices` is
        None when no price could be established, exactly as `model_prices`
        returns it.

    Cost: at most two free network lookups — a provider with a published price
    table answers the first from memory. No model call, no money.
    """
    if model_name is None:
        model_name = get_provider().resolve_model()
    return model_prices(model_name), remaining_balance()


def render_actual(client, *, estimated_usd: float | None = None) -> str:
    """What a finished run really cost, from the client's own usage accounting.

    The estimate is printed before a run and, until this existed, nothing was
    printed after one: actual spend had to be reconstructed from the balance
    delta or by summing the response cache on disk. Both work and neither should
    be necessary, because `OpenRouterClient` has counted it all along.

    **The cost figure is the provider's own**, accumulated from the `usage.cost`
    field OpenRouter returns on each response — not a re-derivation from token
    counts and list prices, which is what the estimate already is. When the
    provider reports no cost the line says so rather than printing a zero that
    would read as "free".

    Args:
        client: anything carrying an `OpenRouterClient`-shaped `usage`. A client
            without one yields a short note instead of a table, so a stubbed run
            never dies here.
        estimated_usd: what was projected, to print the ratio the money protocol
            actually cares about. None omits that line.

    Returns:
        A block of text. Prints nothing itself.

    Cost: arithmetic on counters already in memory. No API call, no money.
    """
    usage = getattr(client, "usage", None)
    if usage is None:
        return "\nNo usage accounting on this client, so no actual cost to report."

    calls = getattr(usage, "calls", 0)
    hits = getattr(usage, "cache_hits", 0)
    prompt = getattr(usage, "prompt_tokens", 0)
    cached = getattr(usage, "cached_prompt_tokens", 0)
    completion = getattr(usage, "completion_tokens", 0)
    cost = float(getattr(usage, "reported_cost", 0.0) or 0.0)
    derived = float(getattr(usage, "derived_cost", 0.0) or 0.0)
    billed = calls - hits

    lines = [
        "",
        "Actual run cost (from the provider's own usage block, not re-derived)",
        f"  calls              : {calls:,}"
        + (f"  ({hits:,} served from the local response cache, $0)" if hits else ""),
        f"  billed calls       : {billed:,}",
        f"  prompt tokens      : {prompt:,}"
        + (f"  ({cached:,} = {cached / prompt:.1%} from the provider prefix cache)"
           if prompt and cached else ""),
        f"  completion tokens  : {completion:,}",
    ]
    if cost > 0:
        lines.append(f"  ACTUAL TOTAL       : ${cost:,.4f}")
        if estimated_usd:
            lines.append(
                f"  vs estimate        : ${estimated_usd:,.2f} estimated, "
                f"actual is {cost / estimated_usd:.0%} of it"
            )
        if billed:
            lines.append(f"  per billed call    : ${cost / billed:.6f}")
    elif derived:
        # Not the same claim, and it must not read like one. This provider
        # publishes no cost on a response, so the figure is our arithmetic over
        # its published price table applied to its own token counts.
        lines.append(
            f"  DERIVED TOTAL      : ${derived:,.4f} — this provider reports no "
            "cost per response, so this is its published price table applied to "
            "its own token counts, NOT a figure it gave us."
        )
        if estimated_usd:
            lines.append(
                f"  vs estimate        : ${estimated_usd:,.2f} estimated, "
                f"derived is {derived / estimated_usd:.0%} of it"
            )
        lines.append("  Confirm it against the balance before and after.")
    else:
        lines.append(
            "  ACTUAL TOTAL       : not reported by the provider on these responses. "
            "Read the balance before and after instead."
        )

    for label, attr in (
        ("truncation retries", "truncations"),
        ("rate-limited (429s absorbed)", "rate_limited"),
        ("no-capacity retries", "resource_retries"),
        ("errors", "errors"),
    ):
        value = getattr(usage, attr, 0)
        if value:
            lines.append(f"  {label:<19}: {value:,}")

    served = getattr(usage, "served", None) or {}
    if served:
        lines.append("  served by (provider:model#fingerprint):")
        for identity, n in sorted(served.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {n:>7,}  {identity}")
        if len(served) > 1:
            lines.append(
                "    NOTE: more than one build served this run. On a provider "
                "whose model id is a rolling alias that can happen mid-run, and "
                "it is a fact about the measurement."
            )
    return "\n".join(lines)


__all__ = [
    "BASELINE_NEGOTIATOR_CALLS",
    "CHARS_PER_TOKEN",
    "EpisodeCostEstimate",
    "account_snapshot",
    "calibrated_prompt_cost",
    "estimate_episode",
    "game_empirical_rates",
    "print_episode_estimate",
    "render_actual",
]
