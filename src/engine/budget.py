"""The spend gate: the one place that decides whether a run may start.

A run is refused before it begins if its projected cost would eat more than
`MAX_BALANCE_SHARE` of what is left on the account. The threshold, the reading
of the account and the verdict all live here, so there is exactly one of each —
a second copy of a spend gate is how a spend gate stops being a gate.

    from src.engine import balance_gate, check_spend

What a run of the game actually costs per token is measured separately, from
that provider's own recorded responses; see `src.game.cost.game_empirical_rates`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Never start a run projected to eat more than this share of what is left on
#: the account. A run that dies at 90% of the balance leaves nothing to finish
#: it with, and the half-written result is worthless.
#:
#: This is the ONLY definition of the threshold in the repo. Everything that
#: needs it calls `balance_gate()`; a second literal somewhere else is how the
#: gate and the number printed beside it drift apart.
DEFAULT_MAX_BALANCE_SHARE = 0.70

#: Env var that moves the threshold. The gate is a safety rail on someone
#: else's money, so it is configuration rather than a per-run ceremony: an
#: operator who wants a different ceiling sets it once, in the open, and every
#: run and every printed line agrees about what it is.
MAX_BALANCE_SHARE_ENV = "EPB_MAX_BALANCE_SHARE"


def balance_gate() -> float:
    """The hard ceiling on what share of the remaining balance a run may cost.

    Reads `EPB_MAX_BALANCE_SHARE` when it is set to a fraction in (0, 1];
    anything else — unparseable, zero, negative, above 1 — falls back to
    `DEFAULT_MAX_BALANCE_SHARE` rather than guessing what was meant. A typo must
    never be able to widen a spend gate.

    Returns:
        The share, as a fraction. 0.70 unless the environment says otherwise.

    Cost: nothing. No API call, no money.
    """
    raw = os.environ.get(MAX_BALANCE_SHARE_ENV)
    if raw:
        try:
            share = float(raw)
        except ValueError:
            return DEFAULT_MAX_BALANCE_SHARE
        if 0 < share <= 1:
            return share
    return DEFAULT_MAX_BALANCE_SHARE


#: Backwards-compatible alias for the default. Call `balance_gate()` instead:
#: this constant cannot see the environment and is only the fallback value.
MAX_BALANCE_SHARE = DEFAULT_MAX_BALANCE_SHARE


#: A refusal because the run is simply too big for an account we *can* read.
#: Both numbers are known and the projection is over the line.
OVER_LINE = "over_line"

#: A refusal because no comparable figure exists — an unreadable account, or one
#: kept in a currency nobody has given a rate for.
NO_FIGURE = "no_figure"

#: A refusal because the pool the gate divides is empty.
EMPTY_POOL = "empty"


@dataclass(frozen=True)
class GateVerdict:
    """Whether a projected spend may go ahead, and what to print if not.

    Attributes:
        allowed: the only field a caller may branch on. **A verdict that could
            not be computed is `False`**, not None and not a pass.
        share: the fraction of the gate's pool the run would eat, or None when no
            comparable figure existed.
        gate: the threshold in force.
        basis: which pool `share` is a share of, for printing. Not always the
            whole balance — an account being run down against a free grant is
            gated on the grant — so anything printing a share must print this
            beside it or the reader will take it for a share of the balance.
        kind: `""` when allowed, else `OVER_LINE`, `NO_FIGURE` or `EMPTY`.
        reason: the whole refusal, remedies included. Empty when allowed.
    """

    allowed: bool
    share: float | None
    gate: float
    basis: str = "the remaining balance"
    kind: str = ""
    reason: str = ""


def gate_pool(balance) -> tuple[float | None, str]:
    """The dollar figure the gate divides into, and what pool that is.

    **Both halves travel together on purpose.** The amount alone is not enough to
    print honestly: on an account being run down against a free grant it is the
    grant, not the balance, and a line reading "share of balance" beside it would
    be describing a different number than the one the gate used.

    Prefers a provider-aware `Balance`, which knows that an account being run
    down against a free grant must be gated on the grant alone. Falls back to the
    plain remaining balance, and then to a bare `.remaining` attribute — the test
    suite is full of stand-ins carrying nothing else, and a seam that stopped
    accepting them would be a seam the runners stopped going through.
    """
    if balance is None:
        return None, "the remaining balance"
    if hasattr(balance, "gate_amount_usd"):
        return balance.gate_amount_usd, getattr(
            balance, "gate_basis_label", "the remaining balance"
        )
    if hasattr(balance, "remaining_usd"):
        return balance.remaining_usd, "the remaining balance"
    return getattr(balance, "remaining", None), "the remaining balance"


def check_spend(cost_usd: float, balance, gate: float | None = None) -> GateVerdict:
    """The one place that decides whether a run may start. Every gate calls this.

    Three ways to fail, and all three are refusals rather than warnings:

    1. **No comparable figure.** The account is kept in a currency nobody has
       given a dollar rate for, or the balance could not be read at all. This
       used to print a warning and let the run proceed, which meant the single
       most likely real-world configuration — a DeepSeek account denominated in
       CNY — silently disabled the spend gate on a run that then spent. An
       unappliable gate is not a passed gate.
    2. **Nothing left.** A zero pool is a refusal, and it is checked before the
       division rather than discovered by it.
    3. **Over the threshold.** The original rule, unchanged: 70%.

    Args:
        cost_usd: the projected cost in dollars.
        balance: a `Balance` or any stand-in with a `remaining` attribute.
        gate: the threshold; None reads `balance_gate()`.

    Returns:
        A `GateVerdict`. `reason` is a finished block of text naming the remedy,
        so every caller says the same thing about the same situation.

    Cost: a division. No API call, no money.
    """
    gate = balance_gate() if gate is None else gate
    pool, basis = gate_pool(balance)

    if pool is None:
        currency = getattr(balance, "currency", "USD")
        note = getattr(balance, "note", "")
        if getattr(balance, "remaining", None) is not None and currency != "USD":
            remedy = (
                f"The account is denominated in {currency} and no dollar rate is "
                f"configured, so a dollar cost cannot be compared to it.\n"
                f"  Set USD_PER_{currency.upper()} in .env and run this again. No "
                "rate is guessed here on purpose: an invented exchange rate in "
                "front of a spend gate is worse than no gate."
            )
        else:
            remedy = (
                "No balance could be read"
                + (f" ({note})" if note else "")
                + ".\n  Fix the account endpoint, or set OPENROUTER_TRACKED_BALANCE "
                "in .env so there is a figure to gate against."
            )
        return GateVerdict(
            allowed=False, share=None, gate=gate, basis=basis, kind=NO_FIGURE,
            reason=(
                f"REFUSED: the {gate:.0%} spend gate could not be applied, so this "
                f"run does not start.\n  {remedy}\n  There is no override: a gate "
                "that could not be computed is not a gate anyone can reason past."
            ),
        )

    if pool <= 0:
        return GateVerdict(
            allowed=False, share=None, gate=gate, basis=basis, kind=EMPTY_POOL,
            reason=(
                f"REFUSED: {basis} is ${pool:,.2f}. There is nothing to spend.\n"
                "  Top the account up, or point the run at one that has something "
                f"on it.\n  There is no override: {gate:.0%} of nothing is nothing."
            ),
        )

    share = cost_usd / pool
    if share > gate:
        return GateVerdict(
            allowed=False, share=share, gate=gate, basis=basis, kind=OVER_LINE,
            reason=(
                f"REFUSED: this run is projected to cost ${cost_usd:,.2f}, which is "
                f"{share:.0%} of the ${pool:,.2f} in {basis}. The hard limit is "
                f"{gate:.0%} (fixed project policy).\n  Cut the run, or top "
                "the account up."
            ),
        )
    return GateVerdict(allowed=True, share=share, gate=gate, basis=basis)


def usd_remaining(balance) -> float | None:
    """The pool the gate divides into, as a dollar figure. For printing.

    Every estimate in this repo is priced in USD, because every price table is.
    A balance is not necessarily: a provider can keep an account in another
    currency, and one of them keeps a free grant that the gate is applied to on
    its own.

    Args:
        balance: a `Balance`, or any stand-in with a `remaining` attribute. The
            test suite is full of the latter, which is why the fallback exists.

    Returns:
        The dollar figure, or None when there is no balance at all or when it is
        in a currency with no configured rate. **None means the gate cannot be
        applied, which `check_spend` turns into a refusal.** It is never zero and
        never a guessed exchange rate.

    Cost: attribute reads. No API call, no money.
    """
    return gate_pool(balance)[0]


def share_of_balance(cost_usd: float, balance) -> float | None:
    """What share of the gate's pool a projected dollar cost would eat.

    For printing. **The decision is `check_spend`**, which is the only function
    allowed to answer "may this run start" — a caller that branched on this one
    would have to reinvent what None means, and the answer it reached last time
    was "carry on", which is how a run spent against a gate nobody could apply.

    Args:
        cost_usd: the projected cost.
        balance: a `Balance` or stand-in.

    Returns:
        The share as a fraction, or None when no comparable figure existed.

    Cost: a division. No API call, no money.
    """
    pool, _ = gate_pool(balance)
    if not pool:
        return None
    return cost_usd / pool


__all__ = [
    "EMPTY_POOL",
    "GateVerdict",
    "NO_FIGURE",
    "OVER_LINE",
    "DEFAULT_MAX_BALANCE_SHARE",
    "MAX_BALANCE_SHARE",
    "MAX_BALANCE_SHARE_ENV",
    "balance_gate",
    "check_spend",
    "gate_pool",
    "share_of_balance",
    "usd_remaining",
]
