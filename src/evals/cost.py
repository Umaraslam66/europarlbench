"""What a run will cost before you start it. Arithmetic only.

Prices are arguments, never constants: the model is chosen in `.env` and its
price is whatever OpenRouter charges that day. Nothing here calls an API.

    python -m src.evals.cost --n-votes 100 --n-meps 719 \
        --avg-prompt-tokens 1800 --avg-completion-tokens 120 \
        --price-in 0.15 --price-out 0.60
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class CostEstimate:
    total_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    input_cost: float
    output_cost: float
    total_cost: float


def estimate(
    n_votes: int,
    n_meps: int,
    calls_per_mep_per_vote: float,
    avg_prompt_tokens: float,
    avg_completion_tokens: float,
    price_per_m_input: float,
    price_per_m_output: float,
    extra_calls_per_vote: float = 0.0,
) -> CostEstimate:
    """Total calls, tokens and dollars for a run.

    `extra_calls_per_vote` covers per-vote calls that are not per-MEP, such as one
    group-line deliberation call per political group. It is priced with the same
    average token counts.
    """
    calls = n_votes * (n_meps * calls_per_mep_per_vote + extra_calls_per_vote)
    prompt = calls * avg_prompt_tokens
    completion = calls * avg_completion_tokens
    cin = prompt / 1_000_000 * price_per_m_input
    cout = completion / 1_000_000 * price_per_m_output
    return CostEstimate(
        total_calls=int(round(calls)),
        prompt_tokens=int(round(prompt)),
        completion_tokens=int(round(completion)),
        total_tokens=int(round(prompt + completion)),
        input_cost=cin,
        output_cost=cout,
        total_cost=cin + cout,
    )


def render(e: CostEstimate, label: str = "Estimated run cost") -> str:
    return (
        f"{label}\n"
        f"  calls              : {e.total_calls:,}\n"
        f"  prompt tokens      : {e.prompt_tokens:,}\n"
        f"  completion tokens  : {e.completion_tokens:,}\n"
        f"  total tokens       : {e.total_tokens:,}\n"
        f"  input cost         : ${e.input_cost:,.2f}\n"
        f"  output cost        : ${e.output_cost:,.2f}\n"
        f"  TOTAL              : ${e.total_cost:,.2f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Estimate the cost of a simulation run.")
    ap.add_argument("--n-votes", type=int, required=True)
    ap.add_argument("--n-meps", type=int, required=True)
    ap.add_argument("--calls-per-mep-per-vote", type=float, default=1.0)
    ap.add_argument("--extra-calls-per-vote", type=float, default=0.0,
                    help="non-per-MEP calls per vote, e.g. one group-line call per group")
    ap.add_argument("--avg-prompt-tokens", type=float, required=True)
    ap.add_argument("--avg-completion-tokens", type=float, required=True)
    ap.add_argument("--price-in", type=float, required=True, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, required=True, help="USD per 1M output tokens")
    args = ap.parse_args()

    e = estimate(
        n_votes=args.n_votes,
        n_meps=args.n_meps,
        calls_per_mep_per_vote=args.calls_per_mep_per_vote,
        avg_prompt_tokens=args.avg_prompt_tokens,
        avg_completion_tokens=args.avg_completion_tokens,
        price_per_m_input=args.price_in,
        price_per_m_output=args.price_out,
        extra_calls_per_vote=args.extra_calls_per_vote,
    )
    print(render(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
