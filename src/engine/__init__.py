"""The chamber engine, as a library.

The engine decides how one member of the House votes on one text, and counts the
result. The game needs that machinery driven from inside a negotiation loop, so
this package is the seam: everything the game imports comes from here, and the
modules underneath are wrapped rather than reached into directly.

    from src.engine import EngineConfig, simulate_vote, group_profile

**Importing this package is free.** No argparse runs, no socket opens, no
database is read and no `.env` is required. Everything that touches disk or the
network happens when a function is called.

What is exported, and what each part is for:

| name | what it is |
| --- | --- |
| `EngineConfig` | every run setting, frozen |
| `simulate_vote`, `VoteSimulation`, `predict_member`, `accumulate_deliberation_stats` | one roll-call vote, one call per member |
| `chamber_vote`, `ChamberVote`, `seated_roster`, `Roster`, `GroupTally`, `tally`, `ABSOLUTE_MAJORITY`, `CHAMBER_SEATS`, `GROUP_SEATS` | the same vote, counted: does the text pass |
| `DefectionNoise`, `NoiseParams`, `DEFAULT_NOISE_PARAMS`, `DefectionStructure`, `build_defection_structure`, `DefectionShape`, `defection_shape` | defection with the right shape, sampled onto a group-line-conditioned prediction |
| `group_profile`, `GroupProfile`, `GroupCapsule`, `GroupDelegation` | a group as a grounded agent |
| `ProfileStore`, `MEPProfile`, `Prediction` | the member-level pieces those need |
| `OpenRouterClient`, `chat_or_error`, `LLMResponse`, `LLMError`, `FatalLLMError`, `load_env`, `remaining_balance`, `model_prices`, `Balance` | the model client and its one error contract |
| `get_provider`, `provider_names`, `Provider`, `Pricing`, `provider_pricing` | which API a call goes to, and what it costs there |
| `build_bill_context`, `build_bill_context_for_vote_id`, `BillContext`, `strip_outcomes`, `contains_leak`, `primary_area`, `STRIP_FAMILIES` | the bill context, with the leakage stripper attached |
| `build_mep_messages`, `render_announced`, `GroupLine` | the deliberative member prompt, as the engine builds it |
| `CostEstimate`, `estimate_cost`, `render_cost` | what a run will cost, before it runs |
| `check_spend`, `GateVerdict`, `balance_gate`, `usd_remaining`, `share_of_balance` | the one function that decides whether a run may start, and the 70% threshold it applies |
| `first_json_object`, `json_objects` | finding the JSON object inside a model's prose |
| `evaluate`, `Report`, `join_truth`, `group_majorities`, `balanced_accuracy`, `per_class_recall`, `weighted_f1`, `binary_prf`, `big_split_cells` | the frozen tally-level scoring |

Two of these can spend money — `simulate_vote` and `predict_member` — and both
say so in their own docstrings. Nothing else in this list makes an API call.

Three exports carry no docstring of their own, so they are described here:

* `build_bill_context_for_vote_id(vote_id, **kwargs)` — the same stripped context
  `build_bill_context` builds, looked up by vote id instead of handed a vote row.
  It opens and closes its own SQLite connection; pass a row to `build_bill_context`
  directly if you already have a connection open. Raises `KeyError` for an unknown id.
* `render_cost(estimate, label="Estimated run cost")` — a `CostEstimate` as the
  block of text the runner prints before it spends anything: calls, prompt tokens,
  completion tokens, total tokens, input cost, output cost, total. Returns a string
  and prints nothing itself.
* `per_class_recall(truth, pred, classes=POSITIONS)` — recall for each of FOR,
  AGAINST and ABSTENTION separately, as a dict. A class absent from `truth` maps to
  NaN rather than 0, so "never occurred" and "never caught" stay distinguishable.
  Documented here rather than in `src/evals/metrics.py` because that module is
  frozen and carries no prose beyond what its own contract needs.
"""

from __future__ import annotations

from ..agents.context import (
    STRIP_FAMILIES, BillContext, build_bill_context, build_bill_context_for_vote_id,
    contains_leak, primary_area, strip_outcomes,
)
from ..agents.deliberate import GroupLine, build_mep_messages, render_announced
from ..agents.llm import (
    LLM_CACHE as _LLM_CACHE, Balance, FatalLLMError, LLMError, LLMResponse,
    OpenRouterClient, chat_or_error, load_env, model_prices, provider_pricing,
    remaining_balance,
)
from ..agents.providers import Pricing, Provider, get_provider, provider_names
from ..agents.member_vote import Prediction, build_messages as build_single_agent_messages
from ..agents.profile import MEPProfile, ProfileStore
from ..evals.cost import CostEstimate
from ..evals.cost import estimate as estimate_cost
from ..evals.cost import render as render_cost
from ..evals.metrics import (
    BIG_SPLIT_THRESHOLD, Report, balanced_accuracy, big_split_cells, binary_prf,
    evaluate, group_majorities, join_truth, per_class_recall, weighted_f1,
)
from .chamber import (
    ABSOLUTE_MAJORITY, CHAMBER_SEATS, GROUP_SEATS, ChamberVote, GroupTally, Roster,
    chamber_vote, seated_roster, tally,
)
from .config import EngineConfig
from .noise import DEFAULT_PARAMS as DEFAULT_NOISE_PARAMS
from .noise import (
    DefectionNoise, DefectionShape, DefectionStructure, NoiseParams,
    defection_shape,
)
from .noise import build_structure as build_defection_structure
from .budget import (
    DEFAULT_MAX_BALANCE_SHARE, EMPTY_POOL, GateVerdict, MAX_BALANCE_SHARE,
    MAX_BALANCE_SHARE_ENV, NO_FIGURE, OVER_LINE, balance_gate, check_spend,
    gate_pool, share_of_balance, usd_remaining,
)


from .parsing import first_json_object, json_objects

from .profiles import GroupCapsule, GroupDelegation, GroupProfile, group_profile
from .simulate import (
    VoteSimulation, accumulate_deliberation_stats, predict_member, simulate_vote,
)


def llm_cache_root():
    """Root of the on-disk response cache (`data/cache/llm/`), through the seam.

    `src/game` measures recorded provider usage out of this cache for its cost
    calibration and may not deep-import `src.agents` to find it — the module
    boundary the test suite enforces. A function rather than a re-exported
    constant, matching how the seam exposes the engine's other money facts.
    """
    return _LLM_CACHE

__all__ = [
    # run settings
    "EngineConfig",
    # simulating a vote
    "simulate_vote",
    "VoteSimulation",
    "predict_member",
    "accumulate_deliberation_stats",
    "Prediction",
    # the whole House, counted
    "chamber_vote",
    "ChamberVote",
    "seated_roster",
    "Roster",
    "GroupTally",
    "tally",
    "ABSOLUTE_MAJORITY",
    "CHAMBER_SEATS",
    "GROUP_SEATS",
    # defection, with the right shape
    "DefectionNoise",
    "NoiseParams",
    "DEFAULT_NOISE_PARAMS",
    "DefectionStructure",
    "build_defection_structure",
    "DefectionShape",
    "defection_shape",
    # grounding
    "group_profile",
    "GroupProfile",
    "GroupCapsule",
    "GroupDelegation",
    "ProfileStore",
    "MEPProfile",
    # the model client
    "OpenRouterClient",
    "chat_or_error",
    "LLMResponse",
    "LLMError",
    "FatalLLMError",
    "build_single_agent_messages",
    "llm_cache_root",
    "load_env",
    "remaining_balance",
    "model_prices",
    "Balance",
    # which API a call goes to, and what it costs there
    "get_provider",
    "provider_names",
    "Provider",
    "Pricing",
    "provider_pricing",
    # bill context and the leakage stripper
    "build_bill_context",
    "build_bill_context_for_vote_id",
    "BillContext",
    "strip_outcomes",
    "contains_leak",
    "primary_area",
    "STRIP_FAMILIES",
    # the deliberative member prompt, as the engine builds it
    "build_mep_messages",
    "render_announced",
    "GroupLine",
    # cost, before spending anything
    "CostEstimate",
    "estimate_cost",
    "render_cost",
    "DEFAULT_MAX_BALANCE_SHARE",
    "MAX_BALANCE_SHARE",
    "MAX_BALANCE_SHARE_ENV",
    "balance_gate",
    "check_spend",
    "GateVerdict",
    "gate_pool",
    "OVER_LINE",
    "NO_FIGURE",
    "EMPTY_POOL",
    "usd_remaining",
    "share_of_balance",
    # reading a model's answer
    "first_json_object",
    "json_objects",
    # scoring
    "evaluate",
    "Report",
    "join_truth",
    "group_majorities",
    "balanced_accuracy",
    "per_class_recall",
    "weighted_f1",
    "binary_prf",
    "big_split_cells",
    "BIG_SPLIT_THRESHOLD",
]
