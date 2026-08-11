"""Every knob a simulation run has, as one immutable object.

A command-line simulation threads an `argparse.Namespace` through every function
it has, so nothing below `main()` can be called without first faking a command
line. That is the one real tangle the game hits when it drives the engine as a
library: the game has no CLI, and it needs to run one vote at a time from inside
a negotiation loop.

`EngineConfig` is that Namespace as a frozen dataclass. Every default here is the
one the engine was calibrated with, not a fresh choice.

It stays attribute-compatible with a Namespace on purpose (same names, same
types), so `from_args` can accept either and the frozen prediction paths cannot
tell the difference — which is what keeps the prompt golden passing.

    from src.engine import EngineConfig
    cfg = EngineConfig(set="pilot")                     # every default
    cfg = dataclasses.replace(cfg, deliberate=True)     # a variant

Nothing here reads the database, opens a socket, or costs money.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields

from ..agents.context import DEFAULT_MAX_CONTEXT_CHARS
from ..agents.deliberate import DEFAULT_VOICES
from ..agents.profile import DEFAULT_MANIFESTO_CHARS

#: Fallback when `ASSUMED_TRAINING_CUTOFF` is not in the environment. Same
#: literal as the runner's `--assumed-cutoff` default; see `ASSUMED_CUTOFF_NOTE`
#: in `src/agents/run.py` for why this date and not another.
DEFAULT_ASSUMED_CUTOFF = "2026-04-24"


def _assumed_cutoff_default() -> str:
    """The runner reads this env var when it builds its parser; so do we."""
    return os.environ.get("ASSUMED_TRAINING_CUTOFF", DEFAULT_ASSUMED_CUTOFF)


@dataclass(frozen=True)
class EngineConfig:
    """One run's settings. Frozen: build a variant with `dataclasses.replace`.

    Field names match the argparse `dest` names a command-line front end would
    use, so an `EngineConfig` can stand in for a parsed Namespace anywhere one is
    expected.

    Args (all optional except `set`):
        set: which frozen vote set to run — "pilot", "dev" or "test".
        votes: use only the first N votes of the set; None means all of them.
        meps: subsample N MEPs per vote (smoke tests); None means the full chamber.
        concurrency: worker threads in the per-vote fan-out.
        dry_run: print the estimate and stop. CLI-only; `simulate_vote` ignores it.
        yes: accept the printed cost estimate. CLI-only; `simulate_vote` ignores it.
        seed: seed for MEP subsampling and deliberation voice sampling.
        temperature: sampling temperature passed to every call.
        max_tokens: completion budget for a member's own vote call.
        max_context_chars: ceiling on the stripped bill summary.
        manifesto_chars: total manifesto budget per profile; 0 removes manifestos.
        deliberate: run the group-line step before members vote.
        delegations: add the per-group delegation step (requires `deliberate`).
        delegation_max_tokens: completion budget for a delegation call.
        voices: member perspectives sampled into each group's deliberation call.
        group_max_tokens: completion budget for a group-line call.
        manifesto_v2: select manifesto passages by policy area instead of the head.
        drop_vote_day_summary: also drop the OEIL block dated on the day of the vote.
        avg_completion_tokens: for the pre-run estimate only; never sent anywhere.
        assumed_cutoff: assumed training cutoff, recorded in the run metadata.
    """

    set: str
    votes: int | None = None
    meps: int | None = None
    concurrency: int = 8
    dry_run: bool = False
    yes: bool = False
    seed: int = 42
    temperature: float = 0.0
    max_tokens: int = 300
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    manifesto_chars: int = DEFAULT_MANIFESTO_CHARS
    deliberate: bool = False
    delegations: bool = False
    delegation_max_tokens: int = 1200
    voices: int = DEFAULT_VOICES
    group_max_tokens: int = 400
    manifesto_v2: bool = False
    drop_vote_day_summary: bool = False
    avg_completion_tokens: float = 45.0
    assumed_cutoff: str = field(default_factory=_assumed_cutoff_default)
    approved_test_run: str | None = None
    allow_overwrite_frozen: bool = False
    tag: str | None = None
    out: str | None = None
    no_cache: bool = False
    prime_cache: bool = True
    provider: str | None = None

    @classmethod
    def from_args(cls, args) -> "EngineConfig":
        """Build from anything with the runner's attribute names.

        Args:
            args: an `argparse.Namespace` from `src.agents.run.build_parser()`, or
                any object carrying the same attributes.

        Returns:
            An `EngineConfig` holding exactly the values `args` carries. Missing
            attributes fall back to this class's defaults, so a partial stand-in
            still produces a complete config.
        """
        return cls(
            **{
                f.name: getattr(args, f.name)
                for f in fields(cls)
                if hasattr(args, f.name)
            }
        )
