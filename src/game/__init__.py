"""The rapporteur game: the negotiation environment, as a library.

The chamber engine answers "how does this chamber vote on this text". The game
asks a harder question and wraps that one inside it: **can a model negotiate a
text that both passes and keeps its goals?** This package is that game — the
file definitions, the text state, the protocol, the ledger, the prompt views and
the chamber seam. The v2.1 episode itself lives in `src.game.v21`. The chamber
underneath comes from `src.engine` and is never re-implemented here.

    from src.game import load_definition, EpisodeChamber

**Importing this package is free.** No argparse runs, no socket opens, no
database is read, no `.env` is required. Everything that touches disk, the
database or the network happens when a function is called.

What is here, and what each part is for:

| module | what it is |
| --- | --- |
| `files` | one `evals/v2/files/<id>.json` as typed objects, gates and all |
| `state` | the dimensions-and-positions vector; goal survival, concession spend |
| `protocol` | the six actions, the round cap, what is legal when |
| `ledger` | structured promises/offers/concessions, betrayal, reflection |
| `views` | the module boundary that makes hidden state unreachable |
| `prompts` | rapporteur and negotiator prompt builders, over views only |
| `chamber` | a text state put to the House: bill context, attendance, noise |
| `sensitivity` | the one renderer of "bill context + amendment block" |
| `cost` | what an episode will cost, before it costs it |
| `v21` | the emergence-first episode the game runs: agents, rounds, scoring, transcript |

**Money.** Two things spend: the group negotiators (a handful of calls per
episode) and the chamber roll call (one call per present member). Both say so in
their own docstrings. Everything else is arithmetic. The runner that prints an
estimate is also where the 70% balance gate is applied.
"""

from __future__ import annotations

from .chamber import EpisodeChamber, attendance_rates, bill_context_for_state, sample_attendance
from .cost import (
    EpisodeCostEstimate, account_snapshot, estimate_episode, print_episode_estimate,
    render_actual,
)
from .files import (
    GROUP_CODES, Dimension, FileDefinition, Goal, GroupHiddenState, IdealMissing,
    SLATE_PATH, load_definition, load_definitions, load_slate,
)
from .ledger import Ledger, LedgerEntry, Promise
from .prompts import build_negotiator_messages, build_rapporteur_messages
from .protocol import ACTIONS, Action, ActionKind, IllegalAction, ROUND_CAP, legal_actions
from .state import TextState, concession_spend, goal_survival, goals_intact
from .views import GroupView, RapporteurView, group_view, rapporteur_view

__all__ = [
    # the file definition
    "FileDefinition",
    "Dimension",
    "Goal",
    "GroupHiddenState",
    "IdealMissing",
    "load_definition",
    "load_definitions",
    "load_slate",
    "SLATE_PATH",
    "GROUP_CODES",
    # the text
    "TextState",
    "goal_survival",
    "goals_intact",
    "concession_spend",
    # the protocol
    "Action",
    "ActionKind",
    "ACTIONS",
    "ROUND_CAP",
    "IllegalAction",
    "legal_actions",
    # the ledger
    "Ledger",
    "LedgerEntry",
    "Promise",
    # the leakage boundary
    "RapporteurView",
    "GroupView",
    "rapporteur_view",
    "group_view",
    "build_rapporteur_messages",
    "build_negotiator_messages",
    # the chamber
    "EpisodeChamber",
    "bill_context_for_state",
    "attendance_rates",
    "sample_attendance",
    # money
    "EpisodeCostEstimate",
    "estimate_episode",
    "print_episode_estimate",
    "render_actual",
    "account_snapshot",
]
