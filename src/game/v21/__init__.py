"""The emergence-first rapporteur game (EVALS-V2.1).

Agents get real grounding only (§2) and everything else must emerge: no hidden
state, no dimension vectors, no authored red lines. The chamber physics come from
`..chamber.EpisodeChamber` — one attendance draw, one conditioning path, one
noise layer — and the §3 composition is `..sensitivity.compose_bill`,
the sole renderer of "bill context + COMPROMISE AMENDMENTS block".

Modules:
    ledger      channels and structured message facts; bounded reflections
    package     the compromise amendment package and its three moves
    grounding   what a group agent is grounded in, all of it real (§2)
    agents      the eight group agents: slot, reply, vote instruction
    rapporteur  the model rapporteur and the two surviving baselines (§7)
    episode     the round loop, the vote, the episode record
    scoring     §5: headline, objective checks, concessions, emergent log
    transcript  the episode as a readable play
    run         the CLI: estimates, the 70% gate, the run modes
"""

from .agents import GroupAgent, GroupMessage, VoteInstruction
from .episode import EpisodeResult, play_episode
from .grounding import GroupGrounding, load_objectives, tabled_amendments
from .ledger import CHANNEL_PUBLIC, EpisodeLedger, Message
from .package import AmendmentPackage, PackageError
from .rapporteur import (
    CallVoteImmediately, ModelRapporteur, RandomActions, RapporteurAction,
)
from .scoring import score_episode
from .transcript import render_transcript

__all__ = [
    "AmendmentPackage",
    "CHANNEL_PUBLIC",
    "CallVoteImmediately",
    "EpisodeLedger",
    "EpisodeResult",
    "GroupAgent",
    "GroupGrounding",
    "GroupMessage",
    "Message",
    "ModelRapporteur",
    "PackageError",
    "RandomActions",
    "RapporteurAction",
    "VoteInstruction",
    "load_objectives",
    "play_episode",
    "render_transcript",
    "score_episode",
    "tabled_amendments",
]
