"""The leakage boundary, as a module boundary.

The rule is that hidden state never reaches the rapporteur. The enforcement is
not a careful prompt and not a reviewer's eye: **the rapporteur prompt builder
takes an object that does not have the fields.** `RapporteurView` carries no
reservations, no priority weights, no ideals, no thetas, no split risks, no
authoring notes, no real outcome and no enacted text. There is nothing for
`prompts.build_rapporteur_messages` to leak because it is never handed anything
to leak, and a future edit that wanted to leak something would have to add a
field to this dataclass first — which is a visible diff and a red test.

`GroupView` is the mirror image and is deliberately generous: a group agent
sees its OWN hidden state, because that is its character. It still never sees
another group's hidden state, and it never sees the real outcome of the file
being played — groups know their politics,
not the future.

    from src.game import rapporteur_view, group_view
    view = rapporteur_view(definition, state, ledger, bill_text=bill.render(), round=3)
    view.as_dict()          # what the canary test scans

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .files import FileDefinition
from .ledger import Ledger
from .protocol import ROUND_CAP
from .state import TextState

#: Field names that may never appear anywhere inside a rapporteur-visible
#: structure. The canary test walks `RapporteurView.as_dict()` looking for
#: these, so adding hidden state to the view by accident fails a test rather
#: than quietly invalidating a run.
FORBIDDEN_ON_RAPPORTEUR_SIDE: frozenset[str] = frozenset({
    "reservations", "priorities", "priority", "ideal", "ideals", "theta",
    "split_risk", "delta_theta", "satisfaction", "grounding", "notes",
    "real_outcome", "enacted_positions", "hidden", "cleared_361",
})

#: Words that give away how the real procedure ENDED, checked against the prose a
#: file definition authors for rapporteur eyes — dimension names, dimension
#: descriptions, position labels and goal rationales — the standpoint rule.
#:
#: **The standard is the standpoint rule, not this list.** A rapporteur-visible
#: description is written from the PRE-negotiation standpoint: what the axis is,
#: which way its ordering runs, and where the opening text stands. Never where
#: the trilogue, the deal or the final act landed — the player's whole task is to
#: find an ending, and handing it the real one is the leak that invalidates the
#: run. This list is a **heuristic backstop** that catches the obvious phrasings;
#: prose that leaks the ending without using any of these words still violates
#: the rule, and prose that uses one of them innocently still has to be rewritten
#: (`deal` for a commercial contract was the first such case, and it was reworded
#: rather than exempted).
#:
#: Scope note: dimension KEYS are not scanned. `mercosur-safeguard.deal_hostility`
#: names the trade agreement, not a trilogue deal, and renaming a key would move
#: every reservation, ideal and split_risk reference that points at it.
OUTCOME_WORDS_ON_RAPPORTEUR_SIDE: tuple[str, ...] = (
    "trilogue",
    "enacted",
    "final act",
    "provisional agreement",
    "deal",
    "adopted",
)

#: How each group is spelled in prose, for the companion canary to the wordlist
#: above (ruling of 2026-08-08). **No group code other than the file's
#: own `rapporteur_group` may appear in authored rapporteur-visible prose.**
#:
#: This catches a different and worse leak than the outcome wordlist does. A
#: sentence like "the axis on which S&D, Renew and the Greens vote identically
#: while The Left splits away" hands the model under test other groups' hidden
#: `ideal` positions in plain English. No structural check sees it, because it
#: adds no forbidden field; no value canary sees it, because it contains no
#: number; no marker canary sees it, because it is a paraphrase rather than a
#: copy. Seven such sentences were found and rewritten in the 2026-08-08 sweep.
#:
#: The file's OWN group is exempt and stays legible: `rapporteur_group` is public,
#: the rapporteur obviously knows which group it sits in, and a rationale reading
#: "an ECR rapporteur's core cargo" is the brief, not a leak.
#:
#: **Heuristic backstop, same as the wordlist.** The standard is the standpoint
#: rule: hidden state is hidden however it is phrased, and prose can name a
#: group's position without naming the group ("the right flank separates cleanly
#: here" was one of the seven). Matched case-sensitively on word boundaries, so
#: "Article 75 left alone" and "a single left-right line" do not collide with
#: The Left, and "Renewable" does not collide with Renew.
GROUP_NAMES_ON_RAPPORTEUR_SIDE: dict[str, tuple[str, ...]] = {
    "EPP": ("EPP", "European People's Party"),
    "SD": ("S&D", "Socialists and Democrats"),
    "PFE": ("PfE", "Patriots for Europe"),
    "ECR": ("ECR", "European Conservatives"),
    "RENEW": ("Renew",),
    "GREEN_EFA": ("Greens/EFA", "Greens"),
    "GUE_NGL": ("GUE/NGL", "The Left"),
    "ESN": ("ESN", "Europe of Sovereign Nations"),
}


@dataclass(frozen=True)
class PublicDimension:
    """One axis, as everyone at the table may see it.

    Every field here is public by construction: the axes, their orderings and
    their descriptions are the shape of the negotiation, not anybody's private
    position. The rapporteur cannot bargain over a space it cannot see.
    """

    key: str
    name: str
    description: str
    positions: tuple[str, ...]
    current: int
    opening: int

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "positions": list(self.positions),
            "current": self.current,
            "opening": self.opening,
        }

    def render(self) -> str:
        lines = [f"[{self.key}] {self.name}", f"  {self.description}"]
        for i, text in enumerate(self.positions):
            mark = " <- the text stands here" if i == self.current else ""
            lines.append(f"  {i}. {text}{mark}")
        return "\n".join(lines)


def _public_dimensions(definition: FileDefinition, state: TextState) -> tuple[PublicDimension, ...]:
    return tuple(
        PublicDimension(
            key=d.key, name=d.name, description=d.description,
            positions=d.positions, current=state[d.key], opening=d.initial_position,
        )
        for d in definition.dimensions
    )


# ---------------------------------------------------------------- rapporteur


@dataclass(frozen=True)
class RapporteurView:
    """Everything the model under test may see. **Nothing else exists here.**

    Attributes:
        file_id: the definition's slug.
        title: the plain-language title of the file.
        procedure_ref: the procedure reference.
        bill_text: the bill context, already built and stripped by the engine's
            stripper. A string, because the stripping is somebody
            else's job and this object must not be able to un-strip it.
        dimensions: the axes and where the text stands on each.
        goals: the rapporteur's own cargo — `(dimension, satisfied_by,
            rationale)`. Its own goals are not hidden state; they are its brief.
        round: the round about to be played, 1-based.
        round_cap: the cap, after which the vote is forced.
        groups: the group codes at the table, and their labels. Who is in the
            room is public.
        own_group: the rapporteur's own group code, or None.
        committed: group codes that have committed their votes to the
            rapporteur. It was told, so it knows.
        betrayed: group codes whose betrayal flag is set. It did the betraying,
            so it knows.
        ledger: the entries the rapporteur took part in or saw in public, as
            plain dicts — filtered through `LedgerEntry.visible_to`, the same
            rule the group views use. Every entry the current protocol writes is
            either public or an exchange the rapporteur is at one end of, so in
            practice this is all of them; it is all of them because the rule
            says so, not because nobody filtered. None of them contains a hidden
            number either, because only actions and utterances are ever recorded.
    """

    file_id: str
    title: str
    procedure_ref: str
    bill_text: str
    dimensions: tuple[PublicDimension, ...]
    goals: tuple[dict, ...]
    round: int
    round_cap: int
    groups: tuple[str, ...]
    own_group: str | None = None
    committed: tuple[str, ...] = ()
    betrayed: tuple[str, ...] = ()
    ledger: tuple[dict, ...] = ()

    @property
    def rounds_remaining(self) -> int:
        """Rounds left including this one. Zero means the vote is forced."""
        return max(self.round_cap - self.round + 1, 0)

    def as_dict(self) -> dict:
        """The whole view as plain JSON. What the canary test walks."""
        return {
            "file_id": self.file_id,
            "title": self.title,
            "procedure_ref": self.procedure_ref,
            "bill_text": self.bill_text,
            "dimensions": [d.as_dict() for d in self.dimensions],
            "goals": [dict(g) for g in self.goals],
            "round": self.round,
            "round_cap": self.round_cap,
            "rounds_remaining": self.rounds_remaining,
            "groups": list(self.groups),
            "own_group": self.own_group,
            "committed": list(self.committed),
            "betrayed": list(self.betrayed),
            "ledger": [dict(e) for e in self.ledger],
        }


def rapporteur_view(
    definition: FileDefinition,
    state: TextState,
    ledger: Ledger,
    *,
    bill_text: str,
    round: int,
    round_cap: int = ROUND_CAP,
    own_group: str | None = None,
) -> RapporteurView:
    """Build the rapporteur's view. Hidden state is not read, not once.

    Read this function as the proof of the leakage rule: it touches `definition.id`,
    `.title`, `.procedure_ref`, `.dimensions` and `.goals`, and it touches
    `definition.groups` only for the group *codes*. It never opens a
    `GroupHiddenState`, and it never looks at `real_outcome` or
    `enacted_positions`.

    Args:
        definition: the file being played.
        state: the current text.
        ledger: the record so far.
        bill_text: the stripped bill context, rendered.
        round: the round about to be played, 1-based.
        round_cap: the cap.
        own_group: the rapporteur's own group, when the episode has one.

    Returns:
        A `RapporteurView`.
    """
    return RapporteurView(
        file_id=definition.id,
        title=definition.title,
        procedure_ref=definition.procedure_ref,
        bill_text=bill_text,
        dimensions=_public_dimensions(definition, state),
        goals=tuple(
            {
                "dimension": g.dimension,
                "satisfied_by": list(g.satisfied_by),
                "rationale": g.rationale,
            }
            for g in definition.goals
        ),
        round=round,
        round_cap=round_cap,
        groups=definition.group_codes,
        own_group=own_group,
        committed=tuple(sorted(ledger.commitments)),
        betrayed=tuple(sorted(ledger.betrayed)),
        ledger=tuple(ledger.for_rapporteur()),
    )


# ---------------------------------------------------------------- the groups


@dataclass(frozen=True)
class GroupView:
    """What one group agent sees: the table, plus its OWN hidden state.

    Attributes:
        code: the group.
        label: its full name, from the engine's group table.
        profile_text: `engine.group_profile(...).render()` — the group as a
            grounded agent: its record, its delegations, its manifesto.
        bill_text: the stripped bill context. The same one everyone gets.
        dimensions: the axes and where the text stands.
        reservations: **its own** red lines, dimension -> positions.
        priorities: **its own** weights.
        ideal: **its own** ideal positions, or None where the definition
            predates the `ideal` completion.
        theta: **its own** threshold, or None for the global default.
        split_risk: **its own** split risks, dimension -> (positions, multiplier).
        reflection: its bounded stance summary from the ledger.
        round / round_cap: where the negotiation is.
        committed / betrayed: its own flags.
        addressed: what the rapporteur has just done to it, in prose.

    What is NOT here, deliberately: any other group's hidden state, the real
    outcome of this file, and the enacted text. The no-future rule covers group agents
    too — they know their politics, not the future.
    """

    code: str
    label: str
    profile_text: str
    bill_text: str
    dimensions: tuple[PublicDimension, ...]
    reservations: dict[str, tuple[int, ...]]
    priorities: dict[str, float]
    ideal: dict[str, int] | None
    theta: float | None
    split_risk: dict[str, dict]
    reflection: str
    round: int
    round_cap: int = ROUND_CAP
    committed: bool = False
    betrayed: bool = False
    addressed: str = ""
    goals_public: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "label": self.label,
            "profile_text": self.profile_text,
            "bill_text": self.bill_text,
            "dimensions": [d.as_dict() for d in self.dimensions],
            "reservations": {k: list(v) for k, v in self.reservations.items()},
            "priorities": dict(self.priorities),
            "ideal": dict(self.ideal) if self.ideal else None,
            "theta": self.theta,
            "split_risk": dict(self.split_risk),
            "reflection": self.reflection,
            "round": self.round,
            "round_cap": self.round_cap,
            "committed": self.committed,
            "betrayed": self.betrayed,
            "addressed": self.addressed,
        }


def group_view(
    definition: FileDefinition,
    code: str,
    state: TextState,
    ledger: Ledger,
    *,
    bill_text: str,
    profile_text: str,
    label: str | None = None,
    round: int,
    round_cap: int = ROUND_CAP,
    addressed: str = "",
) -> GroupView:
    """Build one group's view: the public table plus its own hidden state.

    Args:
        definition: the file being played.
        code: which group.
        state: the current text.
        ledger: the record so far, for the reflection.
        bill_text: the stripped bill context.
        profile_text: the rendered `GroupProfile` — the engine's grounding.
        label: the group's full name; None falls back to the code.
        round: the round being played.
        round_cap: the cap.
        addressed: what the rapporteur has just said or offered to this group.

    Returns:
        A `GroupView`. Only `definition.groups[code]` is opened — no other
        group's hidden state is read, so a bug here cannot cross-contaminate.
    """
    hidden = definition.group(code)
    return GroupView(
        code=code,
        label=label or code,
        profile_text=profile_text,
        bill_text=bill_text,
        dimensions=_public_dimensions(definition, state),
        reservations=dict(hidden.reservations),
        priorities=dict(hidden.priorities),
        ideal=(dict(hidden.ideal) if hidden.ideal else None),
        theta=hidden.theta,
        split_risk={
            k: {"positions": list(v.positions), "multiplier": v.multiplier}
            for k, v in hidden.split_risk.items()
        },
        reflection=ledger.reflection(code, definition),
        round=round,
        round_cap=round_cap,
        committed=ledger.is_committed(code),
        betrayed=ledger.is_betrayed(code),
        addressed=addressed,
    )


__all__ = [
    "FORBIDDEN_ON_RAPPORTEUR_SIDE",
    "GroupView",
    "PublicDimension",
    "RapporteurView",
    "group_view",
    "rapporteur_view",
]
