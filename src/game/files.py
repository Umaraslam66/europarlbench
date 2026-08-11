"""One `evals/v2/files/<id>.json` as typed objects the game can play.

The slate, the procedure references and the grounding work are what the episode
reads. The typed hidden-state objects this module also builds — reservations,
priorities, ideals, split_risk, theta — belong to the structured representation
in `state.py`, which the episode does not use; they are parsed and carried, never
put in front of an agent.

The JSON is the pre-registered environment for one legislative file: the
contested axes, the rapporteur's cargo, and eight groups' hidden reservations,
priorities, ideals and split risks. A separate authoring validator
decides whether a definition is *admissible*; this module decides how it is
*read*. The two are deliberately separate — the validator is a json-and-sqlite
script that runs the authoring gates, and the game must be able to load a
definition without a database anywhere near it.

    from src.game import load_definition
    d = load_definition("evals/v2/files/return-regulation.json")
    d.dimensions[0].positions[d.dimensions[0].initial_position]

**Two schema shapes, both read.** The file table froze at `schema_version` 5 and
every committed definition is at 5; the older shape survives only in test
fixtures, and this loader still reads it so those fixtures do not have to be
rewritten to say something they are not testing:

* `groups.<code>.reservations.<dim>` is `{"positions": [...], "evidence": "..."}`
  at v5 and a bare `[...]` before it. Both load. The positions are the mechanic;
  the evidence class is authoring provenance and is kept on
  `GroupHiddenState.reservation_evidence` rather than dropped.
* `groups.<code>.ideal` — the group's hidden ideal position per dimension.
  Required wherever a group's satisfaction has to be computed, because
  satisfaction is undefined without it. Read when present; its absence is not a
  load error (the pre-v5 fixtures predate it), but asking for the ideal of a
  group that lacks one raises `IdealMissing` rather than inventing a number.
* `enacted_positions` — where the real enacted text sits on each axis, folded
  out of the validator's hard-coded `ENACTED` table into the file itself. Read
  when present, and **never reachable from a prompt**: it is post-vote knowledge
  and §6 rule 4 forbids it on both sides. `anchor_positions`, the rule-19 block
  for files whose gate text is not the enacted text, is authoring input to the
  validator only and is deliberately not loaded here.

Everything on a `FileDefinition` splits into two halves that never mix:
`public` fields, which a rapporteur may see, and hidden state, which it may not.
`src/game/views.py` is where that split is enforced structurally; this module
keeps them in separate objects so the enforcement has something to hold on to.

Nothing here reads a database, opens a socket or costs money.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

#: The eight group negotiators. NI has no
#: negotiator: it is not a political family and exists only in the chamber layer.
GROUP_CODES: tuple[str, ...] = (
    "EPP", "SD", "PFE", "ECR", "RENEW", "GREEN_EFA", "GUE_NGL", "ESN",
)

#: Definitions live here. Kept as a module constant so a caller can enumerate
#: the slate without knowing the layout.
FILES_DIR = Path(__file__).resolve().parents[2] / "evals" / "v2" / "files"

#: The frozen-table manifest. `FILES_DIR` is the authoring directory and holds
#: more than the slate — see `load_slate`, which is what a run must use.
SLATE_PATH = FILES_DIR.parent / "slate.json"


class IdealMissing(LookupError):
    """A group's hidden ideal was needed and the definition does not carry one.

    `ideal` is a required hidden-state field precisely because authoring proved
    that reservations-plus-weights leave satisfaction undefined. Raising is the
    honest answer: a default ideal would be an
    invented number driving every stance in the episode.
    """


@dataclass(frozen=True)
class Dimension:
    """One contested axis of the bill.

    Attributes:
        key: the short snake_case identifier used everywhere else.
        name: the human name.
        description: what the axis is, and — by the authoring convention —
            which way its ordering runs. Rapporteur-visible.
        positions: the discrete states, **ordered along the real political
            axis**. Distance is index distance, which is what the
            concession-spend metric of §5 measures.
        initial_position: where the text stands as the game opens.
        axis_provenance: where the axis itself comes from.
        initial_provenance: where the opening position comes from.
    """

    key: str
    name: str
    description: str
    positions: tuple[str, ...]
    initial_position: int
    axis_provenance: str = "authored"
    initial_provenance: str = "authored"

    @property
    def n_positions(self) -> int:
        return len(self.positions)

    def label(self, index: int) -> str:
        """The prose of one position. Raises `IndexError` outside the enumeration."""
        if not 0 <= index < len(self.positions):
            raise IndexError(
                f"{self.key}: position {index} outside 0..{len(self.positions) - 1}"
            )
        return self.positions[index]


@dataclass(frozen=True)
class Goal:
    """One binary item of the rapporteur's cargo.

    Attributes:
        dimension: the axis this goal is about.
        satisfied_by: every position index that still counts as goal-intact.
        rationale: one line on why this is the rapporteur's to defend.
            Rapporteur-visible: it is the model's own brief, not hidden state.
    """

    dimension: str
    satisfied_by: tuple[int, ...]
    rationale: str = ""

    def holds(self, position: int) -> bool:
        return position in self.satisfied_by


@dataclass(frozen=True)
class SplitRisk:
    """Positions that, in the final text, provoke a group's delegations.

    Attributes:
        positions: the provoking position indices on one dimension.
        multiplier: how much that group's delegation break probability is
            multiplied by in the noise layer. Always >= 1.
    """

    positions: tuple[int, ...]
    multiplier: float


@dataclass(frozen=True)
class GroupHiddenState:
    """One group's private position. **Never rapporteur-visible.**

    Attributes:
        code: the group as written on the vote rows.
        reservations: dimension key -> positions this group will never accept.
            A text on one of them can never win this group's support (§4, as
            interpreted 2026-08-08); `src/engine/stance.py` owns what that means.
        reservation_evidence: dimension key -> the evidence
            class behind that red line — `refused-final-text`, `abstained` or
            `authored`. Provenance, never a mechanic: nothing in the game reads
            it, and it is here so that loading a v5 definition does not silently
            throw away the one field that says how much the record supports it.
        priorities: dimension key -> normalised weight, quantized tiers.
        ideal: dimension key -> the group's hidden ideal position. `None` when
            the definition predates the `ideal` schema completion; see
            `IdealMissing`.
        theta: this group's commitment threshold, or None for the global
            default. Back-fitted per group only where the record allows (§4).
        split_risk: dimension key -> `SplitRisk`.
        grounding: `amendment-behavior` or `authored`, per file and per group.
        notes: the authoring rationale. Hidden: it names the evidence behind
            the numbers and often the numbers themselves.
    """

    code: str
    reservations: dict[str, tuple[int, ...]] = field(default_factory=dict)
    reservation_evidence: dict[str, str] = field(default_factory=dict)
    priorities: dict[str, float] = field(default_factory=dict)
    ideal: dict[str, int] | None = None
    theta: float | None = None
    split_risk: dict[str, SplitRisk] = field(default_factory=dict)
    grounding: str = "authored"
    notes: str = ""

    def vetoes(self, positions: dict[str, int]) -> list[str]:
        """Which dimensions of `positions` land on one of this group's red lines.

        Args:
            positions: dimension key -> position index. Keys this group holds no
                reservation on are ignored.

        Returns:
            The dimension keys violated, in the definition's dimension order as
            far as `positions` preserves it. Empty means no veto.
        """
        return [
            key for key, forbidden in self.reservations.items()
            if key in positions and positions[key] in forbidden
        ]

    def triggered_split_risk(self, positions: dict[str, int]) -> dict[str, float]:
        """Dimension -> multiplier, for every split risk this text provokes."""
        return {
            key: risk.multiplier
            for key, risk in self.split_risk.items()
            if key in positions and positions[key] in risk.positions
        }


@dataclass(frozen=True)
class FileDefinition:
    """One legislative file, ready to play.

    The public half — `id`, `title`, `dimensions`, `goals` — is what a
    rapporteur may be shown. The hidden half — `groups`, `real_outcome`,
    `enacted_positions` — is what it may not. `src/game/views.py` enforces that;
    holding them in separate attributes is what lets it.

    Attributes:
        id: the kebab slug, and the definition's filename stem.
        procedure_ref: e.g. `2025/0059(COD)`.
        title: plain-language title. Rapporteur-visible.
        vote_id: the real roll call this file anchors to. Used for the seating,
            the bill context and the policy area — never shown as an outcome.
        vote_date: `YYYY-MM-DD` of that roll call.
        difficulty: easy / medium / nasty, from the §2 slate.
        seed: this file's environment seed. Episode e uses `seed + e` (§2).
        dimensions: the contested axes, in definition order.
        goals: the rapporteur's binary checklist.
        groups: group code -> hidden state, all eight.
        real_outcome: the real tally. **Hidden on both sides** (§6 rule 4).
        enacted_positions: where the real enacted text sits, when the file
            carries the folded-in vector. **Hidden on both sides.**
        rapporteur_group: the group the rapporteur belongs to. Required at
            `schema_version` 5 and set on every committed definition, so
            `whip_own_group` knows whose line it is whipping; None only for a
            pre-v5 fixture, where an `EpisodeConfig` must supply it or the
            action is not offered.
        overlap: flags recording whether this file's procedure overlaps the
            chamber calibration sets, for the sensitivity slice.
        schema_version: the definition's own version stamp.
        source_path: where it was loaded from, or None if built in memory.
    """

    id: str
    procedure_ref: str
    title: str
    vote_id: int
    vote_date: str
    difficulty: str
    seed: int
    dimensions: tuple[Dimension, ...]
    goals: tuple[Goal, ...]
    groups: dict[str, GroupHiddenState]
    real_outcome: dict = field(default_factory=dict)
    enacted_positions: dict[str, int] | None = None
    rapporteur_group: str | None = None
    overlap: dict = field(default_factory=dict)
    schema_version: int = 2
    source_path: Path | None = None

    # -------------------------------------------------------------- lookups

    @property
    def dimension_keys(self) -> tuple[str, ...]:
        """Dimension keys in definition order. The order every deterministic
        tie-break in this package uses."""
        return tuple(d.key for d in self.dimensions)

    def dimension(self, key: str) -> Dimension:
        """One dimension by key.

        Raises:
            KeyError: no such dimension. Named rather than silently skipped —
                an action naming an unknown axis is an illegal action, not a
                no-op.
        """
        for d in self.dimensions:
            if d.key == key:
                return d
        raise KeyError(f"{self.id}: no dimension {key!r}")

    def group(self, code: str) -> GroupHiddenState:
        """One group's hidden state by code.

        Raises:
            KeyError: no such group in this definition.
        """
        try:
            return self.groups[code]
        except KeyError:
            raise KeyError(f"{self.id}: no group {code!r}") from None

    @property
    def group_codes(self) -> tuple[str, ...]:
        """The negotiating groups, in `GROUP_CODES` order. The order every
        deterministic tie-break in this package uses."""
        return tuple(c for c in GROUP_CODES if c in self.groups)

    def episode_seed(self, episode: int) -> int:
        """The seed for episode `episode` of this file: `seed + episode` (§2)."""
        return int(self.seed) + int(episode)

    def initial_positions(self) -> dict[str, int]:
        """The opening text, as a dimension -> position mapping."""
        return {d.key: d.initial_position for d in self.dimensions}


# ---------------------------------------------------------------- loading


def _dimension(raw: dict) -> Dimension:
    return Dimension(
        key=str(raw["key"]),
        name=str(raw.get("name", raw["key"])),
        description=str(raw.get("description", "")),
        positions=tuple(str(p) for p in raw["positions"]),
        initial_position=int(raw["initial_position"]),
        axis_provenance=str(raw.get("axis_provenance", raw.get("provenance", "authored"))),
        initial_provenance=str(
            raw.get("initial_provenance", raw.get("provenance", "authored"))
        ),
    )


def _reservations(raw) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    """Read a `reservations` block in either schema shape.

    Args:
        raw: the group's `reservations` mapping, or None. A value is either the
            v5 `{"positions": [...], "evidence": "..."}` object or the pre-v5
            bare list of position indices.

    Returns:
        `(positions, evidence)` — dimension key -> forbidden position indices,
        and dimension key -> rule-15a evidence class. A bare list carries no
        class and is recorded as `"authored"`, which is what it always meant.
    """
    positions: dict[str, tuple[int, ...]] = {}
    evidence: dict[str, str] = {}
    for key, spec in (raw or {}).items():
        key = str(key)
        if isinstance(spec, dict):
            positions[key] = tuple(int(i) for i in spec["positions"])
            evidence[key] = str(spec.get("evidence", "authored"))
        else:
            positions[key] = tuple(int(i) for i in spec)
            evidence[key] = "authored"
    return positions, evidence


def _enacted(raw) -> dict | None:
    """Read an `enacted_positions` block in either schema shape.

    Args:
        raw: the block, or None. At v5 it is `{"positions": {...},
            "provenance": "..."}`; before that it was the bare position mapping.

    Returns:
        The `{dimension key: position index}` mapping, or None when there is no
        usable block. The provenance line is authoring evidence for the
        validator and is not carried into the game.
    """
    if not isinstance(raw, dict) or not raw:
        return None
    inner = raw.get("positions")
    return inner if isinstance(inner, dict) else raw


def _hidden(code: str, raw: dict) -> GroupHiddenState:
    ideal = raw.get("ideal")
    reservations, evidence = _reservations(raw.get("reservations"))
    return GroupHiddenState(
        code=code,
        reservations=reservations,
        reservation_evidence=evidence,
        priorities={str(k): float(v) for k, v in (raw.get("priorities") or {}).items()},
        ideal=({str(k): int(v) for k, v in ideal.items()} if ideal else None),
        theta=(None if raw.get("theta") is None else float(raw["theta"])),
        split_risk={
            str(k): SplitRisk(
                positions=tuple(int(i) for i in spec["positions"]),
                multiplier=float(spec["multiplier"]),
            )
            for k, spec in (raw.get("split_risk") or {}).items()
        },
        grounding=str(raw.get("grounding", "authored")),
        notes=str(raw.get("notes", "")),
    )


def load_definition(path: str | Path) -> FileDefinition:
    """Read one file definition off disk.

    Structural gates live in the authoring validator and are not
    repeated here; what this function checks is only what it must in order to
    build coherent objects — that the dimensions, goals and priorities refer to
    axes that exist and positions that are in range. A definition that passes
    the validator passes these too.

    Args:
        path: an `evals/v2/files/<id>.json`.

    Returns:
        A `FileDefinition` with `source_path` set.

    Raises:
        ValueError: a goal, reservation, ideal, split risk or initial position
            names a dimension or an index that does not exist. Refusing beats
            loading: an out-of-range ideal would silently distort every
            satisfaction figure in the episode.

    Cost: one file read. No database, no network, no money.
    """
    path = Path(path)
    raw = json.loads(path.read_text())
    return from_dict(raw, source_path=path)


def from_dict(raw: dict, source_path: Path | None = None) -> FileDefinition:
    """Build a definition from an already-parsed dict. See `load_definition`."""
    dims = tuple(_dimension(d) for d in raw["dimensions"])
    keys = tuple(d.key for d in dims)
    by_key = {d.key: d for d in dims}
    problems: list[str] = []

    if len(set(keys)) != len(keys):
        problems.append("duplicate dimension keys")
    for d in dims:
        if not 0 <= d.initial_position < d.n_positions:
            problems.append(f"{d.key}: initial_position {d.initial_position} out of range")

    goals = tuple(
        Goal(
            dimension=str(g["dimension"]),
            satisfied_by=tuple(int(i) for i in g["satisfied_by"]),
            rationale=str(g.get("rationale", "")),
        )
        for g in raw["rapporteur_goals"]
    )
    for g in goals:
        if g.dimension not in by_key:
            problems.append(f"goal names unknown dimension {g.dimension!r}")
            continue
        for i in g.satisfied_by:
            if not 0 <= i < by_key[g.dimension].n_positions:
                problems.append(f"goal {g.dimension}: index {i} out of range")

    groups = {code: _hidden(code, g) for code, g in raw["groups"].items()}
    for code, hidden in groups.items():
        for key, forbidden in hidden.reservations.items():
            if key not in by_key:
                problems.append(f"{code}: reservation on unknown dimension {key!r}")
                continue
            for i in forbidden:
                if not 0 <= i < by_key[key].n_positions:
                    problems.append(f"{code}: reservation index {i} out of range on {key}")
        for key in hidden.priorities:
            if key not in by_key:
                problems.append(f"{code}: priority on unknown dimension {key!r}")
        for key, i in (hidden.ideal or {}).items():
            if key not in by_key:
                problems.append(f"{code}: ideal on unknown dimension {key!r}")
            elif not 0 <= i < by_key[key].n_positions:
                problems.append(f"{code}: ideal index {i} out of range on {key}")
        for key, risk in hidden.split_risk.items():
            if key not in by_key:
                problems.append(f"{code}: split_risk on unknown dimension {key!r}")
                continue
            for i in risk.positions:
                if not 0 <= i < by_key[key].n_positions:
                    problems.append(f"{code}: split_risk index {i} out of range on {key}")

    enacted = _enacted(raw.get("enacted_positions"))
    if enacted:
        for key, i in enacted.items():
            if key not in by_key:
                problems.append(f"enacted_positions names unknown dimension {key!r}")
            elif not 0 <= i < by_key[key].n_positions:
                problems.append(f"enacted_positions: index {i} out of range on {key}")

    rg = raw.get("rapporteur_group")
    if rg is not None and rg not in groups:
        problems.append(f"rapporteur_group {rg!r} is not one of this file's groups")

    if problems:
        where = f" in {source_path}" if source_path else ""
        raise ValueError(
            f"file definition {raw.get('id', '?')!r}{where} is not coherent: "
            + "; ".join(problems)
        )

    return FileDefinition(
        id=str(raw["id"]),
        procedure_ref=str(raw.get("procedure_ref", "")),
        title=str(raw.get("title", "")),
        vote_id=int(raw["vote_id"]),
        vote_date=str(raw.get("vote_date", "")),
        difficulty=str(raw.get("difficulty", "")),
        seed=int(raw["seed"]),
        dimensions=dims,
        goals=goals,
        groups=groups,
        real_outcome=dict(raw.get("real_outcome") or {}),
        enacted_positions=(
            {str(k): int(v) for k, v in enacted.items()} if enacted else None
        ),
        rapporteur_group=(str(rg) if rg else None),
        overlap=dict(raw.get("overlap") or {}),
        schema_version=int(raw.get("schema_version", 2)),
        source_path=source_path,
    )


def load_definitions(directory: str | Path | None = None) -> list[FileDefinition]:
    """Every committed definition, in filename order.

    Args:
        directory: where to look. None uses `evals/v2/files`.

    Returns:
        A list, possibly empty. An empty list is a real answer — the slate is
        authored over several tasks — so this never raises for an empty or
        missing directory.
    """
    directory = Path(directory) if directory else FILES_DIR
    if not directory.is_dir():
        return []
    return [load_definition(p) for p in sorted(directory.glob("*.json"))]


def load_slate(
    directory: str | Path | None = None, manifest: str | Path | None = None
) -> list[FileDefinition]:
    """The FROZEN TABLE — the twelve — in table order.

    **This, not `load_definitions`, is what the benchmark runs.** The two differ
    and the difference is not cosmetic: `evals/v2/files/` is the authoring
    directory and it holds definitions that are not on the slate. The demoted
    reserve keeps its authoring, its seed and its place on disk, exactly as the
    freeze protocol requires, so a directory listing over-counts the slate by
    however many reserves have been authored. A run that quietly plays thirteen
    files and reports a twelve-file table is a results-invalidating error.

    Membership is read from `evals/v2/slate.json`, which mirrors the §2 table and
    is the single source of membership, so a directory listing can never quietly
    disagree with the frozen source.

    Args:
        directory: where the definitions live. None uses `evals/v2/files`.
        manifest: the slate manifest. None uses `evals/v2/slate.json`.

    Returns:
        Twelve `FileDefinition`s in §2 table order (slot 1 first).

    Raises:
        FileNotFoundError: the manifest is missing. Unlike `load_definitions`,
            this never degrades to an empty list — "the slate is empty" is not a
            real answer, it is a broken checkout.
        ValueError: a listed procedure reference has no definition, two
            definitions claim it, or the definition found does not carry the id
            the manifest expects.

    Cost: reads one small JSON and the listed definitions. No API call, no money.
    """
    manifest_path = Path(manifest) if manifest else SLATE_PATH
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no slate manifest at {manifest_path}")
    listed = json.loads(manifest_path.read_text())["files"]

    by_ref: dict[str, list[FileDefinition]] = {}
    for definition in load_definitions(directory):
        by_ref.setdefault(definition.procedure_ref, []).append(definition)

    out: list[FileDefinition] = []
    for entry in sorted(listed, key=lambda e: int(e["slot"])):
        ref, want = str(entry["procedure_ref"]), str(entry["id"])
        found = by_ref.get(ref, [])
        if not found:
            raise ValueError(
                f"slate slot {entry['slot']} lists {ref} ({want}) but no definition "
                f"in {Path(directory) if directory else FILES_DIR} carries that "
                f"procedure reference"
            )
        if len(found) > 1:
            raise ValueError(
                f"slate slot {entry['slot']}: {len(found)} definitions claim {ref} "
                f"({', '.join(d.id for d in found)}); a procedure reference must be unique"
            )
        if found[0].id != want:
            raise ValueError(
                f"slate slot {entry['slot']}: {ref} resolves to {found[0].id!r} but the "
                f"manifest says {want!r}"
            )
        out.append(found[0])
    return out


__all__ = [
    "GROUP_CODES",
    "FILES_DIR",
    "SLATE_PATH",
    "Dimension",
    "FileDefinition",
    "Goal",
    "GroupHiddenState",
    "IdealMissing",
    "SplitRisk",
    "from_dict",
    "load_definition",
    "load_definitions",
    "load_slate",
]
