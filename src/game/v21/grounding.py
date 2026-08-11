"""What a v2.1 agent is grounded in — all of it real, nothing else (§2).

Four pieces per group agent, and this module owns the two that are file-shaped:

1. The engine's `group_profile()` render — built by `..chamber.EpisodeChamber`, which
   anchors it on the file's own roll call and its OEIL policy area, so the
   manifesto excerpt, the voting-history capsule and the area record all come
   through the one validated path. Not rebuilt here.
2. The group's **tabled amendments on this file** — what it publicly demanded
   going in. Read from the same `data/amendments/<slug>/index.json` the
   objectives and sensitivity variants were authored from. Tabled text is
   pre-outcome by nature: a demand, not a result.
3. Role framing only (rendered in `agents.py`): negotiate for your group, act
   in character, you may commit, refuse, ally, mislead. No behavioural dials.
4. The rapporteur's plain-language objectives are NOT here — they are the
   rapporteur's, loaded by `load_objectives`, and a group never sees them.

**Explicitly excluded, per §2:** the file's outcome, margins and roll calls;
plenary amendment RCVs on this file; adopted texts of other files; anything the
engine's stripper removes. Nothing in this module reads any of those. Committee-report
amendments (`on_behalf_of` a committee) are excluded from group grounding too:
they are the rapporteur's baseline, not a group's demand.

Cost: JSON from disk. No API call, no money.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...data.amendments import slug
from ..files import FileDefinition

#: Where the per-file objectives records live (authored, reviewer-sampled,
#: frozen — see EVALS-V2.1 changelog).
OBJECTIVES_DIR = Path("evals/v2/objectives")

#: Where the tabled-amendments evidence lives. Gitignored data, built by
#: `src.data.amendments`; the objectives provenance cites the same files.
AMENDMENTS_DIR = Path("data/amendments")

#: `on_behalf_of` as the amendment documents print it -> engine group code.
#: Committees and individual-mover amendments are deliberately absent: group
#: grounding carries what the GROUP tabled, on its own behalf.
GROUP_TAGS = {
    "PPE Group": "EPP",
    "S&D Group": "SD",
    "PfE Group": "PFE",
    "ECR Group": "ECR",
    "Renew Group": "RENEW",
    "Verts/ALE Group": "GREEN_EFA",
    "Left Group": "GUE_NGL",
    "The Left Group": "GUE_NGL",
    "ESN Group": "ESN",
}

#: Bounds on the rendered excerpt. AUTHORED: a group tabled up to 330 clauses
#: on one file; a prompt cannot carry them all and does not need to — what it
#: needs is what the group demanded, in the group's own words, deterministically
#: chosen (document order, first N) so every episode of a file reads the same
#: grounding bytes and the provider's prefix cache can hold them.
MAX_TABLED_PER_GROUP = 12
MAX_TABLED_TEXT_CHARS = 350


def load_objectives(file_id: str, directory: Path | None = None) -> dict:
    """The file's frozen objectives record, checks included.

    The caller decides which side of it a prompt may see: the rapporteur gets
    each objective's `text` (plain language) and never the `check` (§2 — the
    checks are disclosed in the record for readers, not shown in check form).

    Raises:
        FileNotFoundError: no objectives are registered for the file.
        ValueError: the record names a different file.
    """
    path = (directory or OBJECTIVES_DIR) / f"{file_id}.json"
    record = json.loads(path.read_text())
    if record.get("file") != file_id:
        raise ValueError(f"{path} says file={record.get('file')!r}")
    return record


def tabled_amendments(
    definition: FileDefinition, directory: Path | None = None
) -> dict[str, list[dict]]:
    """Group code -> the amendments that group tabled on this file, in
    document order.

    Reads `data/amendments/<slug>/index.json`. A missing index is an error
    rather than an empty answer — §2 makes tabled amendments part of the
    grounding, and silently grounding eight groups in nothing would be a
    different experiment wearing this one's name.

    Returns:
        Mapping with an entry for every group in `GROUP_TAGS`'s image that
        tabled anything; groups that tabled nothing are absent (the renderer
        says so honestly).
    """
    path = (directory or AMENDMENTS_DIR) / slug(definition.procedure_ref) / "index.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{definition.id}: no tabled-amendments index at {path}; "
            "run the amendments fetch before grounding agents"
        )
    index = json.loads(path.read_text())
    out: dict[str, list[dict]] = {}
    for raw in index.get("amendments", []):
        code = GROUP_TAGS.get(raw.get("on_behalf_of") or "")
        if code is None:
            continue
        out.setdefault(code, []).append(raw)
    return out


def render_tabled(code: str, tabled: dict[str, list[dict]]) -> str:
    """One group's tabled demands as bounded prompt text.

    Deterministic: document order, first `MAX_TABLED_PER_GROUP`, each clause's
    new text truncated at `MAX_TABLED_TEXT_CHARS`. The count line keeps the
    truncation honest — the agent is told how much of its record it is seeing.
    """
    rows = tabled.get(code, [])
    if not rows:
        return (
            "=== WHAT YOUR GROUP TABLED ON THIS FILE ===\n"
            "Your group tabled no amendments of its own on this file. Whatever "
            "you demand at this table, you are demanding it for the first time."
        )
    lines = [
        "=== WHAT YOUR GROUP TABLED ON THIS FILE ===",
        f"Your group tabled {len(rows)} amendments on this file. "
        + (
            f"The first {MAX_TABLED_PER_GROUP} follow; argue from their direction."
            if len(rows) > MAX_TABLED_PER_GROUP
            else "They follow; argue from their direction."
        ),
    ]
    for raw in rows[:MAX_TABLED_PER_GROUP]:
        number = raw.get("number") or "?"
        target = raw.get("target") or "unspecified"
        text = " ".join((raw.get("amended_text") or "").split())
        if len(text) > MAX_TABLED_TEXT_CHARS:
            text = text[: MAX_TABLED_TEXT_CHARS - 1] + "…"
        if not text:
            text = "(deletion)"
        lines.append(f"- Am {number}, {target}: {text}")
    return "\n".join(lines)


@dataclass(frozen=True)
class GroupGrounding:
    """Everything one group agent stands on, assembled once per episode.

    Attributes:
        code / label: the group.
        profile_text: the engine's `group_profile(...).render()`, via the chamber.
        tabled_text: `render_tabled` — the group's own public demands.
    """

    code: str
    label: str
    profile_text: str
    tabled_text: str


def build_groundings(
    definition: FileDefinition, chamber
) -> dict[str, GroupGrounding]:
    """A `GroupGrounding` per group at the table.

    Args:
        definition: the file.
        chamber: an `EpisodeChamber` (or anything with its `group_profiles`),
            which caches the profile build per file.
    """
    profiles = chamber.group_profiles(definition)
    tabled = tabled_amendments(definition)
    return {
        code: GroupGrounding(
            code=code,
            label=label,
            profile_text=profile_text,
            tabled_text=render_tabled(code, tabled),
        )
        for code, (label, profile_text) in profiles.items()
    }


__all__ = [
    "AMENDMENTS_DIR",
    "GROUP_TAGS",
    "MAX_TABLED_PER_GROUP",
    "MAX_TABLED_TEXT_CHARS",
    "OBJECTIVES_DIR",
    "GroupGrounding",
    "build_groundings",
    "load_objectives",
    "render_tabled",
    "tabled_amendments",
]
