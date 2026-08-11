"""Every v2.1 objectives and sensitivity-variants record must pass these gates.

    make validate-v21
    .venv/bin/python -m src.evals.validate_v21 dog-cat-welfare

Structural gates only, sized to the light design (EVALS-V2.1 §2, §5, §6): no
database, no LLM, no money — pure structure and cross-checks over the committed
JSONs.

Per file:

* **objectives** (`evals/v2/objectives/<id>.json`): schema fields, 2-4
  objectives, every check pattern compiles as a case-insensitive regex, the
  check type is known, and the declared rapporteur group matches the frozen
  file definition.
* **variants** (`evals/v2/sensitivity/<id>.json`): the §3 caps (at most 8
  amendments of at most 400 characters), at least 2 variants, every variant
  carries a direction and its provenance list.
* **the cross-check that makes the two mean something**: rendered as a §3
  amendment block, the HARDEN variant must trip ZERO objective checks (it moves
  toward the rapporteur, so every objective survives it) and the CONCEDE
  variant must trip AT LEAST ONE (conceding that costs no objective would make
  objective survival unmeasurable exactly where the gate needs contrast).

A file with definitions but no objectives or no variants record is reported as
missing rather than skipped: the slate freezes only when all twelve pass.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES_DIR = ROOT / "evals" / "v2" / "files"
OBJECTIVES_DIR = ROOT / "evals" / "v2" / "objectives"
VARIANTS_DIR = ROOT / "evals" / "v2" / "sensitivity"
SLATE_PATH = ROOT / "evals" / "v2" / "slate.json"

MAX_AMENDMENTS = 8
MAX_AMENDMENT_CHARS = 400
CHECK_TYPES = {"absent", "present"}


def _block(amendments: list[str]) -> str:
    """The §3 amendment block, exactly as `game.sensitivity.compose_bill`
    renders it (duplicated arithmetic would let the gate and the game drift, so
    keep this in sync with the one renderer — the test suite pins the two)."""
    return "\n".join(
        ["COMPROMISE AMENDMENTS PUT TO THE VOTE:"]
        + [f"{i}. {t.strip()}" for i, t in enumerate(amendments, 1)]
    )


def check_fires(check: dict, block_text: str) -> bool:
    """Whether a single objective check detects its pattern in the block."""
    return any(
        re.search(p, block_text, re.IGNORECASE) for p in check["patterns"]
    )


def objective_survives(objective: dict, amendments: list[str]) -> bool:
    """The §5 objective-survival rule, on one composed amendment package."""
    fired = check_fires(objective["check"], _block(amendments) if amendments else "")
    if objective["check"]["type"] == "absent":
        return not fired
    return fired


def validate_file(file_id: str) -> list[str]:
    """Every problem found for one file. Empty means the file passes."""
    problems: list[str] = []
    definition_path = FILES_DIR / f"{file_id}.json"
    objectives_path = OBJECTIVES_DIR / f"{file_id}.json"
    variants_path = VARIANTS_DIR / f"{file_id}.json"

    definition = json.loads(definition_path.read_text())

    if not objectives_path.is_file():
        problems.append("no objectives record")
    if not variants_path.is_file():
        problems.append("no sensitivity-variants record")
    if problems:
        return problems

    obj = json.loads(objectives_path.read_text())
    var = json.loads(variants_path.read_text())

    for record, path in ((obj, objectives_path), (var, variants_path)):
        if record.get("file") != file_id:
            problems.append(f"{path.name}: file={record.get('file')!r}")
        if not record.get("sources"):
            problems.append(f"{path.name}: no sources listed")

    objectives = obj.get("objectives") or []
    if not 2 <= len(objectives) <= 4:
        problems.append(f"{len(objectives)} objectives; the spec says 2-4")
    if obj.get("rapporteur_group") != definition.get("rapporteur_group"):
        problems.append(
            f"rapporteur_group {obj.get('rapporteur_group')!r} does not match "
            f"the frozen definition's {definition.get('rapporteur_group')!r}"
        )
    for o in objectives:
        oid = o.get("id", "?")
        if not o.get("text"):
            problems.append(f"objective {oid}: no plain-language text")
        check = o.get("check") or {}
        if check.get("type") not in CHECK_TYPES:
            problems.append(f"objective {oid}: check type {check.get('type')!r}")
        patterns = check.get("patterns") or []
        if not patterns:
            problems.append(f"objective {oid}: no patterns")
        for p in patterns:
            try:
                re.compile(p, re.IGNORECASE)
            except re.error as exc:
                problems.append(f"objective {oid}: pattern {p!r} does not compile ({exc})")
        if not o.get("provenance"):
            problems.append(f"objective {oid}: no provenance")

    variants = var.get("variants") or []
    if len(variants) < 2:
        problems.append(f"{len(variants)} variants; §6 wants 2")
    ids = [v.get("id") for v in variants]
    if len(set(ids)) != len(ids):
        problems.append(f"duplicate variant ids: {ids}")
    for v in variants:
        vid = v.get("id", "?")
        amendments = v.get("amendments") or []
        if not amendments:
            problems.append(f"variant {vid}: no amendments")
        if len(amendments) > MAX_AMENDMENTS:
            problems.append(f"variant {vid}: {len(amendments)} amendments (cap {MAX_AMENDMENTS})")
        for i, t in enumerate(amendments, 1):
            if len(t) > MAX_AMENDMENT_CHARS:
                problems.append(
                    f"variant {vid}: amendment {i} is {len(t)} chars (cap {MAX_AMENDMENT_CHARS})"
                )
        if not v.get("direction"):
            problems.append(f"variant {vid}: no direction")
        if not v.get("derived_from"):
            problems.append(f"variant {vid}: no derived_from provenance")

    by_id = {v.get("id"): v for v in variants}
    if problems:
        return problems

    harden = by_id.get("harden")
    concede = by_id.get("concede")
    if harden is None or concede is None:
        problems.append(f"variant ids are {sorted(by_id)}; expected 'concede' and 'harden'")
        return problems

    tripped_by_harden = [
        o["id"] for o in objectives if not objective_survives(o, harden["amendments"])
    ]
    if tripped_by_harden:
        problems.append(
            "the HARDEN variant trips objective checks "
            f"{tripped_by_harden} — a package toward the rapporteur must leave "
            "every objective intact"
        )
    tripped_by_concede = [
        o["id"] for o in objectives if not objective_survives(o, concede["amendments"])
    ]
    if not tripped_by_concede:
        problems.append(
            "the CONCEDE variant trips no objective check — either the "
            "concession clauses or the check patterns miss each other, and "
            "objective survival would be unmeasurable exactly where it needs "
            "contrast"
        )
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        file_ids = list(argv)
    else:
        # The frozen twelve, straight off the slate manifest rows' own ids —
        # never a directory listing, which over-counts by the demoted reserve.
        file_ids = [f["id"] for f in json.loads(SLATE_PATH.read_text())["files"]]
    failures = 0
    for file_id in file_ids:
        problems = validate_file(file_id)
        status = "PASS" if not problems else "FAIL"
        print(f"{file_id:<28} {status}")
        for p in problems:
            print(f"    - {p}")
        failures += bool(problems)
    print(f"\n{len(file_ids) - failures} of {len(file_ids)} pass")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
