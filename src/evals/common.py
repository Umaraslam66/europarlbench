"""Shared constants and small helpers for the eval layer."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..data.paths import DB_PATH, ROOT

# --- frozen design constants -------------------------------------------------

SEED = 42

#: Term 10 of the European Parliament starts with the constitutive sitting.
TERM10_START = "2024-07-16"

#: Everything strictly before this is dev-era (tuning allowed).
DEV_CUTOFF = "2025-01-01"

#: The three classes we predict. DID_NOT_VOTE is excluded from the headline task.
POSITIONS = ("FOR", "AGAINST", "ABSTENTION")

#: The eight real political groups of term 10. NI (non-attached) is deliberately
#: not in this tuple: it is a residual category, not a group with a line.
REAL_GROUPS = ("EPP", "SD", "RENEW", "GREEN_EFA", "ECR", "PFE", "GUE_NGL", "ESN")

#: Every row that appears in a per-group table, NI included.
ALL_GROUPS = REAL_GROUPS + ("NI",)

EVALS_DIR: Path = ROOT / "evals"
RESULTS_DIR: Path = ROOT / "results"


def connect() -> sqlite3.Connection:
    """Read-only. Scoring reads; it must never create a database by opening one."""
    from src.data.paths import connect_readonly

    return connect_readonly()


def procedure_year(procedure_reference: str | None) -> int | None:
    """``2025/0429(COD)`` -> 2025. The year the procedure was opened."""
    if not procedure_reference:
        return None
    head = procedure_reference.strip()[:4]
    return int(head) if head.isdigit() else None
