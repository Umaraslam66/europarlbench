"""Shared fixtures and the database guard. Stubs only — no network, no cost.

Every test of `src/game` runs against `StubClient`. That is not a convenience:
the negotiation half of the game is eight LLM agents and the chamber half is one
call per seat, so a suite that touched a real model would cost real money every
time anyone ran `make test`. The stub answers deterministically, which also
makes the mechanics assertable — a test can say "the chamber voted the announced
line" and mean it.

It also owns the one database guard the whole suite shares. `data/europarl.db`
is built by `make data` from public sources and is never committed, so on a
clean clone the tests that read it must SKIP — an error there would make
`make test` red for everyone who has not spent an hour building the database.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from src.data.paths import DB_PATH

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "v2"

#: The synthetic definition. NOT a real file; see the warning inside it.
SYNTHETIC_PATH = FIXTURE_DIR / "synthetic-not-a-real-file.json"

#: What a skipped database test says, so every one of them says the same thing.
DB_SKIP_REASON = f"needs {DB_PATH} — run `make data` to build it"


def database_is_built() -> bool:  # pragma: no cover - the database is machine-local
    """Whether `data/europarl.db` is present AND has anything in it.

    Existence alone is not a safe check. `ProfileStore` opens the database with
    a plain `sqlite3.connect(DB_PATH)`, which **creates an empty file** when
    there is none — so the first test to touch the database on a clean clone
    leaves a 0-byte stub behind it. A later run would then see a file, decline
    to skip, and die on `no such table: groups` instead. Asking SQLite what
    tables are actually there is the only check that survives that.
    """
    if not DB_PATH.exists() or DB_PATH.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    return row is not None


#: Decorator for a database test that hangs off no fixture of its own.
needs_db = pytest.mark.skipif(not database_is_built(), reason=DB_SKIP_REASON)


def skip_without_db() -> None:
    """Skip from inside a fixture, so every test depending on it skips as a group.

    Preferred over decorating tests one at a time: the fixture is the thing that
    needs the database, and one guard there cannot drift from the tests it
    covers.
    """
    if not database_is_built():  # pragma: no cover - the database is machine-local
        pytest.skip(DB_SKIP_REASON)

_ANNOUNCED = re.compile(r"has announced:\s*(FOR|AGAINST|ABSTENTION)")


class StubClient:
    """An `OpenRouterClient`-shaped client that answers without a network.

    It answers two kinds of prompt, told apart by what is in them:

    * a **member vote** prompt — recognised by the group-line block the
      deliberative member prompt carries — is answered with that member's own
      group line. A chamber conditioned on announced stances therefore votes
      exactly those stances, which is what lets a test assert the tally.
    * a **negotiator** prompt is answered from `verdicts`, by group code, and
      falls back to `default_verdict`.

    Attributes:
        calls: how many calls were made.
        prompts: every message list it was handed, in order. What the leakage
            canary scans.
    """

    def __init__(self, verdicts: dict[str, str] | None = None, default_verdict: str = "REJECT"):
        self.verdicts = dict(verdicts or {})
        self.default_verdict = default_verdict
        self.calls = 0
        self.prompts: list[list[dict]] = []
        self.usage = _Usage()

    def chat(self, messages, temperature=0.0, max_tokens=400, **extra):
        from src.agents.llm import LLMResponse

        self.calls += 1
        self.usage.calls += 1
        self.prompts.append(list(messages))
        text = "\n".join(m["content"] for m in messages)

        match = _ANNOUNCED.search(text)
        if match:
            return LLMResponse(
                text=json.dumps({"position": match.group(1), "reason": "stub"}),
                from_cache=False, model_used="stub",
            )
        if "WHERE YOUR GROUP STANDS" in text:
            code = self._group_of(text)
            verdict = self.verdicts.get(code, self.default_verdict)
            return LLMResponse(
                text=json.dumps({"verdict": verdict, "say": f"stub answer from {code}"}),
                from_cache=False, model_used="stub",
            )
        return LLMResponse(
            text=json.dumps({"position": "ABSTENTION", "reason": "stub"}),
            from_cache=False, model_used="stub",
        )

    @staticmethod
    def _group_of(text: str) -> str:
        match = re.search(r"=== WHERE YOU STAND \(([A-Z_]+)\) ===", text)
        return match.group(1) if match else ""


class _Usage:
    def __init__(self):
        self.calls = 0
        self.cache_hits = 0
        self.reported_cost = 0.0
        self.errors = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@pytest.fixture
def synthetic():
    """The synthetic file definition, freshly loaded."""
    from src.game import load_definition

    return load_definition(SYNTHETIC_PATH)


@pytest.fixture
def synthetic_raw() -> dict:
    """The synthetic definition as raw JSON, for tests that mutate it."""
    return json.loads(SYNTHETIC_PATH.read_text())


@pytest.fixture
def real_definitions():
    """Every committed definition in `evals/v2/files`. Possibly empty."""
    from src.game import load_definitions

    return load_definitions()


@pytest.fixture
def stub_client():
    return StubClient()
