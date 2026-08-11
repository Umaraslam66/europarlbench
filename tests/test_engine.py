"""Tests for `src.engine` — the chamber engine as a library.

Offline throughout: no API call, no network, no money. The config tests do not
touch the database either. The `group_profile` tests do — they exist to prove
the group-level builder and the member-level one agree about the same history,
which cannot be checked without the real pool.

This file covers the seams: that the config is frozen, that every exported name
resolves, and that the group-level builder and the member-level one agree.
"""

from __future__ import annotations

import argparse
import dataclasses

import pytest

from src.agents.profile import ProfileStore
from src.agents.context import primary_area


def vote_rows(conn, vote_id: int) -> list[dict]:
    """Every member_votes row for a vote: the full chamber as seated that day."""
    return [
        dict(r)
        for r in conn.execute(
            "SELECT member_id, position, country_code, group_code FROM member_votes "
            "WHERE vote_id = ? ORDER BY member_id",
            (vote_id,),
        )
    ]
from src.engine import EngineConfig
from src.engine.profiles import group_profile





def test_from_args_fills_gaps_from_the_defaults():
    """A partial stand-in still yields a complete config."""
    config = EngineConfig.from_args(argparse.Namespace(set="pilot", concurrency=3))
    assert config.set == "pilot"
    assert config.concurrency == 3
    assert config.prime_cache is EngineConfig(set="pilot").prime_cache


def test_config_is_frozen():
    """Variants are made with `replace`, never by mutating a shared object."""
    config = EngineConfig(set="pilot")
    try:
        config.concurrency = 99  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:  # pragma: no cover - only reached if the dataclass stops being frozen
        raise AssertionError("EngineConfig is not frozen")
    assert dataclasses.replace(config, concurrency=99).concurrency == 99


# ---------------------------------------------------------------- group_profile
#
# The claim under test: a group profile built without any member profiles says
# the same things about the group as the member-level path does. If these two
# ever disagree, v2's negotiators are grounded in different history from the
# MEPs they are negotiating on behalf of.


@pytest.fixture(scope="module")
def store():
    """One loaded ProfileStore for the whole module — it reads ~1.1m rows."""
    from tests.conftest import skip_without_db

    skip_without_db()
    from src.evals.select_sets import read_set

    s = ProfileStore(exclude_vote_ids={int(r["vote_id"]) for r in read_set("dev")})
    yield s
    s.close()


@pytest.fixture(scope="module")
def pilot_vote(store):
    """The first pilot vote, with its seating and policy area."""
    from src.evals.select_sets import read_set

    vote_id = int(list(read_set("pilot"))[0]["vote_id"])
    rows = vote_rows(store.conn, vote_id)
    return vote_id, rows, primary_area(store.conn, vote_id)


def _member_level_delegations(store, rows, group_code, area):
    """What the deliberation step does: build every member's profile, then bucket by group."""
    profiles = [
        store.build(
            member_id=int(r["member_id"]),
            group_code=r["group_code"],
            country_code=r["country_code"],
            vote_date="2025-01-01",
            area=area,
        )
        for r in rows
        if r["group_code"] == group_code
    ]
    return store.delegations(profiles, area)


def test_group_profile_matches_the_member_level_delegations(store, pilot_vote):
    """Same delegations, same sizes, same break rates — built two different ways."""
    vote_id, rows, area = pilot_vote
    for group_code in ("EPP", "SD", "RENEW", "ECR"):
        expected = _member_level_delegations(store, rows, group_code, area)
        got = group_profile(
            group_code, store, vote_id=vote_id, area=area
        ).delegations
        assert [d["party"] for d in expected] == [d.party for d in got], group_code
        assert [d["n_meps"] for d in expected] == [d.n_meps for d in got], group_code
        assert [d["break_rate"] for d in expected] == [d.break_rate for d in got], group_code
        assert [d["history_votes"] for d in expected] == [
            d.history_votes for d in got
        ], group_code
        assert [d["member_ids"] for d in expected] == [d.member_ids for d in got], group_code


def test_group_profile_embeds_the_same_manifesto_text_a_member_gets(store, pilot_vote):
    """The manifesto excerpt is the same builder, so it is the same bytes."""
    vote_id, rows, area = pilot_vote
    row = next(r for r in rows if r["group_code"] == "EPP")
    member = store.build(
        member_id=int(row["member_id"]),
        group_code="EPP",
        country_code=row["country_code"],
        vote_date="2025-01-01",
        area=area,
    )
    group = group_profile("EPP", store, vote_id=vote_id, area=area)
    assert group.manifesto_excerpts == member.manifesto_excerpts
    assert group.manifesto_excerpts, "the EPP has a manifesto; this test proves nothing empty"


def test_group_profile_counts_the_seating_of_the_vote_it_is_given(store, pilot_vote):
    """Membership is as-of a vote, never a 'current group' column."""
    vote_id, rows, area = pilot_vote
    seated = sum(1 for r in rows if r["group_code"] == "EPP")
    group = group_profile("EPP", store, vote_id=vote_id)
    assert group.n_members == seated
    assert sum(d.n_meps for d in group.delegations) == seated
    assert group.vote_id == vote_id


def test_group_profile_renders_without_a_language_model(store, pilot_vote):
    """It is prompt text, built from tables, deterministically."""
    vote_id, _, area = pilot_vote
    text = group_profile("EPP", store, vote_id=vote_id, area=area).render()
    assert "=== WHO YOU ARE ===" in text
    assert "=== NATIONAL DELEGATIONS IN YOUR GROUP ===" in text
    assert "Voting record on final votes up to the end of 2024" in text
    assert text == group_profile("EPP", store, vote_id=vote_id, area=area).render()


def test_non_attached_members_get_no_manifesto_and_no_line(store, pilot_vote):
    """The NI asymmetry is a finding (a recorded finding), not something to paper over."""
    vote_id, _, _ = pilot_vote
    ni = group_profile("NI", store, vote_id=vote_id)
    assert ni.manifesto_excerpts == []
    assert ni.capsule.cohesion is None
    assert "no group line" in ni.render() or "take no group line" in ni.render()


# ---------------------------------------------------------------- the import surface


def _import_probe(statements: str, argv: list[str] | None = None) -> str:
    """Run a snippet in a fresh interpreter with no OpenRouter settings at all."""
    import os
    import subprocess
    import sys

    from src.data.paths import ROOT

    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENROUTER_")}
    env.pop("ASSUMED_TRAINING_CUTOFF", None)
    proc = subprocess.run(
        [sys.executable, "-c", statements] + (argv or []),
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout.strip()


def test_importing_the_engine_needs_no_key_no_network_and_no_cli():
    """`import src.engine` must not parse a command line, open a socket or read data.

    Checked in a subprocess, with every OPENROUTER_* variable stripped, because
    this process has already imported half the repo and would prove nothing.

    The command line handed to that subprocess is deliberate nonsense. If any
    module built and ran a parser at import time it would exit 2 on the unknown
    flags; surviving them is the proof. (`src/evals/cost.py` does carry an
    `import argparse` — it has its own CLI — but the parser is only built inside
    its `main()`, which is exactly the distinction this checks.)
    """
    out = _import_probe(
        "import sys\n"
        "from src.evals import offline\n"
        "offline.block_network()\n"
        "import src.engine\n"
        "from src.engine import EngineConfig, simulate_vote, group_profile\n"
        "assert offline.attempts() == [], offline.attempts()\n"
        "assert 'src.agents.run' not in sys.modules, 'the CLI got pulled in'\n"
        "print('ok')\n",
        argv=["--set", "test", "--definitely-not-a-flag", "--yes"],
    )
    assert out.endswith("ok")


def test_importing_the_engine_opens_no_database_connection():
    """Data is loaded when a function is called, never at import."""
    out = _import_probe(
        "import sqlite3\n"
        "opened = []\n"
        "real = sqlite3.connect\n"
        "sqlite3.connect = lambda *a, **k: opened.append(a) or real(*a, **k)\n"
        "import src.engine  # noqa: F401\n"
        "assert opened == [], opened\n"
        "print('ok')\n"
    )
    assert out.endswith("ok")


def test_every_exported_name_actually_resolves():
    """__all__ is a promise; broken entries fail here rather than at v2's import."""
    import src.engine as engine

    missing = [name for name in engine.__all__ if not hasattr(engine, name)]
    assert missing == [], missing


def test_no_exported_name_shadows_a_submodule():
    """A re-export that shares a submodule's name makes that submodule unreachable.

    `from .profiles import group_profile` binds the function onto the package, so
    a module actually called `group_profile` would be replaced by it and
    `import src.engine.group_profile as m; m.GroupProfile` would raise
    AttributeError. That was a real bug; this keeps it dead.
    """
    import pkgutil

    import src.engine as engine

    submodules = {m.name for m in pkgutil.iter_modules(engine.__path__)}
    collisions = submodules & set(engine.__all__)
    assert collisions == set(), (
        "these submodules are shadowed by a re-exported name of the same spelling: "
        f"{sorted(collisions)}"
    )


def test_every_engine_submodule_is_importable_and_keeps_its_contents():
    """The direct-import path works, not only the package surface."""
    from src.engine import profiles, simulate

    assert profiles.GroupProfile is not None
    assert simulate.VoteSimulation is not None
