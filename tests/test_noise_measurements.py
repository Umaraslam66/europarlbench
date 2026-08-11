"""Every measured constant in `src.engine.noise` must reproduce from the database.

This file exists because one of them did not. `DEFECT_SPLIT` was measured on a
six-vote slice of term 10 rather than on the pool its own docstring named, and the
error survived review for the same reason it was made: nothing in the repo could
re-run the measurement. A constant that is typed in once and never recomputed is a
constant nobody can check.

`src/evals/noise_measurements.py` re-derives all of them from the pool, and this is
the suite running it. Offline: the database only, no API call, no money.
"""

from __future__ import annotations

import pytest

from src.engine.noise import DEFECT_SPLIT, MEASURED
from src.evals.common import POSITIONS
from src.evals.noise_measurements import compare, derive


@pytest.fixture(scope="module")
def derived():
    """One derivation for the module — it reads ~1.1m rows."""
    from tests.conftest import skip_without_db

    skip_without_db()
    from src.agents.profile import ProfileStore
    from src.evals.select_sets import read_set

    store = ProfileStore(
        exclude_vote_ids={int(r["vote_id"]) for r in read_set("dev")}, manifesto_chars=0
    )
    try:
        yield derive(store)
    finally:
        store.close()


def test_every_committed_constant_reproduces(derived):
    drifted = [
        f"{name}: committed {committed:.4f}, derived {got:.4f}"
        for name, committed, got, ok in compare(derived)
        if not ok
    ]
    assert drifted == [], "\n".join(drifted)


def test_the_pool_is_the_one_the_docstrings_name(derived):
    """1,088,763 cast votes over 1,814 votes, NI dropped, dev votes removed."""
    assert derived["pool_rows"] == MEASURED.pool_rows == 1_088_763
    assert derived["pool_votes"] == MEASURED.pool_votes == 1_814


def test_the_defect_split_denominators_are_the_whole_pool_not_a_slice(derived):
    """The bug that made this file necessary: a six-vote slice, not the pool.

    The wrong constant was measured over 3,777 rows of term 10. The right one is
    measured over 92,111 off-line member-votes, and every line of the split has a
    five-figure denominator — including ABSTENTION, which an earlier docstring
    claimed did not occur as a group majority at all.
    """
    assert derived["off_rows"] == 92_111
    for line in POSITIONS:
        assert derived["defect_split_n"][line] > 10_000, line


def test_a_group_line_of_abstention_does_occur(derived):
    """850 of 12,765 cells. The old 'no such cell exists' note was simply wrong."""
    assert derived["defect_split_n"]["ABSTENTION"] == 14_962
    assert derived["cells"] == 12_765


def test_defections_lean_away_from_the_poles_not_towards_them(derived):
    """The direction the wrong constant had backwards, asserted as a fact.

    A group voting FOR loses more people to abstention than to outright
    opposition. The committed constant must have that the right way round.
    """
    assert derived["defect_split"]["FOR"]["ABSTENTION"] > derived["defect_split"]["FOR"]["AGAINST"]
    assert DEFECT_SPLIT["FOR"]["ABSTENTION"] > DEFECT_SPLIT["FOR"]["AGAINST"]


def test_every_split_is_close_to_even(derived):
    """No line loses people overwhelmingly one way; the largest lean is ~1.4pp."""
    for line in POSITIONS:
        for share in derived["defect_split"][line].values():
            assert 0.45 < share < 0.55, (line, share)
