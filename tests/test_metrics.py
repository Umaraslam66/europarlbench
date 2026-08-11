"""`big_split_cells` reproduces the recorded calibration reference values.

The standing secondary metric existed for a while only as inline runner code,
with the 20% threshold nowhere in the repo. It now lives in the frozen metrics
file, and these tests pin it to the recorded reference values, one per prompt
shape:

    real 26 | single-prompt 33 | deliberation 15 | delegation 21

Offline: the database and the recorded per-member vote CSVs, no API call, no money.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.paths import DATA
from src.evals.common import POSITIONS, connect
from src.evals.metrics import BIG_SPLIT_THRESHOLD, big_split_cells
from src.evals.select_sets import vote_ids

PRED_DIR = DATA / "predictions"

#: The recorded reference values: "big-split cells", 160 (group, vote) cells.
RECORDED = {
    "agent_pilot.csv": ("single-prompt", 33),
    "agent_pilot_delib.csv": ("deliberation", 15),
    "agent_pilot_deleg.csv": ("delegation", 21),
}


@pytest.fixture(scope="module")
def pilot_seats() -> pd.DataFrame:
    """Every seat on the 20 pilot votes, DID_NOT_VOTE rows included.

    Predictions cover every seated member, so this is also what carries
    `group_code` onto a prediction set.
    """
    from tests.conftest import skip_without_db

    skip_without_db()
    vids = vote_ids("pilot")
    conn = connect()
    try:
        return pd.read_sql_query(
            "SELECT vote_id, member_id, position, group_code FROM member_votes "
            f"WHERE vote_id IN ({','.join('?' * len(vids))})",
            conn,
            params=vids,
        )
    finally:
        conn.close()


def test_the_real_pilot_chamber_has_26_big_splits(pilot_seats):
    """Ground truth, over cast votes. The reference every architecture is judged against."""
    assert big_split_cells(pilot_seats) == 26


@pytest.mark.parametrize("filename", sorted(RECORDED))
def test_recorded_prediction_sets_reproduce_their_published_values(
    pilot_seats, filename
):
    path = PRED_DIR / filename
    if not path.exists():  # pragma: no cover - the recorded runs are on this machine
        pytest.skip(f"{path} is not present")
    label, expected = RECORDED[filename]
    predictions = pd.read_csv(path)
    seated = pilot_seats[["vote_id", "member_id", "group_code"]].merge(
        predictions, on=["vote_id", "member_id"], how="inner"
    )
    assert len(seated) == 14368, "the pilot has 14,368 seats; the join lost rows"
    assert big_split_cells(seated, "predicted_position") == expected, label


def test_the_metric_counts_160_cells_on_the_pilot(pilot_seats):
    """20 votes x 8 real groups. NI is excluded, so it is 8 and not 9."""
    cast = pilot_seats[pilot_seats["position"].isin(POSITIONS)]
    cells = cast[cast["group_code"] != "NI"].groupby(["vote_id", "group_code"]).ngroups
    assert cells == 160


def test_a_unanimous_chamber_has_no_big_splits():
    rows = pd.DataFrame({
        "vote_id": [1] * 10,
        "group_code": ["EPP"] * 10,
        "position": ["FOR"] * 10,
    })
    assert big_split_cells(rows) == 0


def test_the_threshold_is_strictly_more_than_twenty_percent():
    """Exactly 20% off the line is not a big split; 21% is."""
    at_threshold = pd.DataFrame({
        "vote_id": [1] * 10,
        "group_code": ["EPP"] * 10,
        "position": ["FOR"] * 8 + ["AGAINST"] * 2,
    })
    over = pd.DataFrame({
        "vote_id": [1] * 10,
        "group_code": ["EPP"] * 10,
        "position": ["FOR"] * 7 + ["AGAINST"] * 3,
    })
    assert BIG_SPLIT_THRESHOLD == 0.20
    assert big_split_cells(at_threshold) == 0
    assert big_split_cells(over) == 1


def test_non_attached_members_are_excluded():
    """NI is a residual category, not a group with a line to split from."""
    rows = pd.DataFrame({
        "vote_id": [1] * 10,
        "group_code": ["NI"] * 10,
        "position": ["FOR"] * 5 + ["AGAINST"] * 5,
    })
    assert big_split_cells(rows) == 0


def test_did_not_vote_rows_are_dropped_not_counted_as_dissent():
    """An absent member is not a rebel."""
    rows = pd.DataFrame({
        "vote_id": [1] * 10,
        "group_code": ["EPP"] * 10,
        "position": ["FOR"] * 5 + ["DID_NOT_VOTE"] * 5,
    })
    assert big_split_cells(rows) == 0


def test_it_works_on_a_prediction_column_too():
    rows = pd.DataFrame({
        "vote_id": [1] * 10,
        "group_code": ["EPP"] * 10,
        "predicted_position": ["FOR"] * 7 + ["ABSTENTION"] * 3,
    })
    assert big_split_cells(rows, "predicted_position") == 1


# ---------------------------------------------------------------- the tie-break
#
# `metrics.group_majorities` is the only implementation of FOR > AGAINST >
# ABSTENTION in the repo. `tiebreak.modal_position` generalises it to any key
# list by delegating to it. These pin that the generalisation did not quietly
# change the rule, by checking it against the hand-written versions it replaced.


def _legacy_mode(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The implementation that used to live in baselines.py and profile.py."""
    counts = df.groupby(keys + ["position"], observed=True).size().rename("n").reset_index()
    counts["r"] = counts["position"].map({p: i for i, p in enumerate(POSITIONS)})
    counts = counts.sort_values(
        keys + ["n", "r"], ascending=[True] * len(keys) + [False, True]
    )
    best = counts.groupby(keys, observed=True).first().reset_index()
    return best[keys + ["position"]]


def _legacy_mode_of(positions: pd.Series) -> str:
    """The implementation that used to live in baselines.py."""
    counts = positions.value_counts()
    return sorted(counts.items(), key=lambda kv: (-kv[1], POSITIONS.index(kv[0])))[0][0]


@pytest.mark.parametrize(
    "keys",
    [["group_code"], ["member_id"], ["group_code", "area"], ["vote_id", "group_code", "party"]],
)
def test_modal_position_matches_what_it_replaced(pilot_seats, keys):
    from src.evals.tiebreak import modal_position

    rows = pilot_seats[pilot_seats["position"].isin(POSITIONS)].copy()
    rows["area"] = (rows["vote_id"] % 4).astype(str)
    rows["party"] = (rows["member_id"] % 11).astype(str)

    expected = _legacy_mode(rows, keys).sort_values(keys, ignore_index=True)
    got = modal_position(rows, keys)
    assert list(got.columns) == keys + ["position"]
    assert got.equals(expected), keys


def test_modal_position_of_matches_what_it_replaced(pilot_seats):
    from src.evals.tiebreak import modal_position_of

    positions = pilot_seats.loc[
        pilot_seats["position"].isin(POSITIONS), "position"
    ]
    assert modal_position_of(positions) == _legacy_mode_of(positions)


def test_ties_go_for_then_against_then_abstention():
    """The rule itself, stated as a test rather than as a comment."""
    from src.evals.tiebreak import modal_position_of

    assert modal_position_of(pd.Series(["FOR", "AGAINST"])) == "FOR"
    assert modal_position_of(pd.Series(["AGAINST", "ABSTENTION"])) == "AGAINST"
    assert modal_position_of(pd.Series(["ABSTENTION", "FOR"])) == "FOR"
    assert modal_position_of(pd.Series(["ABSTENTION", "ABSTENTION", "FOR"])) == "ABSTENTION"


def test_modal_position_drops_rows_with_a_missing_key():
    """Same as groupby's default, which is what the hand-written versions did."""
    from src.evals.tiebreak import modal_position

    rows = pd.DataFrame({
        "area": ["1", "1", None, None],
        "position": ["FOR", "FOR", "AGAINST", "AGAINST"],
    })
    out = modal_position(rows, ["area"])
    assert list(out["area"]) == ["1"]
