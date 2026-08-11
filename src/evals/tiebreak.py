"""One implementation of the FOR > AGAINST > ABSTENTION tie-break, shared.

A majority position is only well defined once you say what happens on a tie, and
this project settled that in `metrics.group_majorities`: ties go FOR, then
AGAINST, then ABSTENTION, matching the EP's own convention for reporting a vote.
Three other places needed the same rule over different key columns and each had
grown its own copy. Four implementations of one rule is four chances for the
baselines, the profiles and the scorer to disagree about who won a tied vote.

`group_majorities` stays the canonical implementation and is not touched. This
module reshapes an arbitrary key list into the `(vote_id, group_code)` pair that
function expects, calls it, and maps the answer back. The tie-break itself is
never re-written here — that is the whole point.

Pure functions over frames: no I/O, no database, no model.
"""

from __future__ import annotations

import pandas as pd

from .metrics import group_majorities


def modal_position(
    df: pd.DataFrame,
    keys: list[str],
    position_col: str = "position",
    out_col: str = "position",
) -> pd.DataFrame:
    """Most common position per key tuple, ties broken FOR > AGAINST > ABSTENTION.

    Args:
        df: a long-format frame carrying `keys` and `position_col`.
        keys: the columns to group by. Any number of them, any names.
        position_col: the column holding the position.
        out_col: what to call the answer column in the result.

    Returns:
        One row per key tuple, columns `keys + [out_col]`, sorted by `keys`.
        Rows with a missing value in any key are dropped, which is what
        `DataFrame.groupby` does by default and what the four hand-written
        versions of this did.

    How it delegates: the key tuples are factorised into integer codes, those
    codes are handed to `group_majorities` as if they were vote ids under a
    single group, and the winning position is mapped back onto the original key
    values. Sorting within each key tuple is by count descending then position
    rank ascending in both, so the winner is the same one `group_majorities`
    would pick.
    """
    work = df[keys + [position_col]].dropna(subset=keys)
    if work.empty:
        return pd.DataFrame(columns=keys + [out_col])

    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(work[keys]))
    best = group_majorities(pd.DataFrame({
        "vote_id": codes,
        "group_code": 0,
        "position": work[position_col].to_numpy(),
    }))

    out = uniques.take(best["vote_id"].to_numpy()).to_frame(index=False)
    out.columns = keys
    out[out_col] = best["group_majority"].to_numpy()
    return out.sort_values(keys, ignore_index=True)


def modal_position_of(positions: pd.Series) -> str:
    """The most common position in a flat series, same tie-break.

    Args:
        positions: a series of position strings.

    Returns:
        The winning position.

    Raises:
        IndexError: the series is empty.
    """
    frame = pd.DataFrame({"_all": 0, "position": positions.to_numpy()})
    return str(modal_position(frame, ["_all"])["position"].iloc[0])
