"""Re-derive every measured constant in `src.engine.noise` from the database.

    python -m src.evals.noise_measurements            # print the table
    python -m src.evals.noise_measurements --check    # exit 1 if a constant drifted
    make noise-measurements

`noise.MEASURED` and `noise.DEFECT_SPLIT` are numbers taken off the history pool and
then typed into a source file. Nothing checked that the typing was right, and a wrong
constant duly got through: the first version of `DEFECT_SPLIT` was measured on a
six-vote slice of term 10 rather than the full pool, and it survived review because
there was no way to re-run the measurement. This module is that way.

**It re-derives rather than re-reads.** It does not call the private tables inside
`ProfileStore._build_history`; it re-runs the pool query and recomputes from the rows,
because a check that reuses the thing it is checking proves less than one that does
not. The only `ProfileStore` methods it uses are `party_of` (the delegation key, which
comes from `mep_details` and not from the pool) and `delegation_break_rate` (which is
the input to the contention measurement, not an output being verified).

The pool is the one every profile in this repo is built from: main votes from
`HISTORY_START` to `DEV_CUTOFF`, cast positions only, the 60 dev votes removed, and NI
dropped — a residual category has no group line to defect from.

`tests/test_noise_measurements.py` runs `--check` in the suite, so a constant that
stops reproducing fails there rather than in a review six weeks later.

Offline: the database only. No API call, no network, no money.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..agents.deliberate import MIN_DELEGATION_SIZE
from ..agents.profile import HISTORY_START, ProfileStore
from .common import DEV_CUTOFF, POSITIONS
from .metrics import group_majorities
from .select_sets import read_set
from .tiebreak import modal_position


def load_pool(store: ProfileStore) -> pd.DataFrame:
    """The history pool, one row per cast vote, with everything derived attached.

    Args:
        store: a loaded `ProfileStore`, used only for `party_of`.

    Returns:
        A frame with `vote_id, member_id, position, group_code, party,
        group_majority, party_majority, deleg_size, broke, off`. NI is already
        dropped and only cast positions are kept.

    Cost: one query over ~1.1m rows plus three groupbys. No API call, no money.
    """
    rows = pd.read_sql_query(
        "SELECT mv.vote_id, mv.member_id, mv.position, mv.group_code "
        "FROM member_votes mv JOIN votes v ON v.id = mv.vote_id "
        "WHERE v.is_main = 1 AND v.timestamp >= ? AND v.timestamp < ?",
        store.conn,
        params=(HISTORY_START, DEV_CUTOFF),
    )
    rows = rows[rows["position"].isin(POSITIONS)]
    rows = rows[~rows["vote_id"].isin({int(r["vote_id"]) for r in read_set("dev")})]
    rows = rows[rows["group_code"] != "NI"].copy()
    rows["party"] = rows["member_id"].map(store.party_of)

    rows = rows.merge(group_majorities(rows), on=["vote_id", "group_code"], how="left")
    rows["off"] = rows["position"] != rows["group_majority"]

    party_modal = modal_position(
        rows, ["vote_id", "group_code", "party"], out_col="party_majority"
    )
    rows = rows.merge(party_modal, on=["vote_id", "group_code", "party"], how="left")
    sizes = (
        rows.groupby(["vote_id", "group_code", "party"], observed=True)["member_id"]
        .size().rename("deleg_size").reset_index()
    )
    rows = rows.merge(sizes, on=["vote_id", "group_code", "party"], how="left")
    rows["broke"] = rows["party_majority"] != rows["group_majority"]
    return rows


def derive(store: ProfileStore) -> dict:
    """Every measured constant, recomputed.

    Args:
        store: a loaded `ProfileStore`.

    Returns:
        A dict with `pool_rows`, `pool_votes`, `break_follow`, `floor_grouped`,
        `floor_lone`, `contention_shape`, `defect_split`, and the counts each was
        taken over, so a reader can check the denominators as well as the values.

    Cost: `load_pool` plus arithmetic. No API call, no money.
    """
    pool = load_pool(store)
    big = pool["deleg_size"] >= MIN_DELEGATION_SIZE

    broken = pool[big & pool["broke"]]
    unbroken = pool[big & ~pool["broke"]]
    lone = pool[~big]

    # Where a defection lands, given the line it left.
    off = pool[pool["off"]]
    split: dict[str, dict[str, float]] = {}
    for line in POSITIONS:
        sub = off[off["group_majority"] == line]
        others = [p for p in POSITIONS if p != line]
        if sub.empty:
            split[line] = {p: 0.5 for p in others}
            continue
        counts = sub["position"].value_counts()
        total = float(sum(counts.get(p, 0) for p in others))
        split[line] = {p: float(counts.get(p, 0)) / total for p in others}

    # Contention: observed delegation breaks over the breaks independence predicts.
    deleg = (
        pool[big]
        .groupby(["vote_id", "group_code", "party"], observed=True)["broke"]
        .first().reset_index()
    )
    deleg["rate"] = [
        store.delegation_break_rate(g, p, None)[0]
        for g, p in zip(deleg["group_code"], deleg["party"])
    ]
    deleg["rate"] = deleg["rate"].fillna(deleg["rate"].median())
    cell = deleg.groupby(["vote_id", "group_code"], observed=True).agg(
        broke=("broke", "sum"), expected=("rate", "sum")
    ).reset_index()
    cell = cell[cell["expected"] > 0]
    ratio = cell["broke"] / cell["expected"]
    shape = float(ratio.mean() ** 2 / ratio.var())

    return {
        "pool_rows": int(len(pool)),
        "pool_votes": int(pool["vote_id"].nunique()),
        "break_follow": float(broken["off"].mean()),
        "break_follow_n": int(len(broken)),
        "floor_grouped": float(unbroken["off"].mean()),
        "floor_grouped_n": int(len(unbroken)),
        "floor_lone": float(lone["off"].mean()),
        "floor_lone_n": int(len(lone)),
        "contention_shape": shape,
        "contention_cells": int(len(cell)),
        "contention_mean": float(ratio.mean()),
        "contention_var": float(ratio.var()),
        "defect_split": split,
        "defect_split_n": {
            line: int((off["group_majority"] == line).sum()) for line in POSITIONS
        },
        "off_rows": int(len(off)),
        "cells": int(pool.groupby(["vote_id", "group_code"], observed=True).ngroups),
    }


#: How close a committed constant must sit to its re-derivation. Every one of these
#: is a rounded measurement, so the bar is "rounds to the same place", not equality.
TOLERANCE = {
    "break_follow": 0.001,
    "floor_grouped": 0.001,
    "floor_lone": 0.001,
    "contention_shape": 0.001,
    "defect_split": 0.001,
}


def compare(derived: dict) -> list[tuple[str, float, float, bool]]:
    """Committed constant against re-derived value, one row per constant.

    Returns:
        `(name, committed, derived, ok)` tuples. `ok` is False when the pair differ
        by more than `TOLERANCE`.
    """
    from ..engine.noise import DEFECT_SPLIT, MEASURED

    out: list[tuple[str, float, float, bool]] = []
    for name in ("break_follow", "floor_grouped", "floor_lone", "contention_shape"):
        committed = float(getattr(MEASURED, name))
        got = float(derived[name])
        out.append((name, committed, got, abs(committed - got) <= TOLERANCE[name]))
    for name in ("pool_rows", "pool_votes"):
        committed = float(getattr(MEASURED, name))
        got = float(derived[name])
        out.append((name, committed, got, committed == got))
    for line in POSITIONS:
        for position, value in sorted(DEFECT_SPLIT[line].items()):
            got = derived["defect_split"][line][position]
            out.append((
                f"defect_split[{line}][{position}]", float(value), float(got),
                abs(value - got) <= TOLERANCE["defect_split"],
            ))
    return out


def render(derived: dict) -> str:
    """The comparison as a table. Returns a string and prints nothing."""
    lines = [
        "Re-derived from the history pool "
        f"({HISTORY_START}..{DEV_CUTOFF}, main votes, dev votes removed, NI dropped)",
        f"  {derived['pool_rows']:,} cast votes over {derived['pool_votes']:,} votes "
        f"in {derived['cells']:,} (vote, group) cells; "
        f"{derived['off_rows']:,} of them off the group line",
        f"  break_follow over {derived['break_follow_n']:,} rows | "
        f"floor_grouped over {derived['floor_grouped_n']:,} | "
        f"floor_lone over {derived['floor_lone_n']:,}",
        f"  contention over {derived['contention_cells']:,} cells: "
        f"mean {derived['contention_mean']:.4f}, variance {derived['contention_var']:.4f}",
        "  defect-split denominators: "
        + ", ".join(
            f"{line} {derived['defect_split_n'][line]:,}" for line in POSITIONS
        ),
        "",
        f"  {'constant':<38}{'committed':>12}{'derived':>12}   verdict",
    ]
    for name, committed, got, ok in compare(derived):
        fmt = "{:>12,.0f}" if name.startswith("pool_") else "{:>12.4f}"
        lines.append(
            f"  {name:<38}" + fmt.format(committed) + fmt.format(got)
            + ("   ok" if ok else "   DRIFTED")
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Re-derive src.engine.noise's measured constants from the database."
    )
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if any committed constant no longer reproduces")
    args = ap.parse_args()

    store = ProfileStore(
        exclude_vote_ids={int(r["vote_id"]) for r in read_set("dev")}, manifesto_chars=0
    )
    try:
        derived = derive(store)
        print(render(derived))
        drifted = [name for name, _, _, ok in compare(derived) if not ok]
    finally:
        store.close()

    if drifted:
        print(f"\n{len(drifted)} constant(s) no longer reproduce: {', '.join(drifted)}")
        return 1 if args.check else 0
    print("\nEvery committed constant reproduces from the pool.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
