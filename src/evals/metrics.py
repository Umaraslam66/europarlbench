"""The scoring maths. No I/O, no database, no LLM — pure functions over frames.

A *prediction set* is a long-format table with three columns:

    vote_id, member_id, predicted_position

Ground truth is the `member_votes` table. We score only cast votes: rows whose
real position is FOR, AGAINST or ABSTENTION. DID_NOT_VOTE is dropped from the
headline task (attendance is a separate, deferred metric).

Two families of numbers:

1. Position metrics — how often the predicted position matches the real one.
   Headline is macro-balanced accuracy: the mean of the three per-class recalls,
   so predicting "FOR" for everybody cannot look good.

2. The rebel metric — how well the prediction spots MEPs who break their group's
   line. A cast vote is a *defection* iff the MEP's real position differs from
   the real majority position of their group on that same vote. A prediction is a
   *predicted defection* iff the predicted position differs from that same real
   group majority. Using the real majority on both sides is deliberate: it makes
   the metric answer one question only, "did you predict this MEP deviates",
   without mixing in whether the group line itself was predicted correctly.
   Defined for the eight real groups only. NI has no group line, so NI rows are
   excluded from the rebel metric (they stay in every position metric).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .common import ALL_GROUPS, POSITIONS, REAL_GROUPS


# ---------------------------------------------------------------- primitives


def balanced_accuracy(truth: pd.Series, pred: pd.Series, classes=POSITIONS) -> float:
    """Mean of per-class recall over the classes that actually occur in truth."""
    recalls = []
    for cls in classes:
        mask = truth == cls
        if mask.sum() == 0:
            continue
        recalls.append(float((pred[mask] == cls).mean()))
    return float(sum(recalls) / len(recalls)) if recalls else float("nan")


def per_class_recall(truth: pd.Series, pred: pd.Series, classes=POSITIONS) -> dict[str, float]:
    out = {}
    for cls in classes:
        mask = truth == cls
        out[cls] = float((pred[mask] == cls).mean()) if mask.sum() else float("nan")
    return out


def weighted_f1(truth: pd.Series, pred: pd.Series, classes=POSITIONS) -> float:
    """Support-weighted mean of per-class F1. Kept for comparability with the
    Mannheim paper (arXiv 2506.11798), which reports weighted F1."""
    total = len(truth)
    if total == 0:
        return float("nan")
    acc = 0.0
    for cls in classes:
        tp = int(((truth == cls) & (pred == cls)).sum())
        fp = int(((truth != cls) & (pred == cls)).sum())
        fn = int(((truth == cls) & (pred != cls)).sum())
        support = int((truth == cls).sum())
        if support == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        acc += f1 * support
    return float(acc / total)


def binary_prf(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Precision, recall and F1 on the True class of two boolean series."""
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2 * prec * rec / (prec + rec)
        if (prec == prec and rec == rec and (prec + rec) > 0)
        else float("nan")
    )
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ---------------------------------------------------------------- group lines


def group_majorities(truth: pd.DataFrame) -> pd.DataFrame:
    """Real majority position per (vote_id, group_code) among that group's cast votes.

    Ties are broken in the fixed order FOR > AGAINST > ABSTENTION so the result is
    deterministic. Ties are rare and the order matches the EP's own convention of
    reporting for/against/abstention.
    """
    counts = (
        truth.groupby(["vote_id", "group_code", "position"], observed=True)
        .size()
        .rename("n")
        .reset_index()
    )
    counts["rank"] = counts["position"].map({p: i for i, p in enumerate(POSITIONS)})
    counts = counts.sort_values(["vote_id", "group_code", "n", "rank"], ascending=[True, True, False, True])
    best = counts.groupby(["vote_id", "group_code"], observed=True).first().reset_index()
    return best[["vote_id", "group_code", "position"]].rename(columns={"position": "group_majority"})


# ---------------------------------------------------------------- big splits


#: Owner-mandated standing metric, 2026-08-04. A (group, vote) cell is a *big
#: split* when more than this share of the group's cast votes land somewhere
#: other than the group's modal position.
BIG_SPLIT_THRESHOLD = 0.20


def big_split_cells(
    rows: pd.DataFrame,
    position_col: str = "position",
    threshold: float = BIG_SPLIT_THRESHOLD,
) -> int:
    """How many (group, vote) cells show a big split. NI excluded.

    Real parliamentary behaviour is mostly-unanimous groups punctuated by
    occasional large revolts, and most defection events live in the revolts. A
    predictor can match the *mean* off-line share and still have replaced rare
    and large defection with common and small — which is exactly what the
    deliberation prompt shape did. This counts the tail directly.

    Args:
        rows: a long-format frame with `vote_id`, `group_code` and a position
            column. Rows whose position is not one of FOR / AGAINST / ABSTENTION
            are dropped, and NI rows are excluded — a residual category has no
            line to split from.
        position_col: which column holds the position. `"position"` for ground
            truth, `"predicted_position"` for a prediction set.
        threshold: the share that counts as big. The standing metric is 0.20 and
            changing it makes the answer incomparable with every recorded value.

    Returns:
        The number of cells over the threshold. The number of cells considered is
        `n_votes x n_groups_seated`; on the 20-vote pilot that is 160.

    **The row set matters, and the two sides are not the same rows.** Ground
    truth has a DID_NOT_VOTE class, which the filter above drops — so a truth
    set is scored over cast votes. A prediction set has no such class: every
    seated member is given a position, so it is scored over every seat. That is
    how the recorded pilot figures were produced (real 26 over 12,640 cast
    votes; single-agent 33, deliberation 15, delegation 21 over 14,368 seats),
    and `tests/test_metrics.py` reproduces all four. Restricting the predictions
    to the cast rows instead is a different measurement and gives different
    numbers.

    Ties in the modal position are broken FOR > AGAINST > ABSTENTION by
    `group_majorities`, which is the repo's only implementation of that rule.
    """
    cells = rows.loc[
        rows[position_col].isin(POSITIONS) & (rows["group_code"] != "NI"),
        ["vote_id", "group_code", position_col],
    ].rename(columns={position_col: "position"})
    if cells.empty:
        return 0
    modal = group_majorities(cells)
    joined = cells.merge(modal, on=["vote_id", "group_code"], how="left")
    off_share = (
        (joined["position"] != joined["group_majority"])
        .groupby([joined["vote_id"], joined["group_code"]], observed=True)
        .mean()
    )
    return int((off_share > threshold).sum())


# ---------------------------------------------------------------- the report


@dataclass
class Report:
    name: str
    n_votes: int
    n_rows: int
    accuracy: float
    balanced_accuracy: float
    weighted_f1: float
    per_class: dict[str, float]
    per_group: pd.DataFrame
    defection_base_rate: float
    n_defections: int
    n_rebel_rows: int
    rebel: dict[str, float]
    notes: list[str] = field(default_factory=list)


def join_truth(truth: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Inner-join a prediction set onto cast ground-truth votes.

    `truth` must have vote_id, member_id, position, group_code and already be
    restricted to the vote set being scored.
    """
    cast = truth[truth["position"].isin(POSITIONS)]
    merged = cast.merge(
        predictions[["vote_id", "member_id", "predicted_position"]],
        on=["vote_id", "member_id"],
        how="inner",
    )
    return merged


def evaluate(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    name: str = "run",
    vote_subset: set[int] | None = None,
) -> Report:
    """Score a prediction set against ground truth.

    `truth` is the full cast-vote frame for the set (vote_id, member_id, position,
    group_code). `vote_subset` restricts scoring to a slice of vote ids.
    """
    notes: list[str] = []
    if vote_subset is not None:
        truth = truth[truth["vote_id"].isin(vote_subset)]
        predictions = predictions[predictions["vote_id"].isin(vote_subset)]

    merged = join_truth(truth, predictions)
    n_expected = len(truth[truth["position"].isin(POSITIONS)])
    if len(merged) < n_expected:
        notes.append(
            f"{n_expected - len(merged)} of {n_expected} cast votes had no prediction and were "
            "dropped from scoring"
        )

    t, p = merged["position"], merged["predicted_position"]
    acc = float((t == p).mean()) if len(merged) else float("nan")

    # per-group table, group taken at vote time from member_votes.group_code
    rows = []
    for g in ALL_GROUPS:
        sub = merged[merged["group_code"] == g]
        if sub.empty:
            rows.append({"group": g, "n": 0, "accuracy": float("nan"), "balanced_accuracy": float("nan")})
            continue
        rows.append(
            {
                "group": g,
                "n": len(sub),
                "accuracy": float((sub["position"] == sub["predicted_position"]).mean()),
                "balanced_accuracy": balanced_accuracy(sub["position"], sub["predicted_position"]),
            }
        )
    other = merged[~merged["group_code"].isin(ALL_GROUPS)]
    if not other.empty:
        notes.append(
            f"{len(other)} cast votes carry a group code outside the nine term-10 rows "
            f"({sorted(other['group_code'].dropna().unique())[:5]}); they stay in the overall "
            "numbers but have no per-group row"
        )
    per_group = pd.DataFrame(rows)

    # rebel metric, real groups only
    maj = group_majorities(truth[truth["position"].isin(POSITIONS)])
    reb = merged[merged["group_code"].isin(REAL_GROUPS)].merge(
        maj, on=["vote_id", "group_code"], how="left"
    )
    reb = reb[reb["group_majority"].notna()]
    actual_def = reb["position"] != reb["group_majority"]
    pred_def = reb["predicted_position"] != reb["group_majority"]
    base_rate = float(actual_def.mean()) if len(reb) else float("nan")

    return Report(
        name=name,
        n_votes=int(merged["vote_id"].nunique()),
        n_rows=len(merged),
        accuracy=acc,
        balanced_accuracy=balanced_accuracy(t, p),
        weighted_f1=weighted_f1(t, p),
        per_class=per_class_recall(t, p),
        per_group=per_group,
        defection_base_rate=base_rate,
        n_defections=int(actual_def.sum()),
        n_rebel_rows=len(reb),
        rebel=binary_prf(actual_def, pred_def),
        notes=notes,
    )
