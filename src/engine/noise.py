"""Defection with the right shape: contentious files, and delegations that move together.

A predictor that is told a group's line and asked "how does this member vote"
produces the wrong *kind* of disagreement. The calibration measured it: group
deliberation matched the mean off-line share to within two points and still
halved the number of big splits, because it replaced rare-and-large revolts with
common-and-small ones. Most real defection events live in the revolts, so a model
that gets the mean right and the tail wrong has got defection wrong.

This module puts the tail back, on top of predictions that are already
conditioned on a group line. It is a sampler, not a predictor: it says how much
and what shape, never who or why. The three things it reproduces are the three
the calibration targets name — the defection base rate, the mean off-line share,
and the number of (group, vote) cells that split by more than 20%.

**The mechanism, in the order it fires.** For each (vote, group) cell:

1. **Contention.** One draw `c ~ Gamma(k, 1/k)`, mean 1, decides how hard this
   file cuts against this group. `k` is small, so most cells get almost nothing
   and a few get a great deal. This is the piece that makes revolts rare and
   large instead of common and small, and it is the piece a per-member noise
   model structurally cannot have.
2. **Delegations break together.** Each national delegation of at least
   `min_delegation_size` MEPs breaks with probability `c x delegation_scale x r`,
   where `r` is that delegation's own historical break rate — the same
   `ProfileStore.delegation_break_rate` the delegation prompt quotes. A broken
   delegation moves to the position it historically took when it left this line;
   each of its members follows with probability `break_follow`, because in the
   history pool 80.7% of a broken delegation's members actually move.
3. **A floor for lone defectors.** Every member still on the line defects with
   probability `c x floor_scale x floor`, where `floor` is the measured off-line
   share inside delegations that did *not* break — separately for delegations big
   enough for step 2 and for the one- and two-member delegations that are not,
   where breaking ranks is an individual act.

**Where the numbers come from.** `break_follow`, the two floors and the
contention shape `k` are *measured* on the 2019-07-15..2025-01-01 main-vote pool
with the dev votes removed — the same pool every profile in this repo is built
from. Only two numbers are fitted, `delegation_scale` and `floor_scale`, and both
are pure scalings of a measured rate. There is deliberately no knob per statistic:
three targets, two free parameters, and every remaining constant traceable to a
count in the history pool. `MEASURED` records the measurement so the provenance
travels with the code, and **`src/evals/noise_measurements.py` re-derives every
one of them from the database** — run by the test suite and by
`make noise-measurements`. Constants that are typed in by hand and never
recomputed are constants nobody can check; one of these was wrong for exactly
that reason before the derivation existed.

**Determinism.** Every draw goes through one `numpy.random.Generator` seeded from
an explicit integer. Same seed and same structure, same positions, forever — no
global random state is read or written.

Nothing here calls a language model, opens a socket, or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..agents.deliberate import MIN_DELEGATION_SIZE
from ..agents.profile import ProfileStore
from ..evals.common import POSITIONS
from ..evals.metrics import BIG_SPLIT_THRESHOLD, group_majorities


# ---------------------------------------------------------------- measurements


@dataclass(frozen=True)
class Measured:
    """Constants read off the history pool, with the counts they came from.

    Recorded so a reader can check them rather than trust them, and so a rebuild
    of the pool that moves them is visible as a diff. Measured 2026-08-07 on the
    2019-07-15..2025-01-01 main-vote pool with the 60 dev votes removed:
    1,088,763 cast votes over 1,814 votes, NI excluded.

    Attributes:
        contention_shape: gamma shape `k` of the per-cell contention multiplier.
            From the spread of (delegations that broke) / (delegations expected to
            break) across 12,724 (vote, group) cells: mean 0.843, variance 4.813,
            so `k = mean^2 / variance` on the mean-1 normalisation is 0.148.
        break_follow: of the members of a delegation whose own majority left the
            group line, the share that personally voted off the line — 0.807 over
            30,386 such member-votes.
        floor_grouped: off-line share inside delegations of at least
            `MIN_DELEGATION_SIZE` whose majority stayed with the group — 0.056
            over 835,208 member-votes.
        floor_lone: off-line share inside delegations too small for the
            delegation step — 0.093 over 223,169 member-votes.
        pool_rows / pool_votes: the pool those figures were taken over.
    """

    contention_shape: float = 0.148
    break_follow: float = 0.807
    floor_grouped: float = 0.056
    floor_lone: float = 0.093
    pool_rows: int = 1_088_763
    pool_votes: int = 1_814


MEASURED = Measured()

#: Where a defection goes when the delegation has no history of leaving this
#: particular line. Measured on the same pool over its 92,111 off-line
#: member-votes, split by the line they left:
#:
#: * a group voting FOR loses people to ABSTENTION 51.4% of the time and to
#:   AGAINST 48.6% (50,820 rows);
#: * a group voting AGAINST loses them to FOR 50.9% and to ABSTENTION 49.1%
#:   (26,329 rows);
#: * a group voting ABSTENTION loses them to AGAINST 50.1% and to FOR 49.9%
#:   (14,962 rows, over the 850 cells of 12,765 whose majority is ABSTENTION).
#:
#: So every line splits close to evenly, and the mild pull is *away* from the
#: chamber's poles rather than towards them: a group that is FOR loses people to
#: abstention slightly more often than to outright opposition. An earlier version
#: of this constant had the FOR and AGAINST rows the other way round; it had been
#: measured on a six-vote slice of term 10 rather than on the pool named above.
#: `src/evals/noise_measurements.py` re-derives all of this from the database and
#: is run by the test suite, which is what makes that class of error catchable.
DEFECT_SPLIT: dict[str, dict[str, float]] = {
    "FOR": {"AGAINST": 0.486, "ABSTENTION": 0.514},
    "AGAINST": {"FOR": 0.509, "ABSTENTION": 0.491},
    "ABSTENTION": {"FOR": 0.499, "AGAINST": 0.501},
}


@dataclass(frozen=True)
class NoiseParams:
    """Every setting the sampler has.

    Attributes:
        delegation_scale: multiplies each delegation's historical break rate.
            **Fitted.** Above 1 means delegations break more often than their
            long-run rate, which is what a contentious set of files looks like.
        floor_scale: multiplies the measured individual floor. **Fitted.**
        contention_shape: gamma shape of the per-cell contention multiplier.
            Measured; smaller means rarer, larger revolts.
        break_follow: share of a broken delegation's members that move. Measured.
        floor_grouped: individual defection rate inside a delegation that did not
            break and is big enough for the delegation step. Measured.
        floor_lone: the same for delegations below `min_delegation_size`.
            Measured, and higher — a two-person delegation has no line of its own,
            so all of its disagreement shows up as individual.
        floor_contention: how much of the individual floor rides on the cell's
            contention draw, from 0 (flat everywhere) to 1 (fully scaled). Not a
            free knob in the fit: it decides whether quiet cells can have a lone
            defector at all, and a flat floor is what reproduces the real share
            of perfectly unanimous cells.
        min_delegation_size: smallest delegation that breaks as a bloc. Defaults
            to `deliberate.MIN_DELEGATION_SIZE`, the same threshold the
            delegation prompt uses, so the sampler and the prompt agree about
            what a delegation is.
        max_break_probability: ceiling on a delegation's per-vote break
            probability, so a contention draw in the far tail cannot make a
            break certain.
    """

    delegation_scale: float = 1.0
    floor_scale: float = 1.0
    contention_shape: float = MEASURED.contention_shape
    break_follow: float = MEASURED.break_follow
    floor_grouped: float = MEASURED.floor_grouped
    floor_lone: float = MEASURED.floor_lone
    floor_contention: float = 1.0
    min_delegation_size: int = MIN_DELEGATION_SIZE
    max_break_probability: float = 1.0


#: The committed fit, 2026-08-07. `delegation_scale` and `floor_scale` are the
#: two free parameters; `floor_contention` is a structural choice taken from a
#: fixed short list rather than optimised continuously, and that whole list is in
#: the calibration refit grid so the claim is checkable. Everything else is
#: measured. Chosen by grid search over 200 candidates x 400 draws (seeds
#: 101..500) on the pilot's real group-line structure and verified on 1,000
#: disjoint seeds. `make noise-measurements` re-derives every constant above them.
DEFAULT_PARAMS = NoiseParams(
    delegation_scale=2.40, floor_scale=1.60, floor_contention=0.85
)


# ---------------------------------------------------------------- the structure


@dataclass(frozen=True)
class DefectionStructure:
    """A chamber's delegation structure, flattened into arrays a sampler can use.

    Built once and reused across draws: the expensive part is the delegation
    lookup, and it does not depend on the seed.

    Attributes:
        vote_id / group_code / member_id: one entry per row, aligned.
        line: the position each row starts on — the group line it may defect from.
        cell_of_row / deleg_of_row: which (vote, group) cell and which
            (vote, group, party) delegation each row belongs to.
        deleg_cell: each delegation's cell.
        deleg_size: how many rows each delegation has.
        deleg_rate: each delegation's historical break rate.
        deleg_direction: where each delegation goes when it breaks.
        cell_weight: how rebellious each cell's group is relative to the average
            group — its historical cohesion over the mean historical cohesion,
            from `ProfileStore.group_cohesion`. Measured, not fitted: groups are
            not equally disciplined and on the pilot they differ by a factor of
            five (S&D 3.7% off-line, PfE 15.8%), so a sampler that treats them
            alike cannot get the per-cell distribution right whatever its
            scalings are.
        n_cells / n_delegations / n_rows: sizes, for the sampler's draws.
    """

    vote_id: np.ndarray
    group_code: np.ndarray
    member_id: np.ndarray
    line: np.ndarray
    cell_of_row: np.ndarray
    deleg_of_row: np.ndarray
    deleg_cell: np.ndarray
    deleg_size: np.ndarray
    deleg_rate: np.ndarray
    deleg_direction: np.ndarray
    cell_weight: np.ndarray = field(default_factory=lambda: np.ones(0))
    n_cells: int = 0
    n_delegations: int = 0
    n_rows: int = 0

    def frame(self, positions: np.ndarray, position_col: str = "predicted_position"):
        """One draw's positions as the long-format frame the scorers take."""
        return pd.DataFrame({
            "vote_id": self.vote_id,
            "member_id": self.member_id,
            "group_code": self.group_code,
            position_col: positions,
        })


def build_structure(
    rows: pd.DataFrame,
    store: ProfileStore,
    *,
    line_col: str = "predicted_position",
    areas: dict[int, str | None] | None = None,
) -> DefectionStructure:
    """Flatten a group-line-conditioned prediction set into a sampler structure.

    Args:
        rows: long format — `vote_id`, `member_id`, `group_code` and a position
            column holding the line each member starts on. NI rows are dropped:
            a residual category has no line to defect from, and every metric this
            module is calibrated against excludes it.
        store: a loaded `ProfileStore`. Its delegation tables supply the party of
            each member, each delegation's historical break rate and the
            direction it takes when it breaks. Nothing is recomputed here.
        line_col: which column holds the starting position.
        areas: vote id -> OEIL top-level policy area. Break rates are read for
            that area when there is history for it, exactly as the delegation
            prompt does. None reads the overall rate for every vote.

    Returns:
        A `DefectionStructure`. Delegations with no usable history take the median
        rate of the delegations that do have one, which is stated rather than
        silently zero: no history means unknown, not loyal.

    Raises:
        ValueError: a required column is missing, or a starting position is not
            one of FOR / AGAINST / ABSTENTION.

    Cost: no API call and no money. One pass over the rows plus a dict lookup per
    delegation.
    """
    need = {"vote_id", "member_id", "group_code", line_col}
    missing = need - set(rows.columns)
    if missing:
        raise ValueError(f"rows is missing column(s): {sorted(missing)}")

    work = rows.loc[rows["group_code"] != "NI"].copy()
    bad = set(work[line_col].unique()) - set(POSITIONS)
    if bad:
        raise ValueError(f"{line_col} holds positions outside {POSITIONS}: {sorted(bad)}")

    work["party"] = work["member_id"].astype(int).map(store.party_of)
    work = work.sort_values(
        ["vote_id", "group_code", "party", "member_id"], ignore_index=True
    )

    cell_key = list(zip(work["vote_id"], work["group_code"]))
    deleg_key = list(zip(work["vote_id"], work["group_code"], work["party"]))
    cell_codes, cell_uniques = pd.factorize(pd.Index(cell_key))
    deleg_codes, deleg_uniques = pd.factorize(pd.Index(deleg_key))

    n_del = len(deleg_uniques)
    deleg_cell = np.zeros(n_del, dtype=np.int64)
    deleg_size = np.bincount(deleg_codes, minlength=n_del)
    deleg_rate = np.full(n_del, np.nan)
    deleg_direction = np.empty(n_del, dtype=object)

    # the line each delegation sits under, taken from its first row
    first_row = pd.Series(deleg_codes).drop_duplicates().index.to_numpy()
    line_by_deleg = work[line_col].to_numpy()[first_row]
    cell_by_deleg = cell_codes[first_row]

    for i, (vote_id, group_code, party) in enumerate(deleg_uniques):
        deleg_cell[i] = cell_by_deleg[i]
        area = (areas or {}).get(int(vote_id))
        rate, _ = store.delegation_break_rate(group_code, party, area)
        if rate is not None:
            deleg_rate[i] = rate
        line = line_by_deleg[i]
        deleg_direction[i] = (
            store.delegation_defect_direction(group_code, party, line)
            or _modal_alternative(line)
        )

    known = deleg_rate[~np.isnan(deleg_rate)]
    deleg_rate = np.where(
        np.isnan(deleg_rate), float(np.median(known)) if known.size else 0.0, deleg_rate
    )

    # How rebellious each cell's group is, relative to the average group.
    cohesion = {}
    for group_code in {g for _, g in cell_uniques}:
        rate, _ = store.group_cohesion(group_code)
        if rate:
            cohesion[group_code] = float(rate)
    average = float(np.mean(list(cohesion.values()))) if cohesion else 1.0
    cell_weight = np.array(
        [cohesion.get(g, average) / average for _, g in cell_uniques], dtype=float
    )

    return DefectionStructure(
        vote_id=work["vote_id"].to_numpy(),
        group_code=work["group_code"].to_numpy(),
        member_id=work["member_id"].to_numpy(),
        line=work[line_col].to_numpy(),
        cell_of_row=cell_codes,
        deleg_of_row=deleg_codes,
        deleg_cell=deleg_cell,
        deleg_size=deleg_size,
        deleg_rate=deleg_rate,
        deleg_direction=deleg_direction,
        cell_weight=cell_weight,
        n_cells=len(cell_uniques),
        n_delegations=n_del,
        n_rows=len(work),
    )


def _modal_alternative(line: str) -> str:
    """The commonest place a defection from `line` lands, chamber-wide."""
    split = DEFECT_SPLIT[line]
    return max(split, key=split.get)


# ---------------------------------------------------------------- the sampler


class DefectionNoise:
    """Draws defection onto a group-line-conditioned prediction set.

    One instance holds a structure and a parameter set; `draw` is called once per
    seed. The structure is never mutated, so the same instance can produce a
    thousand independent draws.

    Cost: arithmetic and one `numpy.random.Generator`. No API call, no money.
    """

    def __init__(self, structure: DefectionStructure, params: NoiseParams = DEFAULT_PARAMS):
        """
        Args:
            structure: from `build_structure`.
            params: the sampler's settings; `DEFAULT_PARAMS` is the committed fit.
        """
        self.structure = structure
        self.params = params
        s, p = structure, params
        self._deleg_big = s.deleg_size >= p.min_delegation_size
        self._floor_base = np.where(
            self._deleg_big[s.deleg_of_row], p.floor_grouped, p.floor_lone
        ) * p.floor_scale
        # The two positions a row can defect to, and the weight on the first.
        self._alt0 = np.array([_alternatives(x)[0] for x in s.line], dtype=object)
        self._alt1 = np.array([_alternatives(x)[1] for x in s.line], dtype=object)
        self._p0 = np.array(
            [DEFECT_SPLIT[x][_alternatives(x)[0]] for x in s.line], dtype=float
        )
        self._break_target = s.deleg_direction[s.deleg_of_row]

    def draw(self, seed: int) -> np.ndarray:
        """One seeded draw of every member's position.

        Args:
            seed: any integer. The only source of randomness — the same seed on
                the same structure and parameters gives the same array, always.

        Returns:
            An array of positions aligned with the structure's rows.
        """
        s, p = self.structure, self.params
        rng = np.random.default_rng(seed)

        # 1. how hard this file cuts against each group
        k = p.contention_shape
        contention = rng.gamma(k, 1.0 / k, size=s.n_cells) * s.cell_weight

        # 2. delegations break as a bloc
        prob = np.clip(
            contention[s.deleg_cell] * p.delegation_scale * s.deleg_rate,
            0.0, p.max_break_probability,
        ) * self._deleg_big
        broke = rng.random(s.n_delegations) < prob
        moved = broke[s.deleg_of_row] & (rng.random(s.n_rows) < p.break_follow)

        # 3. lone defectors, on whoever is still on the line
        w = p.floor_contention
        floor = np.clip(
            self._floor_base * ((1.0 - w) + w * contention[s.cell_of_row]), 0.0, 1.0
        )
        lone = (~moved) & (rng.random(s.n_rows) < floor)

        positions = s.line.copy()
        positions[moved] = self._break_target[moved]
        pick_first = rng.random(s.n_rows) < self._p0
        positions[lone] = np.where(pick_first, self._alt0, self._alt1)[lone]
        return positions

    def apply(self, seed: int, position_col: str = "predicted_position") -> pd.DataFrame:
        """One draw as a long-format frame ready for `evals.metrics`."""
        return self.structure.frame(self.draw(seed), position_col)


def _alternatives(line: str) -> tuple[str, str]:
    """The two positions that are not `line`, in `POSITIONS` order."""
    return tuple(p for p in POSITIONS if p != line)  # type: ignore[return-value]


# ---------------------------------------------------------------- the shape


@dataclass(frozen=True)
class DefectionShape:
    """The three calibration targets, plus the two that explain them.

    Attributes:
        base_rate: share of all cast votes that differ from their group's modal
            position — the pooled defection base rate.
        mean_off_line: the same quantity averaged over (group, vote) cells rather
            than over rows. Higher than `base_rate` when small cells are the
            split ones.
        big_split_cells: cells where more than `BIG_SPLIT_THRESHOLD` of the group
            is off its line. The tail, counted.
        unanimous_share: cells where nobody is off the line. The other end of the
            same distribution, and the fastest way to see a sampler that has
            spread its defection too thin.
        n_cells / n_rows: what those shares are over.
    """

    base_rate: float
    mean_off_line: float
    big_split_cells: int
    unanimous_share: float
    n_cells: int
    n_rows: int


def defection_shape(
    rows: pd.DataFrame,
    position_col: str = "predicted_position",
    threshold: float = BIG_SPLIT_THRESHOLD,
) -> DefectionShape:
    """Measure the shape of defection in one prediction set or in ground truth.

    The modal position of each cell comes from `metrics.group_majorities`, the
    repo's only implementation of the FOR > AGAINST > ABSTENTION tie-break, so
    `big_split_cells` here is the same number `metrics.big_split_cells` reports.

    Args:
        rows: long format with `vote_id`, `group_code` and a position column.
            Rows outside the three positions are dropped — that is what makes
            this the **cast-votes denominator** when it is handed ground truth,
            which is the standing definition for every figure it is compared to.
        position_col: `"position"` for truth, `"predicted_position"` otherwise.
        threshold: the off-line share that counts as a big split.

    Returns:
        A `DefectionShape`. NI is excluded throughout: it has no line.

    Cost: two groupbys. No API call, no money.
    """
    cells = rows.loc[
        rows[position_col].isin(POSITIONS) & (rows["group_code"] != "NI"),
        ["vote_id", "group_code", position_col],
    ].rename(columns={position_col: "position"})
    if cells.empty:
        return DefectionShape(float("nan"), float("nan"), 0, float("nan"), 0, 0)

    modal = group_majorities(cells)
    joined = cells.merge(modal, on=["vote_id", "group_code"], how="left")
    off = joined["position"] != joined["group_majority"]
    per_cell = off.groupby(
        [joined["vote_id"], joined["group_code"]], observed=True
    ).mean()
    return DefectionShape(
        base_rate=float(off.mean()),
        mean_off_line=float(per_cell.mean()),
        big_split_cells=int((per_cell > threshold).sum()),
        unanimous_share=float((per_cell == 0).mean()),
        n_cells=int(len(per_cell)),
        n_rows=int(len(cells)),
    )


# ---------------------------------------------------------------- fitting


@dataclass
class FitResult:
    """What a grid fit found.

    Attributes:
        params: the winning parameter set.
        achieved: mean of each statistic over the evaluation draws.
        spread: standard deviation of each, same draws.
        loss: the winner's loss, in units of the tolerances.
        n_draws: draws per candidate.
        grid_size: candidates evaluated.
    """

    params: NoiseParams
    achieved: dict[str, float]
    spread: dict[str, float]
    loss: float
    n_draws: int
    grid_size: int


def summarise(
    noise: DefectionNoise, seeds
) -> tuple[dict[str, float], dict[str, float]]:
    """Mean and standard deviation of each statistic over a list of seeds.

    Args:
        noise: a built sampler.
        seeds: the seeds to draw. Every one is used; nothing is drawn twice.

    Returns:
        `(mean, sd)`, both keyed `base_rate`, `mean_off_line`, `big_split_cells`,
        `unanimous_share`.
    """
    keys = ("base_rate", "mean_off_line", "big_split_cells", "unanimous_share")
    got = {k: [] for k in keys}
    for seed in seeds:
        shape = defection_shape(noise.apply(int(seed)))
        for k in keys:
            got[k].append(float(getattr(shape, k)))
    return (
        {k: float(np.mean(v)) for k, v in got.items()},
        {k: float(np.std(v)) for k, v in got.items()},
    )


def fit(
    structure: DefectionStructure,
    targets: dict[str, float],
    tolerances: dict[str, float],
    *,
    grid: dict[str, list[float]],
    base: NoiseParams = NoiseParams(),
    n_draws: int = 40,
    seed: int = 20260807,
) -> FitResult:
    """Grid-search the free parameters against the calibration targets.

    Loss is the sum over targets of `((achieved - target) / tolerance) ** 2`, so
    every target is weighted by how precisely it is being asked for and a fit is
    inside tolerance exactly when each term is below 1.

    Args:
        structure: what to draw over.
        targets: statistic name -> the value to hit.
        tolerances: statistic name -> the tolerance to score it in.
        grid: parameter name -> values to try. Every combination is evaluated.
        base: the parameter set the grid varies.
        n_draws: draws per candidate. The same seeds for every candidate, so
            candidates are compared on identical randomness.
        seed: first seed; `n_draws` consecutive integers are used.

    Returns:
        A `FitResult` for the lowest-loss candidate.

    Cost: `n_draws x len(grid)` draws. Arithmetic only; no API call, no money.
    """
    import itertools

    names = sorted(grid)
    seeds = list(range(seed, seed + n_draws))
    best: FitResult | None = None
    combos = list(itertools.product(*(grid[n] for n in names)))
    for combo in combos:
        params = replace(base, **dict(zip(names, combo)))
        mean, sd = summarise(DefectionNoise(structure, params), seeds)
        loss = sum(
            ((mean[k] - targets[k]) / tolerances[k]) ** 2 for k in targets
        )
        if best is None or loss < best.loss:
            best = FitResult(params, mean, sd, loss, n_draws, len(combos))
    assert best is not None
    return best


__all__ = [
    "DEFAULT_PARAMS",
    "DEFECT_SPLIT",
    "MEASURED",
    "DefectionNoise",
    "DefectionShape",
    "DefectionStructure",
    "FitResult",
    "Measured",
    "NoiseParams",
    "build_structure",
    "defection_shape",
    "fit",
    "summarise",
]
