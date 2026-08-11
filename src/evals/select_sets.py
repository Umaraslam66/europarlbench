"""Pick and freeze the dev, pilot and test vote sets.

Rules (frozen, implemented here):

* Only main votes (``is_main = 1``), only term 10 (timestamp >= 2024-07-16),
  and the vote must carry a ``procedure_reference`` so bill context is reachable.
* Dev  = 60 votes drawn from the pre-2025 pool (tuning is allowed on these).
* Pilot = a fixed 20-vote subset of dev.
* Test = 100 votes from 2025 and 2026, stratified by year in proportion to the
  size of each year's pool. Never tuned on.
* One seed (42) drives every draw. The draw is a seeded shuffle of the pool
  sorted by (timestamp, id); we then walk that order and accept a vote only if
  its OEIL summary actually fetches. A vote whose summary does not fetch is
  skipped and the next candidate in the same order takes its place. Every such
  substitution is written to evals/selection_log.md.

Running this module is idempotent as long as the database and the OEIL cache do
not change: same seed, same pool, same order, same output files.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass, field

from ..data.bill_text import get_bill_text
from .common import (
    DEV_CUTOFF,
    EVALS_DIR,
    SEED,
    TERM10_START,
    connect,
    procedure_year,
)

DEV_N = 60
PILOT_N = 20
TEST_N = 100
TEST_YEARS = (2025, 2026)

POOL_SQL = """
SELECT id, timestamp, display_title, procedure_reference
FROM votes
WHERE is_main = 1
  AND timestamp >= ?
  AND timestamp < ?
  AND procedure_reference IS NOT NULL
  AND TRIM(procedure_reference) != ''
ORDER BY timestamp, id
"""


@dataclass
class Selection:
    name: str
    accepted: list[dict] = field(default_factory=list)
    substitutions: list[dict] = field(default_factory=list)
    pool_size: int = 0
    shortfall: int = 0


def pool(conn, start: str, end: str) -> list[dict]:
    return [dict(r) for r in conn.execute(POOL_SQL, (start, end))]


def seeded_order(candidates: list[dict], seed: int) -> list[dict]:
    """A deterministic shuffle. Candidates arrive sorted by (timestamp, id)."""
    order = list(candidates)
    random.Random(seed).shuffle(order)
    return order


def summary_ok(vote: dict) -> tuple[bool, str]:
    """True iff an OEIL procedure summary really comes back for this vote.

    Cached on disk by src.data.bill_text, so the second run costs no network.
    """
    row = {
        "id": vote["id"],
        "procedure_reference": vote["procedure_reference"],
        "texts_adopted_reference": None,  # not needed for the summary check
        "display_title": vote["display_title"],
        "procedure_title": None,
    }
    try:
        bt = get_bill_text(row)
    except Exception as exc:  # network or parse failure -> treat as unavailable
        return False, f"fetch raised {type(exc).__name__}: {exc}"
    text = (bt.procedure_summary or "").strip()
    if not text:
        return False, "OEIL procedure file returned no summary text"
    return True, f"summary {len(text)} chars"


def take(candidates: list[dict], n: int, name: str, seed: int, verbose: bool = True) -> Selection:
    """Walk the seeded order, keeping votes whose summary fetches, until n are in."""
    sel = Selection(name=name, pool_size=len(candidates))
    for vote in seeded_order(candidates, seed):
        if len(sel.accepted) >= n:
            break
        ok, note = summary_ok(vote)
        if ok:
            sel.accepted.append(vote)
        else:
            sel.substitutions.append({**vote, "reason": note})
            if verbose:
                print(f"  [{name}] dropped vote {vote['id']} ({vote['procedure_reference']}): {note}")
    sel.shortfall = max(0, n - len(sel.accepted))
    return sel


def year_quotas(pool_sizes: dict[int, int], total: int) -> dict[int, int]:
    """Proportional allocation with largest-remainder rounding."""
    grand = sum(pool_sizes.values())
    exact = {y: total * n / grand for y, n in pool_sizes.items()}
    quotas = {y: int(v) for y, v in exact.items()}
    left = total - sum(quotas.values())
    for y, _ in sorted(exact.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))[:left]:
        quotas[y] += 1
    return quotas


def write_csv(path, rows: list[dict], with_flag: bool) -> None:
    cols = ["vote_id", "timestamp", "display_title", "procedure_reference"]
    if with_flag:
        cols.append("procedure_started_post_cutoff")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {
                "vote_id": r["id"],
                "timestamp": r["timestamp"],
                "display_title": r["display_title"],
                "procedure_reference": r["procedure_reference"],
            }
            if with_flag:
                out["procedure_started_post_cutoff"] = str(r["procedure_started_post_cutoff"]).lower()
            w.writerow(out)


def read_set(name: str) -> list[dict]:
    """Read back a frozen set. Used by the baselines and the scorer."""
    path = EVALS_DIR / f"{name}_votes.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["vote_id"] = int(r["vote_id"])
        if "procedure_started_post_cutoff" in r:
            r["procedure_started_post_cutoff"] = r["procedure_started_post_cutoff"] == "true"
    return rows


def vote_ids(name: str) -> list[int]:
    return [r["vote_id"] for r in read_set(name)]


# ---------------------------------------------------------------- driver


def run(seed: int = SEED) -> dict:
    conn = connect()
    try:
        dev_pool = pool(conn, TERM10_START, DEV_CUTOFF)
        year_pools = {
            y: pool(conn, f"{y}-01-01", f"{y + 1}-01-01") for y in TEST_YEARS
        }
    finally:
        conn.close()

    print(f"Dev pool (term-10 main votes with a procedure ref, before {DEV_CUTOFF}): {len(dev_pool)}")
    for y, p in year_pools.items():
        print(f"Test pool {y}: {len(p)}")

    print("\nSelecting dev set (verifying each OEIL summary; cached)...")
    dev = take(dev_pool, DEV_N, "dev", seed)

    quotas = year_quotas({y: len(p) for y, p in year_pools.items()}, TEST_N)
    print(f"\nTest quotas by year (proportional, largest remainder): {quotas}")
    test = Selection(name="test")
    for y in TEST_YEARS:
        print(f"Selecting test set, {y} stratum ({quotas[y]} votes)...")
        part = take(year_pools[y], quotas[y], f"test-{y}", seed)
        test.accepted.extend(part.accepted)
        test.substitutions.extend(part.substitutions)
        test.pool_size += part.pool_size
        test.shortfall += part.shortfall

    # Pilot: a fixed seeded subset of dev, ordered as in the dev file.
    dev_rows = sorted(dev.accepted, key=lambda r: (r["timestamp"], r["id"]))
    pilot_ids = set(random.Random(seed).sample([r["id"] for r in dev_rows], min(PILOT_N, len(dev_rows))))
    pilot_rows = [r for r in dev_rows if r["id"] in pilot_ids]

    test_rows = sorted(test.accepted, key=lambda r: (r["timestamp"], r["id"]))
    for r in test_rows:
        py = procedure_year(r["procedure_reference"])
        r["procedure_started_post_cutoff"] = bool(py is not None and py >= 2025)
    flagged = sum(r["procedure_started_post_cutoff"] for r in test_rows)

    write_csv(EVALS_DIR / "dev_votes.csv", dev_rows, with_flag=False)
    write_csv(EVALS_DIR / "pilot_votes.csv", pilot_rows, with_flag=False)
    write_csv(EVALS_DIR / "test_votes.csv", test_rows, with_flag=True)

    write_log(dev, test, dev_rows, pilot_rows, test_rows, year_pools, quotas, flagged, seed)

    print(
        f"\nWrote {len(dev_rows)} dev, {len(pilot_rows)} pilot, {len(test_rows)} test votes to evals/."
    )
    print(f"Test votes whose procedure started in 2025 or later: {flagged}/{len(test_rows)}")
    if flagged < 25:
        print("  WARNING: fewer than 25 post-cutoff-procedure test votes. The slice will be thin.")
    if dev.shortfall or test.shortfall:
        print(f"  WARNING: shortfall dev={dev.shortfall} test={test.shortfall} (pool exhausted).")
    return {
        "dev": dev_rows,
        "pilot": pilot_rows,
        "test": test_rows,
        "flagged": flagged,
        "dev_sel": dev,
        "test_sel": test,
    }


def write_log(dev, test, dev_rows, pilot_rows, test_rows, year_pools, quotas, flagged, seed) -> None:
    L: list[str] = []
    L.append("# Vote selection log\n")
    L.append(
        "Produced by `python -m src.evals.select_sets`. Same database plus same seed "
        "gives the same three files.\n"
    )
    L.append(f"- Seed: **{seed}**")
    L.append(f"- Filters: `is_main = 1`, `timestamp >= {TERM10_START}`, non-empty `procedure_reference`")
    L.append(
        "- Draw: pool sorted by (timestamp, id), then shuffled with the seed. We walk that "
        "order and keep a vote only if its OEIL summary really fetches; a vote that fails is "
        "skipped and the next one in the order takes its slot.\n"
    )

    L.append("## Pool sizes\n")
    L.append("| pool | size |")
    L.append("| --- | --- |")
    L.append(f"| dev (term 10, before {DEV_CUTOFF}) | {dev.pool_size} |")
    for y, p in year_pools.items():
        L.append(f"| test {y} | {len(p)} |")
    L.append("")

    if dev.pool_size - len(dev_rows) < 10:
        L.append(
            f"> **Known limitation.** The dev pool holds {dev.pool_size} votes and the dev set "
            f"takes {len(dev_rows)} of them — {dev.pool_size - len(dev_rows)} votes of headroom. "
            "If a dev vote ever has to be replaced there is almost nothing to replace it with, "
            "and the dev set cannot be grown without changing what 'dev' means (dropping the "
            "main-vote filter, or reaching back into term 9). Recorded, not worked around.\n"
        )

    L.append("## Selected\n")
    L.append("| set | votes | file |")
    L.append("| --- | --- | --- |")
    L.append(f"| dev | {len(dev_rows)} | `evals/dev_votes.csv` |")
    L.append(f"| pilot (subset of dev) | {len(pilot_rows)} | `evals/pilot_votes.csv` |")
    L.append(f"| test | {len(test_rows)} | `evals/test_votes.csv` |")
    L.append("")
    L.append(f"Test stratification by year (proportional to pool size): {quotas}\n")
    L.append(
        f"Test votes with `procedure_started_post_cutoff = true`: **{flagged} of {len(test_rows)}** "
        "(the procedure reference year is 2025 or later, so nothing about the file predates 2025).\n"
    )
    if flagged < 25:
        L.append(
            "> **Warning.** Fewer than 25 test votes carry the post-cutoff-procedure flag. "
            "The post-cutoff-procedure slice is thin and its numbers will be noisy. The "
            "selection rule was left unchanged; this is recorded, not fixed.\n"
        )

    L.append("## Substitutions\n")
    subs = [("dev", s) for s in dev.substitutions] + [("test", s) for s in test.substitutions]
    if not subs:
        L.append("None. Every candidate drawn had a fetchable OEIL summary.\n")
    else:
        L.append(
            f"{len(subs)} candidate(s) were drawn, failed the OEIL summary check and were "
            "replaced by the next vote in the same seeded order.\n"
        )
        L.append("| set | vote_id | procedure_reference | timestamp | reason |")
        L.append("| --- | --- | --- | --- | --- |")
        for which, s in subs:
            L.append(
                f"| {which} | {s['id']} | {s['procedure_reference']} | {s['timestamp']} | {s['reason']} |"
            )
        L.append("")

    if dev.shortfall or test.shortfall:
        L.append("## Shortfall\n")
        L.append(
            f"The pool ran out before the target was met: dev short by {dev.shortfall}, "
            f"test short by {test.shortfall}. Recorded, not worked around.\n"
        )

    (EVALS_DIR / "selection_log.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Freeze the dev, pilot and test vote sets.")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    run(seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
