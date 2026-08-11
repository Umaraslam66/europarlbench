"""Print the summary-stats block for the data stage, and check it against known values.

The expected values come from a manual feasibility check of the 2026-08-01 HowTheyVote
release. Vote counts may only grow (a newer weekly release adds plenary sittings); group
sizes drift by a seat or two as MEPs resign or switch. Anything outside those tolerances
is a real problem and gets flagged loudly.
"""

from __future__ import annotations

import sqlite3

from .paths import DB_PATH, MANIFESTOS

EXPECTED = {
    "total_votes_min": 24_844,
    "first_vote": "2019-07-15",
    "last_vote_min": "2026-07-09",
    "seated_meps": 719,
    "seated_tolerance": 5,
    "n_groups": 9,
    "group_seats": {
        "EPP": 184, "S&D": 135, "PfE": 85, "ECR": 84, "Renew": 78,
        "Greens/EFA": 53, "The Left": 45, "Non-attached": 28, "ESN": 27,
    },
    "group_tolerance": 2,
    "main_votes_min": {"2025": 309, "2026": 239},
}


def _one(conn, sql, *params):
    return conn.execute(sql, params).fetchone()


def collect(conn) -> dict:
    total, first, last = _one(conn, "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM votes")
    seated = _one(
        conn,
        "SELECT COUNT(DISTINCT member_id) FROM group_memberships WHERE term=10 AND end_date IS NULL",
    )[0]
    seats = conn.execute(
        """SELECT g.short_label, COUNT(*) FROM group_memberships gm
           JOIN groups g ON g.code = gm.group_code
           WHERE gm.term = 10 AND gm.end_date IS NULL
           GROUP BY 1 ORDER BY 2 DESC"""
    ).fetchall()
    main_by_year = conn.execute(
        """SELECT strftime('%Y', timestamp), COUNT(*) FROM votes
           WHERE is_main = 1 GROUP BY 1 ORDER BY 1"""
    ).fetchall()

    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    mep_details = _one(conn, "SELECT COUNT(*) FROM mep_details")[0] if "mep_details" in tables else 0
    with_party = (
        _one(conn, "SELECT COUNT(*) FROM mep_details WHERE national_party IS NOT NULL")[0]
        if "mep_details" in tables else 0
    )
    committee_rows = _one(conn, "SELECT COUNT(*) FROM mep_committees")[0] if "mep_committees" in tables else 0

    return {
        "total_votes": total,
        "first_vote": first,
        "last_vote": last,
        "seated": seated,
        "seats": seats,
        "main_by_year": dict(main_by_year),
        "mep_details": mep_details,
        "mep_details_with_party": with_party,
        "committee_rows": committee_rows,
    }


def manifesto_status() -> tuple[list[str], list[str]]:
    """(fetched, missing) party keys, read from what is actually on disk."""
    fetched, missing = [], []
    if MANIFESTOS.exists():
        for txt in sorted(MANIFESTOS.glob("*.txt")):
            if txt.stem.endswith("_MISSING"):
                missing.append(txt.stem.replace("_MISSING", ""))
            elif txt.stat().st_size > 500:
                fetched.append(txt.stem)
    return fetched, missing


def report() -> int:
    """Print the block and return the number of hard mismatches."""
    conn = sqlite3.connect(DB_PATH)
    try:
        s = collect(conn)
    finally:
        conn.close()
    fetched, missing = manifesto_status()

    problems: list[str] = []
    width = 68
    print("\n" + "=" * width)
    print("EuroParlBench data summary")
    print("=" * width)

    print(f"Roll-call votes        {s['total_votes']:>10,}")
    print(f"First vote             {s['first_vote']}")
    print(f"Last vote              {s['last_vote']}")
    if s["total_votes"] < EXPECTED["total_votes_min"]:
        problems.append(f"only {s['total_votes']:,} votes, expected at least {EXPECTED['total_votes_min']:,}")
    if not (s["first_vote"] or "").startswith(EXPECTED["first_vote"]):
        problems.append(f"first vote {s['first_vote']}, expected {EXPECTED['first_vote']}")
    if (s["last_vote"] or "")[:10] < EXPECTED["last_vote_min"]:
        problems.append(f"last vote {s['last_vote']}, expected {EXPECTED['last_vote_min']} or later")

    print(f"\nSeated MEPs (term 10)  {s['seated']:>10,}")
    if abs(s["seated"] - EXPECTED["seated_meps"]) > EXPECTED["seated_tolerance"]:
        problems.append(f"{s['seated']} seated MEPs, expected about {EXPECTED['seated_meps']}")

    print(f"Groups                 {len(s['seats']):>10}")
    if len(s["seats"]) != EXPECTED["n_groups"]:
        problems.append(f"{len(s['seats'])} groups, expected {EXPECTED['n_groups']}")
    for label, n in s["seats"]:
        exp = EXPECTED["group_seats"].get(label)
        flag = ""
        if exp is None:
            flag = "  <- unexpected group"
            problems.append(f"unexpected group {label}")
        elif abs(n - exp) > EXPECTED["group_tolerance"]:
            flag = f"  <- expected ~{exp}"
            problems.append(f"{label} has {n} seats, expected about {exp}")
        print(f"  {label:<20} {n:>6}{flag}")

    print("\nMain votes per year")
    for year in ("2024", "2025", "2026"):
        n = s["main_by_year"].get(year, 0)
        exp = EXPECTED["main_votes_min"].get(year)
        flag = ""
        if exp is not None and n < exp:
            flag = f"  <- expected at least {exp}"
            problems.append(f"{year} main votes {n}, expected at least {exp}")
        print(f"  {year:<20} {n:>6}{flag}")

    print(f"\nMEP detail records     {s['mep_details']:>10,}  "
          f"({s['mep_details_with_party']:,} with a national party)")
    print(f"Committee stints       {s['committee_rows']:>10,}")

    print(f"\nManifestos fetched     {len(fetched):>10}  {', '.join(fetched) or '(none)'}")
    print(f"Manifestos missing     {len(missing):>10}  {', '.join(missing) or '(none)'}")

    print("=" * width)
    if problems:
        print("MISMATCHES AGAINST KNOWN GROUND TRUTH:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("All checks match the known ground-truth values.")
    print("=" * width + "\n")
    return len(problems)


def main() -> int:
    return 1 if report() else 0


if __name__ == "__main__":
    raise SystemExit(main())
