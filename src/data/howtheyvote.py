"""Download the HowTheyVote roll-call release and load it into SQLite.

HowTheyVote.eu publishes a weekly CSV release of every European Parliament roll-call
vote since July 2019 (ODbL, no auth). We grab the .csv.gz assets from the GitHub
"latest" release, keep them under data/raw/, and load one table per file into
data/europarl.db.
"""

from __future__ import annotations

import gzip
import sqlite3
import sys

import pandas as pd
import requests

from .paths import DB_PATH, RAW, ensure_dirs

RELEASE_URL = "https://github.com/HowTheyVote/data/releases/latest/download/{name}.csv.gz"

# One table per file. Order matters only for readability.
DATASETS = [
    "votes",
    "member_votes",
    "members",
    "groups",
    "group_memberships",
    "committees",
    "responsible_committee_votes",
    "oeil_subjects",
    "oeil_subject_votes",
]

# Columns we want indexed, per table. Missing columns are skipped silently.
INDEXES = {
    "member_votes": ["vote_id", "member_id", "position"],
    "votes": ["timestamp", "procedure_reference", "is_main"],
    "group_memberships": ["member_id", "group_code", "end_date"],
    "members": ["country_code"],
    "oeil_subject_votes": ["vote_id", "subject_code"],
    "responsible_committee_votes": ["vote_id", "committee_code"],
}

# Text columns that are really dates/timestamps -- kept as ISO strings in SQLite,
# which sorts and compares correctly and keeps pandas round-trips simple.


def download(name: str, force: bool = False) -> "object":
    """Download one release asset to data/raw/, skipping if already present."""
    ensure_dirs()
    dest = RAW / f"{name}.csv.gz"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  {name:<32} cached ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    url = RELEASE_URL.format(name=name)
    tmp = dest.with_suffix(".gz.part")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    print(f"  {name:<32} downloaded ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def read_csv_gz(path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return pd.read_csv(fh, dtype_backend="numpy_nullable")


def load_to_sqlite(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> None:
    # Everything with list-ish or object content goes in as text; pandas handles the rest.
    df.to_sql(name, conn, if_exists="replace", index=False, chunksize=50_000)
    for col in INDEXES.get(name, []):
        if col in df.columns:
            conn.execute(
                f'CREATE INDEX IF NOT EXISTS "idx_{name}_{col}" ON "{name}" ("{col}")'
            )
    conn.commit()


def ingest(force_download: bool = False) -> dict[str, int]:
    """Download all datasets and (re)build the SQLite database. Returns row counts."""
    ensure_dirs()
    print("HowTheyVote release assets:")
    paths = {name: download(name, force=force_download) for name in DATASETS}

    print(f"Loading into {DB_PATH} ...")
    counts: dict[str, int] = {}
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        for name, path in paths.items():
            df = read_csv_gz(path)
            load_to_sqlite(conn, name, df)
            counts[name] = len(df)
            print(f"  {name:<32} {len(df):>10,} rows")
        conn.execute("ANALYZE")
        conn.commit()
    finally:
        conn.close()
    return counts


def main() -> int:
    force = "--force" in sys.argv
    ingest(force_download=force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
