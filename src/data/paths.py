"""Where everything lives on disk. Nothing here is committed to git."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
EP_API_CACHE = CACHE / "ep_api"
OEIL_CACHE = CACHE / "oeil"
MANIFESTOS = DATA / "manifestos"

#: Tabled-amendment documents per legislative procedure, one subdirectory per
#: procedure reference (see src/data/amendments.py). Evidence for authoring a
#: file definition: what a roll call numbered "Am 158" actually proposed.
AMENDMENTS = DATA / "amendments"

DB_PATH = DATA / "europarl.db"


def connect_readonly() -> "sqlite3.Connection":
    """Open the database for reading, and fail if it is not there.

    `sqlite3.connect(path)` opens read-WRITE and CREATES the file when it is
    missing. On a clean clone that turns "you have not run `make data` yet" into
    a 0-byte `data/europarl.db`, and the next run fails on `no such table`
    instead — a confusing error, and a stray file that makes every later
    "is the database built?" check answer yes. Read-only URI mode raises
    `sqlite3.OperationalError` immediately instead, which is the honest answer.

    Everything that only reads goes through here. The builders in `src/data/`
    open read-write directly, because creating the file is their job.
    """
    import sqlite3

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_dirs() -> None:
    for p in (DATA, RAW, CACHE, EP_API_CACHE, OEIL_CACHE, MANIFESTOS, AMENDMENTS):
        p.mkdir(parents=True, exist_ok=True)
