"""`make data` — build the whole local data store from cold, then print summary stats.

Everything downloaded is cached under data/, so a second run is nearly instant and makes
almost no network calls. Exits non-zero if the summary stats disagree with the known
ground-truth values, so a bad release or a broken parse cannot pass quietly.
"""

from __future__ import annotations

import sys
import time

from . import ep_api, howtheyvote, manifestos, summary
from .paths import ensure_dirs


def step(title: str) -> None:
    print(f"\n{'-' * 68}\n{title}\n{'-' * 68}")


def main() -> int:
    started = time.time()
    ensure_dirs()

    step("1/4  HowTheyVote roll-call release -> SQLite")
    howtheyvote.ingest()

    step("2/4  EP Open Data -> MEP national party, country, committees")
    ep_api.enrich()
    ep_api.verify_id_join()

    step("3/4  Europarty manifestos")
    manifestos.fetch_all()

    step("4/4  Summary")
    problems = summary.report()

    print(f"Data build finished in {time.time() - started:.0f}s.")
    if problems:
        print("STOP: the numbers above do not match the known ground truth. "
              "Do not build on this data until it is explained.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
