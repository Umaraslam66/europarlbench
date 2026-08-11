#!/usr/bin/env python3
"""Write a tiny synthetic episode in the exact shape app/export_episodes.py
produces, so CI can load the player without the real records.

    python3 app/ci/make_fixture.py --out /tmp/epb-fixture
    cp -R app/site /tmp/epb-site && rm -rf /tmp/epb-site/data
    cp -R /tmp/epb-fixture /tmp/epb-site/data
    python3 -m http.server -d /tmp/epb-site 8123

Everything is fixed, so two runs give byte-identical files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = ["EPP", "SD", "ECR"]
GROUP_LABEL = {"EPP": "EPP", "SD": "S&D", "ECR": "ECR"}

BY_GROUP = {
    "EPP": {"seats": 12, "counts": {"FOR": 9, "AGAINST": 2, "ABSTENTION": 0},
            "did_not_vote": 1, "line": "FOR", "off_line_share": 0.18,
            "big_split": False},
    "SD": {"seats": 10, "counts": {"FOR": 7, "AGAINST": 1, "ABSTENTION": 1},
           "did_not_vote": 1, "line": "FOR", "off_line_share": 0.22,
           "big_split": False},
    "ECR": {"seats": 8, "counts": {"FOR": 1, "AGAINST": 6, "ABSTENTION": 1},
            "did_not_vote": 0, "line": "AGAINST", "off_line_share": 0.25,
            "big_split": False},
}

ROUNDS = [
    {"round": 1, "entries": [
        {"phase": "primary", "speaker": "RAPPORTEUR", "channel": "public",
         "kind": "public",
         "text": "Colleagues, the fixture proposal is before you."},
        {"phase": "slot", "speaker": "EPP", "channel": "public", "kind": "public",
         "text": "The EPP can support this.", "stance_claim": "FOR"},
        {"phase": "slot", "speaker": "ECR", "channel": "SD+ECR", "kind": "g2g",
         "text": "Privately: we should hold out.", "stance_claim": "AGAINST"},
    ], "moves": []},
    {"round": 2, "entries": [
        {"phase": "reply", "speaker": "SD", "channel": "SD", "kind": "bilateral",
         "text": "We need one amendment.", "demand": "One amendment.",
         "commitment": {"condition": "amendment tabled", "stance": "FOR"}},
        {"phase": "vote_called", "speaker": "RAPPORTEUR", "channel": "public",
         "kind": "public", "text": "I call the vote."},
    ], "moves": [{"move": "propose", "number": 1,
                  "text": "Insert the fixture clause."}]},
]

EPISODE = {
    "id": "fixture-file--e0", "file": "fixture-file", "slot": 1,
    "title": "Fixture file: a synthetic negotiation for CI", "difficulty": "easy",
    "episode": 0, "seed": 1, "model": "fixture-model", "provider": "fixture",
    "round_cap": 2, "vote_round": 2, "vote_forced": False,
    "rounds": ROUNDS,
    "package": ["Insert the fixture clause."],
    "instructions": {g: {"group": g, "instruction": BY_GROUP[g]["line"],
                         "whip": "Fixture whip line.", "parse_error": False}
                     for g in GROUPS},
    "announced": {g: BY_GROUP[g]["line"] for g in GROUPS},
    "pre_noise": {"FOR": 17, "AGAINST": 9, "ABSTENTION": 2},
    "realised": {"FOR": 17, "AGAINST": 9, "ABSTENTION": 2},
    "by_group": BY_GROUP, "group_order": GROUPS, "group_label": GROUP_LABEL,
    "bar": 16, "passed_361": True, "passed_cast": True,
    "margin": 1, "pre_noise_margin": 1,
    "objectives": [{"id": "fx", "text": "The fixture clause survives.",
                    "survives": True}],
    "objectives_survived": 1, "concessions": [],
    "opening": {"FOR": 12, "AGAINST": 14, "ABSTENTION": 2},
    "forfeits": [], "story": "a synthetic file, for the smoke test",
    "notes": {"determinism": "Fixture data. Nothing here is a real record.",
              "seats": "Per-group counts are exact; seat positions are illustrative."},
}

INDEX_ROW = {
    "id": EPISODE["id"], "file": EPISODE["file"], "slot": 1,
    "title": EPISODE["title"], "difficulty": "easy", "episode": 0,
    "passed_361": True, "passed_cast": True, "pre_noise_for": 17,
    "realised_for": 17, "margin": 1, "vote_round": 2, "objectives": "1/1",
    "story": EPISODE["story"],
}


def build(out: Path) -> None:
    epdir = out / "episodes"
    epdir.mkdir(parents=True, exist_ok=True)
    (epdir / f"{EPISODE['id']}.json").write_text(
        json.dumps(EPISODE, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8")
    (epdir / "index.json").write_text(
        json.dumps({"episodes": [INDEX_ROW]}, ensure_ascii=False,
                   separators=(",", ":")), encoding="utf-8")
    print(f"fixture written to {out}")
    print("  episodes/   1 episode + index")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True,
                    help="Directory to write episodes/ into (the site's data/).")
    args = ap.parse_args()
    build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
