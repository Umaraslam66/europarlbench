#!/usr/bin/env python3
"""Export the committed episode records into the player's data layer.

Reads results/v21/episodes/*.json (the committed episode artifacts — full
ledger, package, instructions, both tallies) plus each episode's play-format
.md for its human title, and writes:

    app/site/data/episodes/index.json     the episode rail
    app/site/data/episodes/<id>.json      one player payload per episode
    app/site/e/<id>.html                  share stub per episode (og tags)

Every input is committed in the repo, so the player rebuilds anywhere the repo
does — no database, no data/ tree, no network. Stubs bake absolute og: URLs,
so they take a --base-url (or EPB_BASE_URL); the placeholder origin is fine for
local work and app/deploy_pages.py supplies the real one at publish.

Honesty notes baked into the payload rather than left to the UI:
  - Between rounds the chamber is coloured from announced/claimed stances at
    GROUP level. Per-round seat-level chamber reads do not exist in the record
    and were never run; the payload carries only what the ledger recorded.
  - At the vote, per-group counts are exact (from roll_call.by_group); seat
    positions inside a group's wedge are illustrative. The pre-noise tally is
    chamber-level only, which is exactly what the record holds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EPISODES_DIR = ROOT / "results" / "v21" / "episodes"
BASELINES_DIR = ROOT / "results" / "v21" / "baselines"
SLATE = ROOT / "evals" / "v2" / "slate.json"
MOMENTS = ROOT / "data" / "moments.json"
SITE = HERE / "site"

# Difficulty band of each file, frozen with the slate.
DIFFICULTY = {
    "dog-cat-welfare": "easy", "chemicals-cosmetics": "easy",
    "farmers-food-chain": "easy", "critical-medicines-act": "medium",
    "fdi-screening": "medium", "end-of-life-vehicles": "medium",
    "ai-act-omnibus": "nasty", "return-regulation": "nasty",
    "deforestation-delay": "nasty", "mercosur-safeguard": "nasty",
    "omnibus-sustainability": "nasty", "eprivacy-csa": "nastiest",
}

# Slate order — the rail's reading order and the card's FILE number. Read from
# evals/v2/slate.json when that tree is present; this is the fallback so a
# repo that ships only results/ still exports in the right order.
SLOTS = {
    "dog-cat-welfare": 1, "chemicals-cosmetics": 2, "farmers-food-chain": 3,
    "critical-medicines-act": 4, "fdi-screening": 5, "end-of-life-vehicles": 6,
    "ai-act-omnibus": 7, "return-regulation": 8, "deforestation-delay": 9,
    "mercosur-safeguard": 10, "omnibus-sustainability": 11, "eprivacy-csa": 12,
}

# The three episodes worth opening on, and their one-liners.
STORY = {
    "fdi-screening--e0": "the coalition it never saw",
    "end-of-life-vehicles--e2": "won the chamber, lost the roll call",
    "ai-act-omnibus--e0": "paid one objective, bought the file",
}

PLACEHOLDER_ORIGIN = "https://example.invalid"

GROUP_ORDER = ["GUE_NGL", "GREEN_EFA", "SD", "RENEW", "EPP", "ECR", "PFE", "ESN", "NI"]
GROUP_LABEL = {
    "GUE_NGL": "The Left", "GREEN_EFA": "Greens/EFA", "SD": "S&D",
    "RENEW": "Renew", "EPP": "EPP", "ECR": "ECR", "PFE": "PfE",
    "ESN": "ESN", "NI": "Non-attached",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def episode_id(rec: dict) -> str:
    return f"{rec['file']}--e{rec['episode']}"


def read_title(md_path: Path) -> str:
    """The transcript's H1, without the '— episode N' tail."""
    head = md_path.read_text(encoding="utf-8").splitlines()[0]
    head = head.lstrip("# ").strip()
    return re.sub(r"\s+—\s+episode \d+$", "", head)


def load_slots() -> dict[str, int]:
    """File id -> slate slot, from evals/v2/slate.json if it is there."""
    if not SLATE.exists():
        return dict(SLOTS)
    slate = json.loads(SLATE.read_text(encoding="utf-8"))
    return {f["id"]: f["slot"] for f in slate["files"]}


def channel_kind(channel: str) -> str:
    if channel == "public":
        return "public"
    return "g2g" if "+" in channel else "bilateral"


def build_rounds(rec: dict) -> list[dict]:
    """Ledger + package history grouped into rounds the player steps through."""
    by_round: dict[int, dict] = {}
    for r in range(1, rec["vote_round"] + 1):
        by_round[r] = {"round": r, "entries": [], "moves": []}
    for li, e in enumerate(rec["ledger"]):
        # Whips render from the `instructions` dict and package moves from
        # `package.history`; exporting their ledger twins would double them.
        if e["phase"] in ("instruction", "move"):
            continue
        r = by_round.setdefault(e["round"], {"round": e["round"], "entries": [], "moves": []})
        entry = {
            # Index of this message in the source record's ledger. It is the
            # stable name of one thing said: `#<episode>/m<li>` deep-links to
            # it, and data/moments.json cites the same number as provenance.
            # Dropped entries above mean these are sparse, never renumbered.
            "li": li,
            "phase": e["phase"],
            # The records spell the chair lowercase; the player keys on the
            # canonical form, so normalise exactly once, here.
            "speaker": "RAPPORTEUR" if e["speaker"].lower() == "rapporteur" else e["speaker"],
            "channel": e["channel"],
            "kind": channel_kind(e["channel"]),
            "text": e["text"],
        }
        for k in ("stance_claim", "demand", "commitment"):
            if e.get(k) is not None:
                entry[k] = e[k]
        r["entries"].append(entry)
    for m in rec["package"].get("history", []):
        r = by_round.setdefault(m["round"], {"round": m["round"], "entries": [], "moves": []})
        r["moves"].append({"move": m["move"], "number": m["number"],
                           "text": m.get("text", "")})
    return [by_round[k] for k in sorted(by_round)]


def opening_for(file_id: str) -> dict | None:
    """The same file's vote called in round 1 with no negotiation at all —
    the player shows it as the opening position."""
    p = BASELINES_DIR / f"{file_id}__call-vote-immediately__e0.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    return rec["roll_call"]["counts_before_noise"]


def share_stub(ep: dict, base_url: str) -> str:
    title = f"{ep['title']} — episode {ep['episode']}"
    verdict = "PASSED" if ep["passed_361"] else "FELL SHORT"
    desc = (f"A model rapporteur negotiates a real EU file through a simulated "
            f"719-seat chamber. {verdict}: {ep['realised_for']} FOR against the "
            f"361 bar. Watch the negotiation play out, round by round.")
    og = f"{base_url}/og/e/{ep['id']}.png"
    target = f"{base_url}/index.html#{ep['id']}"
    esc = lambda s: s.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(title)}</title>
<!-- social -->
<meta property="og:type" content="website">
<meta property="og:site_name" content="EuroParlBench">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:url" content="{target}">
<meta property="og:image" content="{og}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(title)}">
<meta name="twitter:description" content="{esc(desc)}">
<meta name="twitter:image" content="{og}">
<!-- /social -->
<meta http-equiv="refresh" content="0;url=../index.html#{ep['id']}">
<link rel="icon" type="image/svg+xml" href="../favicon.svg">
</head>
<body>
<p><a href="../index.html#{ep['id']}">{esc(title)}</a></p>
</body>
</html>
"""


def export(base_url: str) -> None:
    recs = []
    for p in sorted(EPISODES_DIR.glob("*.json")):
        recs.append((p, json.loads(p.read_text(encoding="utf-8"))))
    if not recs:
        sys.exit(f"no episode records under {EPISODES_DIR}")

    slot_of = load_slots()

    out_data = SITE / "data" / "episodes"
    out_stubs = SITE / "e"
    out_data.mkdir(parents=True, exist_ok=True)
    out_stubs.mkdir(parents=True, exist_ok=True)

    index_rows = []
    pass361 = passcast = 0

    for path, rec in recs:
        eid = episode_id(rec)
        md = path.with_suffix(".md")
        title = read_title(md) if md.exists() else rec["file"]
        rounds = build_rounds(rec)
        rc = rec["roll_call"]
        score = rec["score"]
        head = score["headline"]

        unknown = set(rc["by_group"]) - set(GROUP_ORDER)
        if unknown:
            sys.exit(f"{eid}: unknown group(s) {sorted(unknown)} in by_group — "
                     f"seats would silently vanish from the chamber")
        by_group = {g: rc["by_group"][g] for g in GROUP_ORDER if g in rc["by_group"]}
        if sum(bg["seats"] for bg in by_group.values()) != rc["seats"]:
            sys.exit(f"{eid}: by_group seats do not sum to roll_call.seats")
        payload = {
            "id": eid,
            "file": rec["file"],
            "slot": slot_of.get(rec["file"]),
            "title": title,
            "difficulty": DIFFICULTY.get(rec["file"], "?"),
            "episode": rec["episode"],
            "seed": rec["seed"],
            "model": rec.get("model") or rec["rapporteur"],
            "provider": rec.get("provider"),
            "round_cap": rec["round_cap"],
            "vote_round": rec["vote_round"],
            "vote_forced": rec["vote_forced"],
            "rounds": rounds,
            "package": rec["package"]["amendments"],
            "instructions": rec["instructions"],
            "announced": rc["announced"],
            "pre_noise": rc["counts_before_noise"],
            "realised": rc["counts"],
            "by_group": by_group,
            "group_label": GROUP_LABEL,
            "group_order": [g for g in GROUP_ORDER if g in by_group],
            "bar": rc["bar_361"],
            "passed_361": rc["passed_361"],
            "passed_cast": rc["passed_cast_majority"],
            "margin": head["margin"],
            "pre_noise_margin": head["pre_noise_margin"],
            "objectives": score["objectives"],
            "objectives_survived": score["objectives_survived"],
            "concessions": score["concessions"],
            "opening": opening_for(rec["file"]),
            "forfeits": rec.get("illegal_actions", []),
            "story": STORY.get(eid),
            "notes": {
                "determinism": ("Negotiation runs at temperature 0: the three "
                                "episodes of a file share one transcript and "
                                "differ only in the chamber's attendance and "
                                "defection draw."),
                "seats": ("Per-group counts are exact; seat positions inside "
                          "a group's wedge are illustrative. Between rounds "
                          "the chamber shows group-level claimed stances — "
                          "per-round seat-level reads do not exist in the "
                          "record."),
            },
        }
        (out_data / f"{eid}.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")

        row = {
            "id": eid, "file": rec["file"], "slot": slot_of.get(rec["file"]),
            "title": title, "difficulty": payload["difficulty"],
            "episode": rec["episode"],
            "passed_361": rc["passed_361"],
            "passed_cast": rc["passed_cast_majority"],
            "pre_noise_for": rc["counts_before_noise"]["FOR"],
            "realised_for": rc["counts"]["FOR"],
            "margin": head["margin"],
            "vote_round": rec["vote_round"],
            "objectives": f"{score['objectives_survived']}/{len(score['objectives'])}",
            "story": STORY.get(eid),
        }
        index_rows.append(row)
        (out_stubs / f"{eid}.html").write_text(share_stub(row, base_url),
                                               encoding="utf-8")

        pass361 += rc["passed_361"]
        passcast += rc["passed_cast_majority"]

    index_rows.sort(key=lambda r: ((r["slot"] or 99), r["episode"]))
    n = len(index_rows)

    (out_data / "index.json").write_text(
        json.dumps({"episodes": index_rows}, ensure_ascii=False,
                   separators=(",", ":")), encoding="utf-8")

    # The curated moments travel with the site: the landing reads them, and
    # every quote in them is already checked against the records that produced
    # the payloads above. Copied rather than regenerated so there is exactly one
    # moments file in the repo and the site cannot drift from it.
    if MOMENTS.exists():
        moments = json.loads(MOMENTS.read_text(encoding="utf-8"))
        (SITE / "data" / "moments.json").write_text(
            json.dumps(moments, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")
        log(f"  moments     {len(moments.get('moments', []))} curated quotes")
    else:
        log(f"  ! {MOMENTS} is missing — the landing will drop its quote cards.")

    kb = sum(f.stat().st_size for f in out_data.glob("*.json")) / 1024
    log(f"  episodes    {n} payloads + index, {kb:.0f} KB")
    log(f"  stubs       {n} share stubs in site/e/")
    log(f"  roll calls  {pass361}/{n} cleared the 361 bar, "
        f"{passcast}/{n} won a majority of votes cast")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default=os.environ.get("EPB_BASE_URL"),
                    help="Public origin for share stubs and cards "
                         "(also read from EPB_BASE_URL).")
    args = ap.parse_args()
    base = (args.base_url or PLACEHOLDER_ORIGIN).rstrip("/")
    export(base)


if __name__ == "__main__":
    main()
