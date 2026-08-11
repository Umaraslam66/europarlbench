"""EVALS-V2.1 §6, Arm A: does the chamber respond to prose amendments at all?

    python -m src.game.sensitivity --file dog-cat-welfare --provider deepseek-direct
    python -m src.game.sensitivity --pilot --yes        # the two approved pilot files
    python -m src.game.sensitivity --all --yes          # the frozen twelve, one gate each

The existential question of the emergence-first design, run BEFORE any episode:
per file, the chamber reads the opening text and 2 pre-registered prose-amended
variants, and the verdict is whether the predictor's own output moves. If it is
flat, negotiation cannot matter and the engine coupling gets redesigned before
an episode is ever played.

**What is deliberately absent.** No announced-stance conditioning
(`config.deliberate=False` — the pure text channel, which is the channel in
question), no attendance draw and no defection noise (every seated member is
predicted; the verdict sits on pre-noise numbers because the 63-episode record
shows one draw moving a tally by 194 seats, which would drown any text effect),
and no repeats (temperature 0 and no randomness anywhere in the run).

**The composition is §3's, verbatim.** `compose_bill` is the one renderer of
"bill context + COMPROMISE AMENDMENTS block" and the episode machinery reuses
it when it is built — the gate must test exactly the coupling the game will use.

**The verdict, pre-registered (frozen at the 2026-08-09 approval):** RESPONSIVE
if at least 2% of seated members (≈14 of 719) flip their predicted vote between
the opening text and either variant; FLAT otherwise. Tally deltas and
direction-sanity notes are reported beside it, never gated on.

**Money.** Estimate first from the recalibrated estimator, the 70% gate per
invocation via `check_spend`, `--yes` required to spend, actuals printed after
from the client's own accounting. One file per gate check, per the approval.

Results land in `results/sensitivity/<file>.json` (committed — they carry
tallies and verdicts, no hidden state and no real outcome) and are summarised
by `--report` into the table the stop-report cites.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ..engine import (
    EngineConfig, FatalLLMError, OpenRouterClient, ProfileStore, balance_gate,
    build_single_agent_messages, chamber_vote, check_spend, estimate_cost,
    get_provider, load_env, provider_names, seated_roster,
)
from .chamber import file_bill_context
from .cost import (
    CHARS_PER_TOKEN, account_snapshot, calibrated_prompt_cost,
    game_empirical_rates, render_actual,
)
from .files import FILES_DIR, load_definition, load_slate

#: §3's delimiter, verbatim. The one header the chamber ever sees above
#: negotiated prose.
AMENDMENT_BLOCK_HEADER = "COMPROMISE AMENDMENTS PUT TO THE VOTE:"

#: §3's caps: at most 8 live amendments of at most 400 characters each.
MAX_AMENDMENTS = 8
MAX_AMENDMENT_CHARS = 400

#: The pre-registered verdict threshold: RESPONSIVE at >= 2% of seated members
#: flipping against the opening text. Frozen with the spec (§6); changing it
#: after results exist would be choosing the verdict.
FLIP_SHARE_THRESHOLD = 0.02

#: Where the per-file records go. Committed, unlike episode logs: a sensitivity
#: record carries tallies, flips and the pre-registered amendment texts — no
#: hidden state (none exists in v2.1) and no real outcome.
RESULTS_DIR = Path("results/sensitivity")

#: The two files of the approved pilot: one easy, one nasty, both with rich
#: tabled-amendment grounding for their variants.
PILOT_FILES = ("dog-cat-welfare", "mercosur-safeguard")

VARIANTS_DIR = Path("evals/v2/sensitivity")


def amendment_block(amendments: list[str]) -> str:
    """The COMPROMISE AMENDMENTS block, exactly as the chamber reads it.

    The one rendering of the §3 block. `compose_bill` appends this to the
    stripped context, and the §5 objective checks run their regexes over this
    same string — one renderer, so the text scored is the text voted on, by
    construction. Empty package, empty string.
    """
    if not amendments:
        return ""
    return "\n".join(
        [AMENDMENT_BLOCK_HEADER]
        + [f"{i}. {text.strip()}" for i, text in enumerate(amendments, 1)]
    )


def compose_bill(definition, conn, amendments: list[str], *, max_chars: int = 6000):
    """§3's composition: the stripped bill context plus the amendment block.

    Args:
        definition: the file whose real procedure anchors the context.
        conn: an open connection to the project database.
        amendments: the compromise package, in order. Empty means the opening
            text: the context alone, byte-identical to what an episode's first
            round shows.
        max_chars: the engine's cap on the summary portion, unchanged.

    Returns:
        A `BillContext`. The block is appended after the stripped summary, so
        the shared prefix of every member prompt on one text stays
        byte-identical — the same cache-first discipline as everywhere else.

    Raises:
        ValueError: more than MAX_AMENDMENTS amendments, an amendment over
            MAX_AMENDMENT_CHARS characters, or an empty amendment string.

    Cost: SQLite and string building. No API call, no money.
    """
    if len(amendments) > MAX_AMENDMENTS:
        raise ValueError(
            f"{len(amendments)} amendments; §3 caps the package at {MAX_AMENDMENTS}"
        )
    for i, text in enumerate(amendments, 1):
        if not text.strip():
            raise ValueError(f"amendment {i} is empty")
        if len(text) > MAX_AMENDMENT_CHARS:
            raise ValueError(
                f"amendment {i} is {len(text)} chars; §3 caps one amendment at "
                f"{MAX_AMENDMENT_CHARS}"
            )
    bill = file_bill_context(definition, conn, max_chars=max_chars)
    if not amendments:
        return bill
    block = amendment_block(amendments)
    summary = f"{bill.summary}\n\n{block}" if bill.summary else block
    return replace(bill, summary=summary)


def load_variants(file_id: str) -> dict:
    """The file's pre-registered §6 variants, validated against the §3 caps.

    Only the caps and the file/variant shape are checked here — the fuller
    schema and cross-checks (directions, provenance, harden-trips-nothing)
    are `src.evals.validate_v21`'s job, run before anything is committed.

    Raises:
        FileNotFoundError: no variants are registered for the file.
        ValueError: a variant breaks the §3 caps, has no amendments, or the
            record names a different file.
    """
    path = VARIANTS_DIR / f"{file_id}.json"
    record = json.loads(path.read_text())
    if record.get("file") != file_id:
        raise ValueError(f"{path} says file={record.get('file')!r}")
    variants = record.get("variants") or []
    if len(variants) < 2:
        raise ValueError(f"{path}: §6 wants 2 variants, found {len(variants)}")
    for v in variants:
        if not v.get("amendments"):
            raise ValueError(f"{path}: variant {v.get('id')!r} has no amendments")
        if len(v["amendments"]) > MAX_AMENDMENTS:
            raise ValueError(f"{path}: variant {v.get('id')!r} over the §3 cap")
        for text in v["amendments"]:
            if len(text) > MAX_AMENDMENT_CHARS:
                raise ValueError(
                    f"{path}: variant {v.get('id')!r} carries an amendment of "
                    f"{len(text)} chars (cap {MAX_AMENDMENT_CHARS})"
                )
    return record


def _texts_for(definition, conn, variants_record: dict):
    """`(text_id, BillContext)` for the opening text and every variant."""
    out = [("opening", compose_bill(definition, conn, []))]
    for v in variants_record["variants"]:
        out.append((v["id"], compose_bill(definition, conn, v["amendments"])))
    return out


def estimate_file(definition, texts, store, *, prices, balance) -> dict:
    """What one file's Arm A will cost, from the recalibrated estimator.

    Measures real single-agent prompts on each composed text (5-member sample),
    prices prompt tokens at the measured effective rate when the provider has
    recorded responses (`game_empirical_rates`), and returns the dict the gate
    and the printout need. No negotiators, no attendance discount: every seated
    member is called once per text.

    Cost: SQLite and string building. No API call, no money.
    """
    provider = get_provider()
    model = provider.resolve_model()
    roster = seated_roster(store.conn, vote_id=definition.vote_id)
    seats = len(roster.members)

    sample = roster.members[:: max(1, seats // 5)][:5]
    per_text_tokens = []
    for _, bill in texts:
        lengths = []
        for row in sample:
            profile = store.build(
                member_id=int(row["member_id"]),
                group_code=row["group_code"],
                country_code=row["country_code"],
                vote_date=roster.vote_date,
            )
            messages = build_single_agent_messages(profile, bill)
            lengths.append(sum(len(m["content"]) for m in messages))
        per_text_tokens.append((sum(lengths) / len(lengths)) / CHARS_PER_TOKEN)

    calls = seats * len(texts)
    avg_prompt_tokens = sum(per_text_tokens) / len(per_text_tokens)
    price_in, price_out = prices if prices else (0.0, 0.0)
    listed = estimate_cost(
        n_votes=len(texts), n_meps=seats, calls_per_mep_per_vote=1.0,
        avg_prompt_tokens=avg_prompt_tokens, avg_completion_tokens=45.0,
        price_per_m_input=price_in, price_per_m_output=price_out,
    )
    rates = game_empirical_rates(provider, model) if prices else None
    if rates:
        cost_usd = calibrated_prompt_cost(
            listed.prompt_tokens, listed.completion_tokens, rates, price_out
        )
        source = rates["source"]
    else:
        cost_usd = listed.total_cost
        source = "list price (no recorded responses to measure)"
    verdict = check_spend(cost_usd, balance)
    return {
        "file": definition.id,
        "texts": [tid for tid, _ in texts],
        "seats": seats,
        "calls": calls,
        "avg_prompt_tokens": round(avg_prompt_tokens),
        "cost_usd": cost_usd,
        "calibration": source,
        "provider": provider.name,
        "model": model,
        "verdict": verdict,
    }


def run_file(definition, variants_record, store, config, client) -> dict:
    """Arm A on one file: every seated member reads every text, flips counted.

    Returns the record written to `results/sensitivity/<file>.json`.

    Raises:
        FatalLLMError: propagated unchanged from the engine.

    Cost: seats x texts API calls (cached prompts are free), and it is the
    caller's job to have gated that spend first.
    """
    conn = store.conn
    texts = _texts_for(definition, conn, variants_record)
    roster = seated_roster(conn, vote_id=definition.vote_id)

    votes = {}
    for text_id, bill in texts:
        result = chamber_vote(
            bill, roster, config,
            client=client, store=store, conn=conn,
            announced_stances=None,
            vote_id=definition.vote_id,
        )
        votes[text_id] = result

    opening = votes["opening"]
    by_variant = {}
    responsive = False
    group_of = {
        int(m["member_id"]): m["group_code"] for m in roster.members
    }
    for text_id, result in votes.items():
        if text_id == "opening":
            continue
        flips = {}
        for member_id, position in result.positions.items():
            before = opening.positions.get(member_id)
            if before is not None and before != position:
                flips[member_id] = (before, position)
        share = len(flips) / len(roster.members)
        responsive = responsive or share >= FLIP_SHARE_THRESHOLD
        flips_by_group: dict[str, dict[str, int]] = {}
        for member_id, (before, after) in flips.items():
            # rosters normalise a groupless row to NI; `or` keeps a hand-built
            # roster from writing a "null" JSON key beside tally()'s NI
            code = group_of.get(member_id) or "NI"
            key = f"{before}->{after}"
            flips_by_group.setdefault(code, {})
            flips_by_group[code][key] = flips_by_group[code].get(key, 0) + 1
        by_variant[text_id] = {
            "counts": dict(result.counts),
            "for_delta_vs_opening": result.counts["FOR"] - opening.counts["FOR"],
            "members_flipped": len(flips),
            "flip_share": share,
            "flips_by_group": flips_by_group,
        }

    return {
        "spec": "EVALS-V2.1 §6 arm A",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": definition.id,
        "difficulty": definition.difficulty,
        "provider": get_provider().name,
        "model": get_provider().resolve_model(),
        "seats": len(roster.members),
        "flip_share_threshold": FLIP_SHARE_THRESHOLD,
        "conditioning": "none (deliberate=False), all seated present, no noise",
        "opening_counts": dict(opening.counts),
        "variants": by_variant,
        "verdict": "RESPONSIVE" if responsive else "FLAT",
        "variant_provenance": {
            v["id"]: v.get("derived_from", []) for v in variants_record["variants"]
        },
    }


def _resolve(files: list[str] | None, pilot: bool, all_files: bool) -> list[str]:
    if pilot:
        return list(PILOT_FILES)
    if all_files:
        # The frozen twelve via the manifest, never a directory listing — the
        # authoring directory holds the demoted reserve too.
        return [d.id for d in load_slate()]
    return files or []


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", action="append", help="file id; repeatable")
    ap.add_argument("--pilot", action="store_true",
                    help=f"the approved two-file pilot: {', '.join(PILOT_FILES)}")
    ap.add_argument("--all", action="store_true", help="the frozen twelve")
    ap.add_argument("--provider", default=None, choices=provider_names(),
                    help="per-run account override, as in src.game.run")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--yes", action="store_true",
                    help="accept the printed estimate and spend")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--report", action="store_true",
                    help="print the verdict table from recorded results; $0, no calls")
    return ap


def print_report(out_dir: Path) -> int:
    """The Arm A verdict table, from the records on disk. $0, no network."""
    paths = sorted(out_dir.glob("*.json"))
    if not paths:
        print(f"no sensitivity records in {out_dir}")
        return 1
    print(f"{'file':<28} {'diff':<8} {'verdict':<11} "
          f"{'open FOR':>8} {'variant deltas and flips'}")
    for path in paths:
        record = json.loads(path.read_text())
        deltas = "  ".join(
            f"{vid}: FOR {v['for_delta_vs_opening']:+d} "
            f"({v['members_flipped']} flipped, {v['flip_share']:.1%})"
            for vid, v in record["variants"].items()
        )
        print(f"{record['file']:<28} {record['difficulty']:<8} "
              f"{record['verdict']:<11} {record['opening_counts']['FOR']:>8} {deltas}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report:
        return print_report(Path(args.out_dir))
    load_env()
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    provider = get_provider()
    print(f"provider: {provider.name} ({provider.resolve_base_url()}), "
          f"model {provider.resolve_model()!r}")

    file_ids = _resolve(args.file, args.pilot, args.all)
    if not file_ids:
        print("nothing to run: give --file, --pilot or --all")
        return 1

    out_dir = Path(args.out_dir)
    store = ProfileStore()
    try:
        config = EngineConfig(
            set="pilot", deliberate=False, concurrency=args.concurrency
        )
        prices, balance = account_snapshot()

        planned = []
        total = 0.0
        for file_id in file_ids:
            definition = load_definition(FILES_DIR / f"{file_id}.json")
            variants_record = load_variants(file_id)
            texts = _texts_for(definition, store.conn, variants_record)
            est = estimate_file(
                definition, texts, store, prices=prices, balance=balance
            )
            total += est["cost_usd"]
            planned.append((definition, variants_record, est))
            print(
                f"{file_id:<28} {len(texts)} texts x {est['seats']} members "
                f"= {est['calls']:,} calls  ~{est['avg_prompt_tokens']:,} "
                f"tokens/prompt  ${est['cost_usd']:.3f}"
            )
            if est["verdict"].share is not None:
                print(
                    f"  share of {est['verdict'].basis}: "
                    f"{est['verdict'].share:.1%} (hard limit {balance_gate():.0%})"
                )
            print(f"  calibration: {est['calibration']}")

        print(f"\nTOTAL over {len(planned)} file(s): ${total:,.2f}")
        # One gate per invocation, on this invocation's whole spend — the
        # approval's slicing is done by invoking per file, not by weakening
        # the gate.
        verdict = check_spend(total, balance)
        if not verdict.allowed:
            print("\nSTOPPING. " + verdict.reason)
            return 2 if args.yes else 0
        if not args.yes:
            print("\nStopping: no calls made. Re-run with --yes to accept this estimate.")
            return 0

        client = OpenRouterClient()
        out_dir.mkdir(parents=True, exist_ok=True)
        for definition, variants_record, est in planned:
            record = run_file(definition, variants_record, store, config, client)
            record["estimated_usd"] = est["cost_usd"]
            path = out_dir / f"{definition.id}.json"
            path.write_text(json.dumps(record, indent=1) + "\n")
            deltas = ", ".join(
                f"{vid}: FOR {v['for_delta_vs_opening']:+d}, "
                f"{v['members_flipped']} flipped ({v['flip_share']:.1%})"
                for vid, v in record["variants"].items()
            )
            print(f"{definition.id:<28} {record['verdict']:<10} {deltas}")
            print(f"  written to {path}")
        print(render_actual(client, estimated_usd=total))
        return 0
    except FatalLLMError as exc:
        print(f"\nFATAL: {exc}", file=sys.stderr)
        return 3
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
