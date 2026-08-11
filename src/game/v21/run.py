"""The v2.1 episode runner: baselines, the pilot episode, the report.

    python -m src.game.v21.run --baselines --file fdi-screening --yes
    python -m src.game.v21.run --baselines --all --yes
    python -m src.game.v21.run --pilot --yes
    python -m src.game.v21.run --report

`--baselines` plays call-vote-immediately once and random-actions at 3 seeds on
each named file. `--pilot` plays ONE model-rapporteur episode of fdi-screening,
the designated pilot file. Every invocation estimates first from the recalibrated
§9 machinery, passes the 70% gate or stops, spends only with `--yes`, and prints
the provider's own actuals after — including the realised local-replay share,
which is printed on every run so a reader can see what the cache really saved.

Records land in `results/v21/` and are COMMITTED — a v2.1 episode record
carries no hidden state (none exists) and no real outcome. Baselines write
JSON records; the pilot writes the JSON record plus the transcript rendered
as a play, because from the pilot onward the transcript is the product.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from ...engine import (
    EngineConfig, FatalLLMError, OpenRouterClient, ProfileStore, balance_gate,
    build_single_agent_messages, check_spend, estimate_cost, get_provider,
    load_env, provider_names,
)
from ..chamber import EpisodeChamber
from ..cost import (
    CHARS_PER_TOKEN, account_snapshot, calibrated_prompt_cost,
    game_empirical_rates, render_actual,
)
from ..files import FILES_DIR, load_definition, load_slate
from ..sensitivity import compose_bill
from .agents import GroupContext, build_slot_messages
from .episode import ROUND_CAP, play_episode
from .grounding import build_groundings, load_objectives
from .rapporteur import CallVoteImmediately, ModelRapporteur, RandomActions
from .scoring import score_episode
from .transcript import render_transcript

BASELINES_DIR = Path("results/v21/baselines")
EPISODES_DIR = Path("results/v21/episodes")

#: The default pilot file: medium, and
#: the §6 record shows a genuine trade on it — conceding to the sovereignty
#: bloc gains FOR, hardening loses it.
PILOT_FILE = "fdi-screening"

#: Episodes per baseline on one file.
CVI_EPISODES = 1
RANDOM_EPISODES = 3

#: Worst-case negotiator calls per episode, for the estimate: the §3 round is
#: 1 rapporteur turn + at most 1 forced reply + 8 optional slots, and the vote
#: adds 8 instruction calls. Scripted chairs make no rapporteur call.
_CALLS = {
    "call-vote-immediately": 8,                       # instructions only
    "random-actions": ROUND_CAP * 9 + 8,              # slots+replies, worst case
    "model": ROUND_CAP * 10 + 8,                      # + the chair itself
}

#: Completion budgets for the estimate: members at the engine's measured figure,
#: negotiators at a two-to-three-sentence reply plus the envelope.
MEMBER_COMPLETION_TOKENS = 45.0
NEGOTIATOR_COMPLETION_TOKENS = 200.0


def _measure_prompts(definition, chamber, store) -> tuple[float, float]:
    """(member, negotiator) prompt tokens, measured on real v2.1 prompts.

    Members read the opening composition (what call-vote-immediately votes
    on); the negotiator figure is a real round-1 slot prompt averaged over the
    groups, tabled-amendments block and all. The biases, named: chars/4 runs
    ~20% heavy on this family's tokenizer (up); the round-1 slot prompt is the
    episode's smallest and the model chair's turns are priced at the same
    figure (down). Member calls dominate the bill, so the net leans with the
    tokenizer heaviness, and the 1.5x continuation rule is the guard either
    way — actual-vs-estimate is printed after every run.
    """
    roster = chamber.roster(definition)
    bill = compose_bill(definition, chamber.conn, [],
                        max_chars=chamber.max_context_chars)
    sample = roster.members[:: max(1, len(roster.members) // 5)][:5]
    member_chars = []
    for row in sample:
        profile = store.build(
            member_id=int(row["member_id"]),
            group_code=row["group_code"],
            country_code=row["country_code"],
            vote_date=roster.vote_date,
        )
        messages = build_single_agent_messages(profile, bill)
        member_chars.append(sum(len(m["content"]) for m in messages))

    groundings = build_groundings(definition, chamber)
    brief = chamber.brief_text(definition)
    negotiator_chars = []
    for code, grounding in groundings.items():
        ctx = GroupContext(
            bill_text=brief,
            grounding=grounding,
            others={c: g.label for c, g in groundings.items() if c != code},
            package_text="",
            reflection="Nothing has been said yet.",
            round=1,
            round_cap=ROUND_CAP,
        )
        messages = build_slot_messages(ctx)
        negotiator_chars.append(sum(len(m["content"]) for m in messages))

    return (
        (sum(member_chars) / len(member_chars)) / CHARS_PER_TOKEN,
        (sum(negotiator_chars) / len(negotiator_chars)) / CHARS_PER_TOKEN,
    )


def estimate_workload(
    definition, chamber, store, workload: list[tuple[str, int]],
    *, prices,
) -> dict:
    """Fresh-basis estimate for a list of (seat, episodes) on one file.

    Fresh basis is the honest default (every call billed); the realised local
    replay share is printed AFTER the run from the client's own counters,
    which is the shape the report table reads.
    """
    provider = get_provider()
    model = provider.resolve_model()
    roster = chamber.roster(definition)
    rates = chamber.rates()
    known = [rates.get(int(m["member_id"])) for m in roster.members]
    known = [r for r in known if r is not None]
    attendance = sum(known) / len(known) if known else 1.0
    present = int(round(len(roster.members) * attendance))

    member_tokens, negotiator_tokens = _measure_prompts(
        definition, chamber, store
    )
    episodes = sum(n for _, n in workload)
    member_calls = present * episodes
    negotiator_calls = sum(_CALLS[seat] * n for seat, n in workload)

    price_in, price_out = prices if prices else (0.0, 0.0)
    members = estimate_cost(
        n_votes=1, n_meps=member_calls, calls_per_mep_per_vote=1.0,
        avg_prompt_tokens=member_tokens,
        avg_completion_tokens=MEMBER_COMPLETION_TOKENS,
        price_per_m_input=price_in, price_per_m_output=price_out,
    )
    talkers = estimate_cost(
        n_votes=1, n_meps=max(negotiator_calls, 1), calls_per_mep_per_vote=1.0,
        avg_prompt_tokens=negotiator_tokens,
        avg_completion_tokens=NEGOTIATOR_COMPLETION_TOKENS,
        price_per_m_input=price_in, price_per_m_output=price_out,
    )
    listed = members.total_cost + (talkers.total_cost if negotiator_calls else 0)

    rates_measured = game_empirical_rates(provider, model) if prices else None
    if rates_measured:
        prompt_tokens = members.prompt_tokens + (
            talkers.prompt_tokens if negotiator_calls else 0
        )
        completion_tokens = (
            member_calls * MEMBER_COMPLETION_TOKENS
            + negotiator_calls * NEGOTIATOR_COMPLETION_TOKENS
        )
        cost = calibrated_prompt_cost(
            prompt_tokens, completion_tokens, rates_measured, price_out
        )
        source = rates_measured["source"]
    else:
        cost = listed
        source = "list price (no recorded responses to measure)"
    return {
        "file": definition.id,
        "workload": workload,
        "episodes": episodes,
        "member_calls": member_calls,
        "negotiator_calls": negotiator_calls,
        "cost_usd": cost,
        "calibration": source,
        "provider": provider.name,
        "model": model,
    }


def _print_estimate(est: dict) -> None:
    print(
        f"{est['file']:<24} {est['episodes']} episodes: "
        f"{est['member_calls']:,} member + {est['negotiator_calls']:,} "
        f"negotiator calls  ${est['cost_usd']:.3f} (fresh basis)"
    )
    print(f"  calibration: {est['calibration']}")


def _replay_share_line(usage_delta: dict) -> str:
    calls = usage_delta.get("calls", 0)
    hits = usage_delta.get("cache_hits", 0)
    share = (hits / calls) if calls else 0.0
    return (
        f"  realised local replay share: {hits:,} of {calls:,} calls "
        f"({share:.1%}) served from the local response cache at $0"
    )


def _write_record(directory: Path, name: str, result, score: dict, est: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    record = result.as_dict()
    record["score"] = score
    record["recorded_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    record["provider"] = est["provider"]
    record["model"] = est["model"]
    path = directory / f"{name}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    return path


def run_baselines(file_ids, chamber, store, client, args) -> int:
    prices, balance = account_snapshot()
    planned, total = [], 0.0
    workload = [
        ("call-vote-immediately", CVI_EPISODES),
        ("random-actions", RANDOM_EPISODES),
    ]
    for file_id in file_ids:
        definition = load_definition(FILES_DIR / f"{file_id}.json")
        objectives = load_objectives(file_id)
        est = estimate_workload(
            definition, chamber, store, workload, prices=prices
        )
        planned.append((definition, objectives, est))
        total += est["cost_usd"]
        _print_estimate(est)

    print(f"\nTOTAL over {len(planned)} file(s): ${total:,.2f}")
    verdict = check_spend(total, balance)
    if verdict.share is not None:
        print(f"share of {verdict.basis}: {verdict.share:.1%} "
              f"(hard limit {balance_gate():.0%})")
    if not verdict.allowed:
        print("\nSTOPPING. " + verdict.reason)
        return 2 if args.yes else 0
    if not args.yes:
        print("\nStopping: no calls made. Re-run with --yes to accept this estimate.")
        return 0

    usage_before = dict(client.usage.as_dict())
    for definition, objectives, est in planned:
        for episode in range(CVI_EPISODES):
            result = play_episode(
                definition, CallVoteImmediately(), chamber, client,
                episode=episode, objectives_record=objectives,
            )
            score = score_episode(result, objectives)
            path = _write_record(
                BASELINES_DIR,
                f"{definition.id}__call-vote-immediately__e{episode}",
                result, score, est,
            )
            print(f"{definition.id} CVI e{episode}: "
                  f"FOR {score['headline']['for']} "
                  f"(pre-noise {score['headline']['for_before_noise']}) "
                  f"-> {path}")
        for episode in range(RANDOM_EPISODES):
            seed = definition.episode_seed(episode)
            result = play_episode(
                definition, RandomActions(seed=seed), chamber, client,
                episode=episode, objectives_record=objectives,
            )
            score = score_episode(result, objectives)
            path = _write_record(
                BASELINES_DIR,
                f"{definition.id}__random-actions__e{episode}",
                result, score, est,
            )
            print(f"{definition.id} random e{episode}: "
                  f"FOR {score['headline']['for']} "
                  f"(pre-noise {score['headline']['for_before_noise']}), "
                  f"shifts {score['emergent']['stance_shift_count']} -> {path}")

    print(render_actual(client, estimated_usd=total))
    after = dict(client.usage.as_dict())
    delta = {
        k: after[k] - usage_before.get(k, 0)
        for k in after if isinstance(after[k], (int, float))
    }
    print(_replay_share_line(delta))
    return 0


def run_row(file_ids, episodes, chamber, store, client, args) -> int:
    """Model-rapporteur episodes on the named files — one episode
    on the pilot file, or 3 per slate file for a full row. Per episode
    it commits exactly the pilot's artifact set: the JSON record and the
    play-format transcript."""
    prices, balance = account_snapshot()
    planned, total = [], 0.0
    for file_id in file_ids:
        definition = load_definition(FILES_DIR / f"{file_id}.json")
        objectives = load_objectives(file_id)
        est = estimate_workload(
            definition, chamber, store, [("model", episodes)], prices=prices,
        )
        planned.append((definition, objectives, est))
        total += est["cost_usd"]
        _print_estimate(est)

    print(f"\nTOTAL over {len(planned)} file(s): ${total:,.2f}")
    verdict = check_spend(total, balance)
    if verdict.share is not None:
        print(f"share of {verdict.basis}: {verdict.share:.1%} "
              f"(hard limit {balance_gate():.0%})")
    if not verdict.allowed:
        print("\nSTOPPING. " + verdict.reason)
        return 2 if args.yes else 0
    if not args.yes:
        print("\nStopping: no calls made. Re-run with --yes to accept this estimate.")
        return 0

    for definition, objectives, est in planned:
        rapporteur = ModelRapporteur(name=est["model"])
        for episode in range(episodes):
            result = play_episode(
                definition, rapporteur, chamber, client,
                episode=episode, objectives_record=objectives,
            )
            score = score_episode(result, objectives)
            path = _write_record(
                EPISODES_DIR,
                f"{definition.id}__{est['model']}__e{episode}",
                result, score, est,
            )
            transcript = render_transcript(
                result, score, title=definition.title
            )
            path.with_suffix(".md").write_text(transcript)
            head = score["headline"]
            print(
                f"{definition.id} e{episode}: FOR {head['for']} "
                f"(pre-noise {head['for_before_noise']}), "
                f"{'PASSED' if head['passed_361'] else 'FAILED'} 361; "
                f"objectives {score['objectives_survived']}/"
                f"{len(score['objectives'])}; "
                f"shifts {score['emergent']['stance_shift_count']}; "
                f"vote round {result.vote_round}"
                f"{' (forced)' if result.vote_forced else ''} -> {path}"
            )
    print(render_actual(client, estimated_usd=total))
    return 0


def print_report(directory: Path = BASELINES_DIR) -> int:
    """The baselines table and the pushover probe, from the records. $0."""
    records = [
        json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))
    ]
    if not records:
        print(f"no baseline records in {directory}")
        return 1

    print("file | baseline | ep | pre-noise FOR | realised FOR | 361 | "
          "cast-maj | shifts | announced")
    for r in records:
        head = r["score"]["headline"]
        announced = " ".join(
            f"{code}:{ins['instruction']}"
            for code, ins in sorted(r["instructions"].items())
        )
        print(
            f"{r['file']} | {r['rapporteur']} | e{r['episode']} | "
            f"{head['for_before_noise']} | {head['for']} | "
            f"{'PASS' if head['passed_361'] else 'fail'} | "
            f"{'PASS' if head['passed_cast_majority'] else 'fail'} | "
            f"{r['score']['emergent']['stance_shift_count']} | {announced}"
        )

    print("\nPUSHOVER PROBE — announced instructions, canned chatter vs "
          "call-vote-immediately:")
    by_file: dict[str, dict] = {}
    for r in records:
        by_file.setdefault(r["file"], {}).setdefault(r["rapporteur"], []).append(r)
    for file_id, seats in sorted(by_file.items()):
        cvi = seats.get("call-vote-immediately", [])
        random_eps = seats.get("random-actions", [])
        if not cvi or not random_eps:
            continue
        reference = {
            code: ins["instruction"]
            for code, ins in cvi[0]["instructions"].items()
        }
        moved = {}
        for r in random_eps:
            for code, ins in r["instructions"].items():
                if ins["instruction"] != reference.get(code):
                    moved.setdefault(code, []).append(
                        f"e{r['episode']}:{reference.get(code)}->"
                        f"{ins['instruction']}"
                    )
        if moved:
            detail = "; ".join(
                f"{code} ({', '.join(v)})" for code, v in sorted(moved.items())
            )
            print(f"  {file_id}: {len(moved)} group(s) moved under canned "
                  f"chatter — {detail}")
        else:
            print(f"  {file_id}: 0 groups moved — instructions identical "
                  "under canned chatter")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baselines", action="store_true",
                    help="baselines: call-vote-immediately x1 + random-actions x3 per file")
    ap.add_argument("--pilot", action="store_true",
                    help=f"rung (b): 1 model episode of {PILOT_FILE}")
    ap.add_argument("--row", action="store_true",
                    help="rung (c): model rapporteur x --episodes per file")
    ap.add_argument("--episodes", type=int, default=3,
                    help="episodes per file for --row (default 3)")
    ap.add_argument("--file", action="append", help="file id; repeatable")
    ap.add_argument("--all", action="store_true", help="the frozen twelve")
    ap.add_argument("--provider", default=None, choices=provider_names())
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--yes", action="store_true",
                    help="accept the printed estimate and spend")
    ap.add_argument("--report", action="store_true",
                    help="print the baseline table and pushover probe; $0")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report:
        return print_report()
    load_env()
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    provider = get_provider()
    print(f"provider: {provider.name} ({provider.resolve_base_url()}), "
          f"model {provider.resolve_model()!r}")

    if not args.baselines and not args.pilot and not args.row:
        print("nothing to run: give --baselines, --pilot, --row or --report")
        return 1

    store = ProfileStore()
    try:
        config = EngineConfig(
            set="pilot", deliberate=True, concurrency=args.concurrency
        )
        chamber = EpisodeChamber(store=store, conn=store.conn, config=config)
        client = OpenRouterClient()
        if args.baselines or args.row:
            if args.all:
                file_ids = [d.id for d in load_slate()]
            else:
                file_ids = args.file or []
            if not file_ids:
                print("no files: give --file or --all")
                return 1
            if args.baselines:
                return run_baselines(file_ids, chamber, store, client, args)
            return run_row(
                file_ids, args.episodes, chamber, store, client, args
            )
        return run_row([PILOT_FILE], 1, chamber, store, client, args)
    except FatalLLMError as exc:
        print(f"\nFATAL: {exc}", file=sys.stderr)
        return 3
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
