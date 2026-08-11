"""Tests for `src.engine.chamber` — the chamber tally and its $0 replay proof.

Two halves.

The **arithmetic** half is pure and runs anywhere: `tally()` over hand-built
positions, the majority rules, the abstention treatment, the roster queries.

The **replay** half is the end-to-end proof the calibration asks for, and it is
machine-local: it re-runs one real vote from the calibration sample through
`chamber_vote()` with the bill context byte-identical to the one the frozen
deliberation run sent, so all ~725 calls come back from the on-disk response
cache. It then asserts three things — that the run reported zero dollars, that
every per-MEP prediction equals the frozen one, and that the tally equals what
the frozen predictions CSV implies.

The network is blocked at the socket layer before anything is constructed, so a
cache miss cannot become a paid call: it raises. That is the point of running the
proof this way rather than trusting a flag.

The frozen *deliberation* run is the reference, not the single-prompt one. A
later commit added two lines to the MEP profile after the single-prompt run was
recorded, so its prompts do not match any current code and it cannot replay; the
deliberation run replays exactly. The *delegation* run cannot be used either —
the party matcher was fixed after it, so replaying it produces different
delegation stances, different member prompts, and cache misses that would cost
money.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.data.paths import DATA
from src.engine.chamber import (
    ABSOLUTE_MAJORITY, CHAMBER_SEATS, GroupTally, Roster, chamber_vote,
    seated_roster, tally,
)
from src.evals.metrics import BIG_SPLIT_THRESHOLD, big_split_cells
from tests.conftest import needs_db

PRED_DIR = DATA / "predictions"

#: The frozen deliberation run on the calibration sample, replayed here at $0.
FROZEN_DELIB = PRED_DIR / "agent_pilot_delib.csv"


# ---------------------------------------------------------------- arithmetic


def _roster(pairs, absent=()) -> Roster:
    """A roster from (member_id, group_code) pairs. Country is irrelevant here."""
    return Roster(
        anchor_vote_id=1,
        vote_date="2025-01-01",
        members=tuple(
            {"member_id": m, "group_code": g, "country_code": "DE"} for m, g in pairs
        ),
        absent=frozenset(absent),
    )


def test_abstentions_are_counted_but_do_not_decide():
    """The whole abstention contract, in one case.

    100 for, 90 against, 400 abstaining: the text carries. Abstentions are cast
    votes and appear in the tally; they are not *votes cast* in the Rule 178
    sense and are excluded from the majority test.
    """
    members = (
        [(i, "EPP") for i in range(100)]
        + [(1000 + i, "SD") for i in range(90)]
        + [(2000 + i, "RENEW") for i in range(400)]
    )
    positions = {
        **{i: "FOR" for i in range(100)},
        **{1000 + i: "AGAINST" for i in range(90)},
        **{2000 + i: "ABSTENTION" for i in range(400)},
    }
    counts, _, _ = tally(positions, _roster(members))
    assert counts == {"FOR": 100, "AGAINST": 90, "ABSTENTION": 400}
    assert counts["FOR"] > counts["AGAINST"]          # passed_cast_majority
    assert counts["FOR"] + counts["AGAINST"] == 190   # votes_cast
    assert sum(counts.values()) == 590                # cast


def test_the_absolute_majority_threshold_is_361_of_720():
    assert CHAMBER_SEATS == 720
    assert ABSOLUTE_MAJORITY == 361
    assert ABSOLUTE_MAJORITY == CHAMBER_SEATS // 2 + 1


def test_a_member_left_out_of_the_positions_did_not_vote():
    """DID_NOT_VOTE is the absence of a position, never a value."""
    roster = _roster([(1, "EPP"), (2, "EPP"), (3, "EPP")], absent=[3])
    counts, by_group, _ = tally({1: "FOR", 2: "FOR"}, roster)
    assert counts == {"FOR": 2, "AGAINST": 0, "ABSTENTION": 0}
    assert by_group["EPP"].seats == 3
    assert by_group["EPP"].did_not_vote == 1
    assert roster.present == [
        {"member_id": 1, "group_code": "EPP", "country_code": "DE"},
        {"member_id": 2, "group_code": "EPP", "country_code": "DE"},
    ]


def test_a_position_outside_the_three_is_refused_not_dropped():
    """Passing DID_NOT_VOTE as a value would silently deflate the tally."""
    with pytest.raises(ValueError, match="DID_NOT_VOTE"):
        tally({1: "DID_NOT_VOTE"}, _roster([(1, "EPP")]))


def test_group_tallies_use_the_canonical_tie_break():
    """FOR > AGAINST > ABSTENTION, from `evals.tiebreak`, not `max(set(...))`."""
    roster = _roster([(1, "EPP"), (2, "EPP")])
    _, by_group, _ = tally({1: "FOR", 2: "AGAINST"}, roster)
    assert by_group["EPP"].modal_position == "FOR"

    _, by_group, _ = tally({1: "AGAINST", 2: "ABSTENTION"}, roster)
    assert by_group["EPP"].modal_position == "AGAINST"


def test_big_splits_match_the_frozen_metric_over_the_same_rows():
    """`tally`'s count is `big_split_cells`'s count. Two code paths, one answer."""
    members = (
        [(i, "EPP") for i in range(10)]
        + [(100 + i, "SD") for i in range(10)]
        + [(200 + i, "NI") for i in range(10)]
    )
    positions = {
        **{i: ("FOR" if i < 7 else "AGAINST") for i in range(10)},        # 30% off
        **{100 + i: ("FOR" if i < 9 else "AGAINST") for i in range(10)},  # 10% off
        **{200 + i: ("FOR" if i < 5 else "AGAINST") for i in range(10)},  # NI, ignored
    }
    roster = _roster(members)
    _, by_group, big = tally(positions, roster)
    assert big == 1
    assert by_group["EPP"].big_split and not by_group["SD"].big_split
    assert not by_group["NI"].big_split

    groups = {m["member_id"]: m["group_code"] for m in roster.members}
    frame = pd.DataFrame(
        [
            {"vote_id": 1, "group_code": groups[m], "predicted_position": p}
            for m, p in positions.items()
        ]
    )
    assert big_split_cells(frame, "predicted_position") == big


def test_an_empty_group_has_no_line_and_is_not_a_split():
    roster = _roster([(1, "EPP")], absent=[1])
    _, by_group, big = tally({}, roster)
    assert by_group["EPP"].modal_position is None
    assert by_group["EPP"].off_line_share == 0.0
    assert big == 0


def test_the_threshold_is_the_standing_twenty_percent():
    assert BIG_SPLIT_THRESHOLD == 0.20
    roster = _roster([(i, "EPP") for i in range(10)])
    at = {i: ("FOR" if i < 8 else "AGAINST") for i in range(10)}
    over = {i: ("FOR" if i < 7 else "AGAINST") for i in range(10)}
    assert tally(at, roster)[2] == 0
    assert tally(over, roster)[2] == 1


def test_a_groupless_vote_row_tallies_as_non_attached():
    """A member between groups on the vote day carries no group code on the
    row (one real case: member 257122 on vote 184191). That is a non-attached
    seat, not a crash: tally() maps it to NI, where the big-split exclusion
    already ignores it. Discovered by the first v2.1 sensitivity read of that
    roster, which died in sorted() on the None."""
    roster = _roster([(1, "EPP"), (2, None), (3, "EPP")])
    counts, by_group, big_splits = tally(
        {1: "FOR", 2: "AGAINST", 3: "FOR"}, roster
    )
    assert counts == {"FOR": 2, "AGAINST": 1, "ABSTENTION": 0}
    assert by_group["NI"].counts["AGAINST"] == 1
    assert by_group["NI"].seats == 1
    assert big_splits == 0


def test_group_tally_is_frozen():
    t = GroupTally("EPP", 1, {"FOR": 1, "AGAINST": 0, "ABSTENTION": 0}, 0, "FOR", 0, 0.0, False)
    with pytest.raises(Exception):
        t.seats = 2  # type: ignore[misc]


# ---------------------------------------------------------------- the roster


@pytest.fixture(scope="module")
def conn():
    from tests.conftest import skip_without_db

    skip_without_db()
    from src.evals.common import connect

    c = connect()
    yield c
    c.close()


@pytest.fixture(scope="module")
def pilot_vote_id() -> int:
    from src.evals.select_sets import read_set

    return int(list(read_set("pilot"))[0]["vote_id"])


def test_seated_roster_by_vote_id(conn, pilot_vote_id):
    roster = seated_roster(conn, vote_id=pilot_vote_id)
    assert roster.anchor_vote_id == pilot_vote_id
    assert len(roster.members) > 600
    assert roster.absent == frozenset()
    assert set(roster.members[0]) == {"member_id", "group_code", "country_code"}
    ids = [m["member_id"] for m in roster.members]
    assert ids == sorted(ids)


def test_seated_roster_by_date_resolves_to_a_real_vote(conn, pilot_vote_id):
    """A date has no seating of its own; the last roll call up to it does."""
    anchor = seated_roster(conn, vote_id=pilot_vote_id)
    by_date = seated_roster(conn, on_date=anchor.vote_date)
    assert by_date.vote_date == anchor.vote_date
    assert by_date.anchor_vote_id >= pilot_vote_id  # same day, possibly a later vote


def test_seated_roster_needs_exactly_one_anchor(conn, pilot_vote_id):
    with pytest.raises(ValueError):
        seated_roster(conn)
    with pytest.raises(ValueError):
        seated_roster(conn, vote_id=pilot_vote_id, on_date="2024-09-18")


def test_seated_roster_refuses_an_unknown_vote(conn):
    with pytest.raises(LookupError):
        seated_roster(conn, vote_id=-1)


def test_with_absent_leaves_the_original_alone(conn, pilot_vote_id):
    roster = seated_roster(conn, vote_id=pilot_vote_id)
    first = int(roster.members[0]["member_id"])
    reduced = roster.with_absent([first])
    assert roster.absent == frozenset()
    assert reduced.absent == {first}
    assert len(reduced.present) == len(roster.present) - 1


# ---------------------------------------------------------------- the $0 replay


@pytest.fixture(scope="module")
def replay():
    """One real pilot vote through `chamber_vote`, entirely from the cache.

    Network blocked at the socket layer first, so a miss raises rather than
    spends. Module-scoped: it builds a `ProfileStore` (~1.1m history rows).
    """
    if not FROZEN_DELIB.exists():  # pragma: no cover - recorded runs are machine-local
        pytest.skip(f"{FROZEN_DELIB} is not present")
    if not os.environ.get("OPENROUTER_MODEL_NAME") and not (DATA.parent / ".env").exists():
        pytest.skip("no model configured; the client cannot be constructed")

    from src.evals import offline

    offline.block_network()

    from src.agents.context import build_bill_context, primary_area
    from src.agents.llm import OpenRouterClient
    from src.agents.profile import ProfileStore
    from src.engine import EngineConfig
    from src.evals.select_sets import read_set

    vote_id = int(list(read_set("pilot"))[0]["vote_id"])
    store = ProfileStore(exclude_vote_ids={int(r["vote_id"]) for r in read_set("dev")})
    try:
        bill = build_bill_context(
            dict(store.conn.execute(
                "SELECT * FROM votes WHERE id = ?", (vote_id,)
            ).fetchone()),
            conn=store.conn,
            max_chars=6000,
            include_vote_day_summary=True,
        )
        roster = seated_roster(store.conn, vote_id=vote_id)
        client = OpenRouterClient(use_cache=True)
        # Exactly the frozen deliberation pilot's settings. Any difference here
        # changes a prompt, misses the cache, and turns a free test into a bill.
        config = EngineConfig(set="pilot", deliberate=True)
        result = chamber_vote(
            bill, roster, config,
            client=client, store=store, conn=store.conn,
            area=primary_area(store.conn, vote_id),
        )
        yield vote_id, result, client
    finally:
        store.close()


@pytest.fixture(scope="module")
def frozen_rows(replay):
    vote_id, _, _ = replay
    rows = pd.read_csv(FROZEN_DELIB)
    return rows[rows["vote_id"] == vote_id]


def test_the_replay_spent_nothing(replay):
    """Condition 1: zero dollars, every call served from disk."""
    _, _, client = replay
    usage = client.usage.as_dict()
    assert usage["reported_cost"] == 0.0, usage
    assert usage["calls"] == usage["cache_hits"], usage
    assert usage["prompt_tokens"] == 0, usage
    assert usage["errors"] == 0, usage


def test_the_replay_reproduces_every_frozen_prediction(replay, frozen_rows):
    """Condition 2: per-MEP predictions equal the frozen pilot's, member for member."""
    _, result, _ = replay
    frozen = dict(zip(frozen_rows["member_id"].astype(int),
                      frozen_rows["predicted_position"]))
    assert len(frozen) > 600, "the frozen slice is empty; the vote id did not match"
    assert set(result.positions) == set(frozen)
    differing = {m: (frozen[m], p) for m, p in result.positions.items() if frozen[m] != p}
    assert differing == {}, differing


def test_the_replay_tally_equals_what_the_frozen_csv_implies(replay, frozen_rows):
    """Condition 3: the counts, the majority rules and the big splits all follow."""
    _, result, _ = replay
    expected = frozen_rows["predicted_position"].value_counts().to_dict()
    assert result.counts == {p: expected.get(p, 0) for p in result.counts}
    assert result.cast == len(frozen_rows)
    assert result.did_not_vote == result.seats - result.cast
    assert result.votes_cast == result.counts["FOR"] + result.counts["AGAINST"]
    assert result.passed_361 == (result.counts["FOR"] >= ABSOLUTE_MAJORITY)
    assert result.passed_cast_majority == (result.counts["FOR"] > result.counts["AGAINST"])

    joined = result.frame()[["vote_id", "member_id", "group_code"]].merge(
        frozen_rows, on=["vote_id", "member_id"]
    )
    assert result.big_split_cells == big_split_cells(joined, "predicted_position")


def test_the_replay_asked_the_whole_chamber_plus_one_call_per_group(replay):
    """725 calls on this vote: 717 seats and 8 group lines. NI never deliberates."""
    _, result, client = replay
    seated_groups = {m["group_code"] for m in result.roster.members} - {"NI"}
    assert client.usage.calls == len(result.roster.members) + len(seated_groups)
    assert set(result.simulation.group_lines) == seated_groups


def test_the_replay_attempted_no_network(replay, request):
    """Delta-based on purpose: `offline.attempts()` accumulates for the life of
    the process and other suites deliberately attempt (blocked) connections, so
    asserting the global list is empty made this test pass or fail on
    collection order — the exact trap the cost suite's own docstring names.
    The replay fixture is module-scoped and runs at first use, so what this can
    honestly assert is that the guard is installed and that everything this
    module does after the replay adds no attempts."""
    from src.evals import offline

    assert offline.is_blocked()
    before = len(offline.attempts())
    request.getfixturevalue("replay")
    assert offline.attempts()[before:] == [], offline.attempts()[before:]


# ------------------------------------------------- announced stances, offline


class _StubClient:
    """A client that answers FOR and counts calls. No network, no cache, no cost."""

    def __init__(self):
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_tokens=400, **extra):
        from src.agents.llm import LLMResponse

        self.calls += 1
        return LLMResponse(
            text='{"position": "FOR", "reason": "stub"}',
            from_cache=False,
            model_used="stub",
        )


def test_announced_stances_replace_the_group_line_call(conn, pilot_vote_id):
    """A supplied stance is used verbatim and costs no group call."""
    from src.agents.context import build_bill_context
    from src.agents.profile import ProfileStore
    from src.engine import EngineConfig

    store = ProfileStore(manifesto_chars=0)
    try:
        bill = build_bill_context(
            dict(store.conn.execute(
                "SELECT * FROM votes WHERE id = ?", (pilot_vote_id,)
            ).fetchone()),
            conn=store.conn,
        )
        roster = seated_roster(store.conn, vote_id=pilot_vote_id)
        # Two members only: this is about the seam, not about the chamber.
        small = Roster(
            anchor_vote_id=roster.anchor_vote_id,
            vote_date=roster.vote_date,
            members=tuple(
                m for m in roster.members if m["group_code"] in ("EPP", "SD")
            )[:2],
        )
        stances = {m["group_code"]: "AGAINST" for m in small.members}
        client = _StubClient()
        result = chamber_vote(
            bill, small, EngineConfig(set="pilot", deliberate=True, concurrency=1),
            client=client, store=store, conn=store.conn,
            announced_stances=stances,
        )
        assert client.calls == len(small.members), "a group line was called for anyway"
        assert result.simulation.stats.group_calls == 0
        assert {c: gl.position for c, gl in result.simulation.group_lines.items()} == stances
        assert result.counts["FOR"] == len(small.members)
    finally:
        store.close()


def test_announced_stances_without_deliberation_are_refused(conn, pilot_vote_id):
    """Silently ignoring them would be a scenario that did not run."""
    from src.agents.context import BillContext
    from src.engine import EngineConfig

    bill = BillContext(
        vote_id=pilot_vote_id, vote_date=__import__("datetime").date(2024, 9, 18),
        title="t", procedure_reference=None, procedure_type=None,
        policy_areas=[], summary="s",
    )
    with pytest.raises(ValueError, match="deliberate"):
        chamber_vote(
            bill, _roster([(1, "EPP")]), EngineConfig(set="pilot"),
            client=_StubClient(), store=None, conn=conn,
            announced_stances={"EPP": "FOR"},
        )


@needs_db
def test_an_unknown_stance_is_refused():
    from src.agents.context import BillContext
    from src.agents.profile import ProfileStore
    from src.engine import EngineConfig

    store = ProfileStore(manifesto_chars=0)
    try:
        bill = BillContext(
            vote_id=1, vote_date=__import__("datetime").date(2024, 9, 18),
            title="t", procedure_reference=None, procedure_type=None,
            policy_areas=[], summary="s",
        )
        with pytest.raises(ValueError, match="expected one of"):
            chamber_vote(
                bill, _roster([(1, "EPP")]),
                EngineConfig(set="pilot", deliberate=True),
                client=_StubClient(), store=store, conn=store.conn,
                announced_stances={"EPP": "MAYBE"},
            )
    finally:
        store.close()
