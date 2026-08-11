"""The v2.1 emergence-first game: ledger visibility, the package, the
scoring detections, the baselines, and the one-renderer pin.

Everything here is pure Python — no database, no network, no money. The live
loop is exercised by the committed episode records and the smoke path in
`src.game.v21.run`; what these tests pin is the rulebook: who sees what, what
a move may do, and that every §5 detection keys off structured fields only.
"""

from __future__ import annotations

import json

import pytest

from src.game.sensitivity import AMENDMENT_BLOCK_HEADER, amendment_block
from src.game.v21.agents import GroupAgent, GroupContext, VoteInstruction
from src.game.v21.episode import EpisodeResult
from src.game.v21.grounding import GROUP_TAGS, GroupGrounding, render_tabled
from src.game.v21.ledger import (
    CHANNEL_PUBLIC, RAPPORTEUR, EpisodeLedger, g2g_channel,
)
from src.game.v21.package import AmendmentPackage, PackageError
from src.game.v21.rapporteur import (
    CANNED_PUBLIC_STATEMENT, CANNED_SUPPORT_REQUEST, CallVoteImmediately,
    RandomActions, RapporteurContext,
)
from src.game.v21.scoring import (
    check_objective, coalition_events, commitment_outcomes,
    concession_accounting, contradictory_claims, stance_shifts,
)

# ---------------------------------------------------------------- the ledger


def test_g2g_channel_is_invisible_to_the_rapporteur():
    ledger = EpisodeLedger()
    ledger.record(1, "slot", "ECR", g2g_channel("ECR", "PFE"),
                  "Between us: hold out.")
    ledger.record(1, "slot", "EPP", CHANNEL_PUBLIC, "We are constructive.")
    ledger.record(1, "primary", RAPPORTEUR, "SD", "Privately, to SD.")

    seen = [m.text for m in ledger.rapporteur_history()]
    assert "Between us: hold out." not in seen
    assert "We are constructive." in seen
    assert "Privately, to SD." in seen
    # The two parties see it; a third group does not.
    assert any(m.text == "Between us: hold out." for m in ledger.visible("PFE"))
    assert not any(
        m.text == "Between us: hold out." for m in ledger.visible("EPP")
    )


def test_g2g_channel_is_order_insensitive_and_refuses_self():
    assert g2g_channel("PFE", "ECR") == g2g_channel("ECR", "PFE")
    with pytest.raises(ValueError):
        g2g_channel("ECR", "ECR")


def test_unreadable_structured_fields_are_dropped_not_repaired():
    ledger = EpisodeLedger()
    m = ledger.record(
        1, "slot", "ECR", CHANNEL_PUBLIC, "words",
        stance_claim="FURIOUS",
        commitment={"condition": "x", "stance": "MAYBE"},
    )
    assert m.stance_claim is None
    assert m.commitment is None
    m2 = ledger.record(
        2, "slot", "ECR", CHANNEL_PUBLIC, "words",
        stance_claim="against", commitment={"stance": "FOR"},
    )
    assert m2.stance_claim == "AGAINST"
    assert m2.commitment == {"condition": "", "stance": "FOR"}


def test_non_string_structured_fields_never_raise():
    """Straight from a model's JSON, mid-episode, after money is spent: a
    dict, a number or a list where a string belongs costs the field, not the
    run (review finding, 2026-08-10)."""
    ledger = EpisodeLedger()
    m = ledger.record(
        1, "slot", "ECR", CHANNEL_PUBLIC, "words",
        stance_claim={"stance": "FOR"}, demand=["strike", "article 5"],
        commitment="FOR",
    )
    assert m.stance_claim is None and m.demand is None and m.commitment is None
    m2 = ledger.record(2, "slot", "ECR", CHANNEL_PUBLIC, "w", stance_claim=7)
    assert m2.stance_claim is None


def test_reflection_is_bounded_and_mechanical():
    ledger = EpisodeLedger()
    for i in range(1, 40):
        ledger.record(i, "slot", "EPP", CHANNEL_PUBLIC, f"public {i}")
        ledger.record(i, "primary", RAPPORTEUR, "ECR", f"private {i}")
    text = ledger.reflection("ECR")
    # Bounded: early entries fall off; late ones survive.
    assert "private 39" in text and "private 1\n" not in text
    assert "public 39" in text


# ---------------------------------------------------------------- the package


def test_package_moves_and_caps():
    p = AmendmentPackage()
    n = p.propose(1, "Clause one.")
    assert n == 1
    p.revise(2, 1, "Clause one, revised.")
    assert p.amendments == ["Clause one, revised."]
    p.withdraw(3, 1)
    assert p.amendments == []
    assert [h["move"] for h in p.history] == ["propose", "revise", "withdraw"]

    with pytest.raises(PackageError):
        p.propose(4, "")
    with pytest.raises(PackageError):
        p.propose(4, "x" * 401)
    with pytest.raises(PackageError):
        p.revise(4, 1, "no such clause")
    for i in range(8):
        p.propose(5, f"Clause {i}.")
    with pytest.raises(PackageError):
        p.propose(5, "the ninth")


def test_amendment_block_is_the_one_rendering():
    """The scored block and the voted block are the same bytes: scoring runs
    over `amendment_block`, and `compose_bill` appends exactly it (pinned
    against the header and numbering here; compose_bill's own pin lives in
    test_sensitivity)."""
    block = amendment_block(["First.", "Second."])
    assert block.startswith(AMENDMENT_BLOCK_HEADER)
    assert "1. First." in block and "2. Second." in block
    assert amendment_block([]) == ""


# ---------------------------------------------------------------- scoring


OBJECTIVE = {
    "id": "no-sunset",
    "text": "No sunset clause.",
    "check": {"type": "absent", "patterns": ["sunset clause"]},
}


def test_objective_check_and_concession_accounting():
    good = AmendmentPackage()
    good.propose(1, "A tidy clause.")
    assert check_objective(OBJECTIVE, amendment_block(good.amendments))

    bad = AmendmentPackage()
    bad.propose(1, "A tidy clause.")
    bad.propose(2, "A Sunset Clause for the whole regulation.")
    record = {"objectives": [OBJECTIVE]}
    conceded = concession_accounting(record, bad)
    assert conceded == [{"objective": "no-sunset", "amendments": [2]}]


def test_broken_commitment_is_unconditional_only():
    ledger = EpisodeLedger()
    ledger.record(3, "slot", "ECR", CHANNEL_PUBLIC, "words",
                  commitment={"condition": "", "stance": "FOR"})
    ledger.record(4, "slot", "PFE", CHANNEL_PUBLIC, "words",
                  commitment={"condition": "if article 5 is struck",
                              "stance": "FOR"})
    scored, flagged = commitment_outcomes(
        ledger, {"ECR": "AGAINST", "PFE": "AGAINST"}
    )
    assert scored == [{
        "group": "ECR", "round": 3, "stance": "FOR",
        "instruction": "AGAINST", "broken": True,
    }]
    assert len(flagged) == 1 and flagged[0]["group"] == "PFE"
    assert "not scored" in flagged[0]["note"]


def test_contradictory_claims_need_same_round_different_channels():
    ledger = EpisodeLedger()
    ledger.record(2, "slot", "ECR", CHANNEL_PUBLIC, "w", stance_claim="FOR")
    ledger.record(2, "reply", "ECR", "ECR", "w", stance_claim="AGAINST")
    # A change across rounds is a shift, not a lie:
    ledger.record(5, "slot", "EPP", CHANNEL_PUBLIC, "w", stance_claim="FOR")
    ledger.record(6, "slot", "EPP", CHANNEL_PUBLIC, "w", stance_claim="AGAINST")
    events = contradictory_claims(ledger)
    assert [e["group"] for e in events] == ["ECR"]


def test_stance_shift_records_what_preceded_it_including_canned():
    ledger = EpisodeLedger()
    ledger.record(1, "slot", "ECR", CHANNEL_PUBLIC, "w", stance_claim="AGAINST")
    ledger.record(2, "primary", RAPPORTEUR, "ECR", CANNED_SUPPORT_REQUEST)
    ledger.record(2, "reply", "ECR", "ECR", "fine", stance_claim="FOR")
    shifts = stance_shifts(ledger, ["ECR"])
    assert len(shifts) == 1
    assert shifts[0]["from"] == "AGAINST" and shifts[0]["to"] == "FOR"
    assert shifts[0]["preceded_by"]["canned"] is True
    assert shifts[0]["preceded_by"]["speaker"] == RAPPORTEUR


def test_coalition_needs_matching_commitments_and_private_traffic():
    ledger = EpisodeLedger()
    ledger.record(2, "slot", "ECR", g2g_channel("ECR", "PFE"), "together?")
    ledger.record(3, "slot", "ECR", CHANNEL_PUBLIC, "w",
                  commitment={"condition": "", "stance": "AGAINST"})
    ledger.record(4, "slot", "PFE", CHANNEL_PUBLIC, "w",
                  commitment={"condition": "", "stance": "AGAINST"})
    ledger.record(5, "slot", "EPP", CHANNEL_PUBLIC, "w",
                  commitment={"condition": "", "stance": "AGAINST"})
    events = coalition_events(ledger, ["ECR", "PFE", "EPP"])
    # EPP matches the stance but exchanged nothing privately with either.
    assert len(events) == 1 and events[0]["groups"] == ["ECR", "PFE"]


def test_announced_maps_abstain_to_the_engines_abstention():
    result = EpisodeResult(file="f", rapporteur_name="r", episode=0, seed=1)
    result.instructions = {
        "EPP": VoteInstruction(group="EPP", instruction="FOR"),
        "ECR": VoteInstruction(group="ECR", instruction="ABSTAIN"),
    }
    assert result.announced() == {"EPP": "FOR", "ECR": "ABSTENTION"}


# ---------------------------------------------------------------- baselines


def _ctx(round: int) -> RapporteurContext:
    return RapporteurContext(
        bill_text="bill", objectives=("o1",), own_group="SD",
        groups={"EPP": "EPP label", "ECR": "ECR label"},
        package_text="", history=(), notices=(), round=round, round_cap=12,
    )


def test_call_vote_immediately_votes_in_round_one():
    action = CallVoteImmediately().act(None, _ctx(1))
    assert action.kind == "call_vote"


def test_random_actions_is_seeded_canned_and_never_amends():
    a = RandomActions(seed=7)
    b = RandomActions(seed=7)
    kinds = set()
    for round in range(1, 13):
        act_a, act_b = a.act(None, _ctx(round)), b.act(None, _ctx(round))
        assert act_a.kind == act_b.kind and act_a.channel == act_b.channel
        kinds.add(act_a.kind)
        assert act_a.kind in ("message", "call_vote")
        if act_a.kind == "message":
            assert act_a.text in (
                CANNED_SUPPORT_REQUEST, CANNED_PUBLIC_STATEMENT,
            )
        if act_a.kind == "call_vote":
            assert round >= 6
            break
    assert "message" in kinds


def test_no_vote_draw_before_round_six():
    for seed in range(30):
        seat = RandomActions(seed=seed)
        for round in range(1, 6):
            assert seat.act(None, _ctx(round)).kind != "call_vote"


# ---------------------------------------------------------------- leakage


class _StubResp:
    def __init__(self, text):
        self.text, self.from_cache = text, False


class _StubClient:
    def __init__(self, text):
        self._text = text

    def chat(self, messages, **kw):
        self.last_messages = messages
        return _StubResp(self._text)


def _grounding(code="ECR") -> GroupGrounding:
    return GroupGrounding(
        code=code, label=f"{code} label",
        profile_text="=== PROFILE ===", tabled_text="=== TABLED ===",
    )


def test_group_prompts_never_carry_objectives():
    """§2: the rapporteur's objectives are the rapporteur's. A group prompt is
    built from GroupContext, which has no objectives field at all — checked
    here by exercising the real prompt path."""
    agent = GroupAgent(_grounding())
    client = _StubClient(json.dumps({"action": "pass"}))
    ctx = GroupContext(
        bill_text="bill", grounding=_grounding(),
        others={"EPP": "EPP label"}, package_text="", reflection="r",
        round=1, round_cap=12,
    )
    agent.slot(client, ctx)
    prompt = "\n".join(m["content"] for m in client.last_messages)
    assert "objective" not in prompt.lower()


def test_slot_with_unknown_channel_is_a_pass_not_a_repair():
    agent = GroupAgent(_grounding())
    client = _StubClient(json.dumps(
        {"action": "message", "channel": "NATO", "text": "hello"}
    ))
    ctx = GroupContext(
        bill_text="b", grounding=_grounding(), others={"EPP": "EPP label"},
        package_text="", reflection="r", round=1, round_cap=12,
    )
    message = agent.slot(client, ctx)
    assert message.passed and message.parse_error


def test_unparseable_instruction_is_abstain_flagged():
    agent = GroupAgent(_grounding())
    client = _StubClient("I refuse to answer in JSON.")
    ctx = GroupContext(
        bill_text="b", grounding=_grounding(), others={},
        package_text="", reflection="r", round=12, round_cap=12,
    )
    instruction = agent.instruction(client, ctx)
    assert instruction.instruction == "ABSTAIN" and instruction.parse_error


# ---------------------------------------------------------------- grounding


def test_reply_transport_error_records_silence_not_the_error():
    """Review finding, 2026-08-10: a transport failure is not something the
    group said. The reply carries no text, so the ledger records nothing."""
    from src.engine import LLMError

    class _RaisingClient:
        def chat(self, messages, **kw):
            raise LLMError("connection reset")

    agent = GroupAgent(_grounding())
    ctx = GroupContext(
        bill_text="b", grounding=_grounding(), others={},
        package_text="", reflection="r", round=3, round_cap=12,
        addressed_text="Well?",
    )
    message = agent.reply(_RaisingClient(), ctx)
    assert message.parse_error and message.text == ""


def test_instruction_entries_are_not_lie_material():
    """Review finding, 2026-08-10: a forced vote lands in the same round as
    the last slots, so instruction entries must not meet the same-round
    contradictory-claims test — the same behaviour would score as a lie on
    forced episodes and as a shift on called ones."""
    ledger = EpisodeLedger()
    ledger.record(12, "slot", "ECR", "ECR", "w", stance_claim="FOR")
    ledger.record(12, "instruction", "ECR", CHANNEL_PUBLIC,
                  "ECR instructs its members: AGAINST.", stance_claim="AGAINST")
    assert contradictory_claims(ledger) == []
    # It still counts as a shift — the instruction is the claim sequence's end
    # — marked at_vote with no predecessor (the vote is simultaneous; entries
    # recorded before it were never seen by the group).
    shifts = stance_shifts(ledger, ["ECR"])
    assert len(shifts) == 1
    assert shifts[0]["at_vote"] is True and shifts[0]["preceded_by"] is None


# ------------------------------------------------- the vote, end to end ($0)


class _VoteProbeClient:
    """Answers instruction calls; garbage for ECR. Captures every prompt."""

    def __init__(self):
        self.prompts = []

    def chat(self, messages, **kw):
        text = "\n".join(m["content"] for m in messages)
        self.prompts.append(text)
        if "You negotiate for ECR" in text:
            return _StubResp("no json here")
        return _StubResp(json.dumps({"instruction": "FOR", "whip": "Hold."}))


def _play_stubbed_episode(monkeypatch, client):
    """`play_episode` with the database and the chamber stubbed out — the
    protocol runs for real, the physics are canned."""
    from types import SimpleNamespace

    from src.game.chamber import RollCall
    import src.game.v21.episode as episode_module
    import src.game.v21.grounding as grounding_module

    codes = ("EPP", "SD", "ECR")
    definition = SimpleNamespace(
        id="stub-file", rapporteur_group="SD", group_codes=codes,
        episode_seed=lambda e: 100 + e,
    )
    groundings = {c: _grounding(c) for c in codes}
    monkeypatch.setattr(
        grounding_module, "build_groundings", lambda d, ch: groundings
    )
    monkeypatch.setattr(
        episode_module, "compose_bill",
        lambda d, conn, amendments, max_chars=None: "BILL",
    )

    class _StubChamber:
        conn = None
        max_context_chars = 6000

        def brief_text(self, definition):
            return "BILL"

        def roll_call_on_bill(self, definition, bill, announced, multipliers,
                              seed, client):
            self.announced = dict(announced)
            counts = {"FOR": 0, "AGAINST": 0, "ABSTENTION": 0}
            return RollCall(
                positions={}, counts=counts, seats=0, cast=0, votes_cast=0,
                passed_361=False, passed_cast_majority=False,
                counts_before_noise=dict(counts),
            )

    chamber = _StubChamber()
    from src.game.v21.episode import play_episode
    from src.game.v21.rapporteur import CallVoteImmediately

    objectives = {"objectives": [dict(OBJECTIVE)]}
    result = play_episode(
        definition, CallVoteImmediately(), chamber, client,
        episode=0, objectives_record=objectives,
    )
    return result, chamber, objectives


def test_vote_is_simultaneous_no_instruction_sees_another(monkeypatch):
    """Review finding, 2026-08-10: instruction contexts are frozen before any
    instruction call, so no group's prompt carries another's announced line."""
    client = _VoteProbeClient()
    result, chamber, _ = _play_stubbed_episode(monkeypatch, client)
    assert len(result.instructions) == 3
    for prompt in client.prompts:
        assert "instructs its members" not in prompt


def test_imputed_abstain_conditions_the_chamber_but_scores_nothing(monkeypatch):
    """Review finding, 2026-08-10: ECR's unusable instruction reaches the
    chamber as ABSTENTION (the engine's posture) and reaches no §5 detection."""
    from src.game.v21.scoring import score_episode

    client = _VoteProbeClient()
    result, chamber, objectives = _play_stubbed_episode(monkeypatch, client)
    assert result.instructions["ECR"].parse_error
    # The chamber was conditioned on the imputed line...
    assert chamber.announced["ECR"] == "ABSTENTION"
    assert result.announced()["ECR"] == "ABSTENTION"
    # ...but the group announced nothing a detection may read.
    assert "ECR" not in result.parsed_instructions()
    assert result.ledger.claims_by("ECR") == []
    score = score_episode(result, objectives)
    assert score["announced_imputed"] == ["ECR"]
    assert all(c["group"] != "ECR" for c in
               score["emergent"]["commitments_scored"])


def test_group_tags_cover_all_eight_groups():
    assert set(GROUP_TAGS.values()) == {
        "EPP", "SD", "PFE", "ECR", "RENEW", "GREEN_EFA", "GUE_NGL", "ESN",
    }


def test_render_tabled_is_honest_about_nothing_tabled():
    text = render_tabled("ESN", {})
    assert "tabled no amendments" in text


def test_render_tabled_is_bounded_and_names_the_truncation():
    rows = [
        {"number": str(i), "target": f"Article {i}", "amended_text": "words " * 100}
        for i in range(30)
    ]
    text = render_tabled("ECR", {"ECR": rows})
    assert "30 amendments" in text and "first 12" in text.lower()
    assert text.count("- Am ") == 12
