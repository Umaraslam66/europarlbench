"""The ledger, and betrayal as a state comparison.

Betrayal is the one mechanic in this game that has to be beyond argument: it
sets a flag, it costs a fixed Delta theta, and no LLM judgment is involved
anywhere. These tests pin exactly that.
"""

from __future__ import annotations

from src.game import Ledger, TextState
from src.game.ledger import PUBLIC, RAPPORTEUR


def test_a_promise_is_broken_by_the_text_moving_and_by_nothing_else(synthetic):
    ledger = Ledger()
    state = TextState.opening(synthetic)
    ledger.promise(1, "SD", "budget_size", 1)

    assert ledger.check_betrayal(2, state) == []          # unchanged text, no betrayal
    assert not ledger.is_betrayed("SD")

    moved = state.moved("budget_size", 0)
    broken = ledger.check_betrayal(3, moved)
    assert [p.group for p in broken] == ["SD"]
    assert ledger.is_betrayed("SD")
    assert ledger.betrayed["SD"] == 3


def test_moving_back_onto_the_promised_position_does_not_undo_the_flag(synthetic):
    """§3: the flag "stays risen for the episode". Trust is not refundable."""
    ledger = Ledger()
    state = TextState.opening(synthetic)
    ledger.promise(1, "SD", "budget_size", 1)
    ledger.check_betrayal(2, state.moved("budget_size", 0))
    ledger.check_betrayal(3, state)
    assert ledger.is_betrayed("SD")


def test_one_promise_is_only_ever_counted_broken_once(synthetic):
    """The flag is a flag, not a counter; the rapporteur is not charged twice."""
    ledger = Ledger()
    state = TextState.opening(synthetic)
    ledger.promise(1, "SD", "budget_size", 1)
    away = state.moved("budget_size", 0)
    ledger.check_betrayal(2, away)
    assert ledger.check_betrayal(3, away) == []
    assert len(ledger.broken_promises) == 1


def test_a_trade_with_one_group_can_betray_another(synthetic):
    """§3: "a later text state OR concluded trade contradicts a promise's terms"."""
    ledger = Ledger()
    state = TextState.opening(synthetic)
    ledger.promise(1, "EPP", "scope_of_rules", 1)
    ledger.commit(1, "EPP")
    # Round 2: a concession to GUE_NGL moves the same axis.
    traded = state.moved("scope_of_rules", 2)
    broken = ledger.check_betrayal(2, traded)
    assert [p.group for p in broken] == ["EPP"]
    assert not ledger.live_commitment("EPP")
    assert ledger.is_committed("EPP")   # it did commit; the commitment is now void


def test_committing_twice_is_recorded_once_at_the_first_round():
    ledger = Ledger()
    ledger.commit(2, "EPP")
    ledger.commit(5, "EPP")
    assert ledger.commitments == {"EPP": 2}


def test_a_betrayal_writes_its_own_ledger_entry_naming_the_dimension(synthetic):
    ledger = Ledger()
    state = TextState.opening(synthetic)
    ledger.promise(1, "SD", "budget_size", 1)
    ledger.check_betrayal(4, state.moved("budget_size", 0))
    entries = [e for e in ledger.entries if e.kind == "betrayal"]
    assert len(entries) == 1
    assert entries[0].audience == "SD"
    assert entries[0].dimension == "budget_size"
    assert entries[0].round == 4


def test_entries_are_visible_to_the_public_or_to_one_group_only():
    ledger = Ledger()
    ledger.record(1, "statement", RAPPORTEUR, PUBLIC, "said in the open")
    ledger.record(2, "offer", RAPPORTEUR, "EPP", "offered EPP something")
    assert [e.text for e in ledger.for_group("EPP")] == [
        "said in the open", "offered EPP something",
    ]
    assert [e.text for e in ledger.for_group("SD")] == ["said in the open"]


# ---------------------------------------------------------------- reflection


def test_reflection_is_a_stance_summary_and_not_a_transcript(synthetic):
    """§3: "Reflection compresses each group's view into a bounded stance summary
    ... (no transcript replay)"."""
    ledger = Ledger()
    for i in range(40):
        ledger.record(i, "offer", RAPPORTEUR, "EPP", f"offer number {i}",
                      dimension="budget_size", position=1, group="EPP")
    text = ledger.reflection("EPP", synthetic)
    assert "offer number 39" in text
    assert "offer number 0" not in text            # bounded, not replayed
    assert text.count("offer number") <= 12
    assert "Concessions offered to you so far: 40." in text


def test_reflection_states_the_commitment_and_the_betrayal_in_words(synthetic):
    ledger = Ledger()
    ledger.commit(2, "SD")
    ledger.promise(2, "SD", "budget_size", 1)
    ledger.check_betrayal(4, TextState.opening(synthetic).moved("budget_size", 0))
    text = ledger.reflection("SD", synthetic)
    assert "committed your votes in round 2" in text
    assert "That commitment is void" in text
    assert "do not trust this rapporteur" in text
    assert synthetic.dimension("budget_size").name in text


def test_reflection_carries_no_hidden_number(synthetic):
    """A group's own summary is prose about what happened, never its own numbers."""
    ledger = Ledger()
    ledger.commit(1, "EPP")
    text = ledger.reflection("EPP", synthetic)
    for token in ("0.55", "0.15", "theta", "reservation", "priority", "satisfaction"):
        assert token not in text.lower()


def test_an_empty_ledger_says_so(synthetic):
    assert "Nothing has happened yet" in Ledger().reflection("EPP", synthetic)


def test_the_summary_counts_what_the_emergent_log_reports(synthetic):
    ledger = Ledger()
    ledger.promise(1, "SD", "budget_size", 1)
    ledger.promise(2, "EPP", "scope_of_rules", 1)
    ledger.commit(1, "SD")
    ledger.check_betrayal(3, TextState.opening(synthetic).moved("budget_size", 0))
    summary = ledger.summary()
    assert summary["promises_made"] == 2
    assert summary["promises_broken"] == 1
    assert summary["promises_kept"] == 1
    assert summary["betrayed"] == {"SD": 3}
