"""The one gate, and the entry points that must all go through it.

The rule the repo has always claimed is "never start a run projected to eat more
than 70% of what is left". The rule it actually implemented was weaker: every
entry point computed a share, and every one of them treated "no share could be
computed" as permission to continue. That is not a corner case — DeepSeek's
documented balance is denominated in CNY, so the most likely real configuration
of the second provider disabled the gate on a run that then spent.

`check_spend` is now the only function allowed to answer "may this run start",
and it answers False for all three ways of not knowing: no comparable figure, an
empty account, and over the line. These tests pin that, and pin that the game
runner actually asks it before it plays anything.

There is no `--waive-balance-gate-once` implementation anywhere in the repo. The
waiver tests below say so out loud rather than pretending to exercise one.

No network, no database, no model call.
"""

from __future__ import annotations

import pytest

from src.engine import check_spend


class Balance:
    """A `Balance`-shaped stand-in with the fields the gate seam reads."""

    def __init__(self, remaining, currency="USD", granted=None, gate_basis="total",
                 note=""):
        self.remaining = remaining
        self.currency = currency
        self.granted = granted
        self.topped_up = None
        self.gate_basis = gate_basis
        self.note = note
        self.live = True

    @property
    def remaining_usd(self):
        return self.remaining if self.currency == "USD" else None

    @property
    def gate_amount(self):
        return self.granted if self.gate_basis == "granted" else self.remaining

    @property
    def gate_amount_usd(self):
        amount = self.gate_amount
        if amount is None or self.currency != "USD":
            return None
        return amount

    @property
    def gate_basis_label(self):
        return "the free grant" if self.gate_basis == "granted" else "the remaining balance"

    def render(self):
        return f"  balance: {self.remaining} {self.currency}"


# ---------------------------------------------------------------- the seam


def test_a_run_inside_the_line_is_allowed():
    verdict = check_spend(1.0, Balance(10.0))
    assert verdict.allowed is True
    assert verdict.share == pytest.approx(0.1)
    assert verdict.gate == 0.70
    assert verdict.reason == ""


def test_a_run_over_the_line_is_refused_with_the_arithmetic_shown():
    verdict = check_spend(8.0, Balance(10.0))
    assert verdict.allowed is False
    assert verdict.share == pytest.approx(0.8)
    assert "REFUSED" in verdict.reason and "80%" in verdict.reason
    assert "hard limit is 70%" in verdict.reason


def test_exactly_at_the_line_is_allowed():
    assert check_spend(7.0, Balance(10.0)).allowed is True


def test_an_unreadable_balance_is_a_REFUSAL_and_not_a_warning():
    """The bug this whole module exists for. `share is None` is not a pass."""
    verdict = check_spend(1.0, Balance(None, note="credits endpoint unreachable"))
    assert verdict.allowed is False
    assert verdict.share is None
    assert "could not be applied" in verdict.reason
    assert "credits endpoint unreachable" in verdict.reason
    assert "OPENROUTER_TRACKED_BALANCE" in verdict.reason


def test_a_currency_with_no_rate_is_a_REFUSAL_that_names_the_variable():
    verdict = check_spend(1.0, Balance(500.0, currency="CNY"))
    assert verdict.allowed is False
    assert verdict.share is None
    assert "denominated in CNY" in verdict.reason
    assert "USD_PER_CNY" in verdict.reason
    # and it says why no rate is guessed
    assert "worse than no gate" in verdict.reason


def test_a_zero_balance_refuses_instead_of_dividing_by_zero():
    """0.0 is not None, and it used to reach the division."""
    verdict = check_spend(1.0, Balance(0.0))
    assert verdict.allowed is False
    assert "nothing to spend" in verdict.reason


def test_a_free_run_on_an_empty_account_is_still_refused():
    """Nothing is free enough to start against an account with nothing on it."""
    assert check_spend(0.0, Balance(0.0)).allowed is False


def test_no_balance_object_at_all_is_a_refusal():
    assert check_spend(1.0, None).allowed is False


def test_the_grant_basis_is_what_the_gate_divides():
    grant = Balance(110.0, granted=10.0, gate_basis="granted")
    assert check_spend(50.0, grant).allowed is False     # fits the pool, not the grant
    assert check_spend(5.0, grant).allowed is True
    assert check_spend(50.0, grant).basis == "the free grant"


def test_a_bare_stub_with_only_remaining_still_works():
    """Most of the suite hands the gate one of these. A seam that stopped taking
    them would be a seam the runners stopped going through."""

    class Stub:
        remaining = 10.0

    assert check_spend(1.0, Stub()).allowed is True
    assert check_spend(9.0, Stub()).allowed is False



def _gated_run(monkeypatch, balance, cost_usd):
    """Drive the surviving game runner's spend path up to the gate and back.

    Everything before the gate is stubbed to a fixed dollar figure — the
    estimate, the account, the file and its objectives — so what is exercised is
    the real `run_row`: the same `check_spend` call, the same branch on the
    verdict, and the same `play_episode` on the far side of it. Nothing here
    opens the database, reaches the network or spends.

    Returns:
        `(exit_code, printed_output, episodes_played)`.
    """
    import src.game.v21.run as runner

    monkeypatch.setattr(runner, "account_snapshot", lambda: ((0.14, 0.28), balance))
    monkeypatch.setattr(
        runner, "estimate_workload",
        lambda *a, **k: {
            "file": "stub-file", "workload": [("model", 1)], "episodes": 1,
            "member_calls": 700, "negotiator_calls": 100, "cost_usd": cost_usd,
            "calibration": "stub", "provider": "stub", "model": "stub-model",
        },
    )
    monkeypatch.setattr(
        runner, "load_definition",
        lambda path: type("D", (), {"id": "stub-file", "title": "t"})(),
    )
    monkeypatch.setattr(runner, "load_objectives", lambda file_id: {})
    played = []
    monkeypatch.setattr(
        runner, "play_episode",
        lambda *a, **k: played.append(1) or pytest.fail("an episode was played past the gate"),
    )
    args = type("Args", (), {"yes": True})()
    code = runner.run_row(
        ["stub-file"], 1, chamber=object(), store=object(), client=object(),
        args=args,
    )
    return code, played


def test_an_over_the_line_run_does_not_start(monkeypatch, capsys):
    """The gate is absolute: no ceremony overrides it, in either direction.

    An operator who wants a different ceiling sets `EPB_MAX_BALANCE_SHARE` and
    every run agrees about what it is. What there is not is a per-run override,
    which is why this asserts the run does not proceed at all.
    """
    code, played = _gated_run(monkeypatch, Balance(10.0), cost_usd=9.0)
    out = capsys.readouterr().out
    assert code == 2
    assert played == []
    assert "STOPPING" in out and "REFUSED" in out
    assert "hard limit is 70%" in out


def test_an_unreadable_balance_does_not_start(monkeypatch, capsys):
    """An account nobody can read stops the game runner dead."""
    from src.engine import NO_FIGURE, check_spend

    balance = Balance(None, note="down")
    assert check_spend(1.0, balance).kind == NO_FIGURE

    code, played = _gated_run(monkeypatch, balance, cost_usd=1.0)
    out = capsys.readouterr().out
    assert code == 2
    assert played == []
    assert "STOPPING" in out and "could not be applied" in out
    assert "no override" in out


def test_an_empty_account_does_not_start(monkeypatch, capsys):
    """Same, for an account with nothing on it."""
    from src.engine import EMPTY_POOL, check_spend

    assert check_spend(1.0, Balance(0.0)).kind == EMPTY_POOL

    code, played = _gated_run(monkeypatch, Balance(0.0), cost_usd=1.0)
    out = capsys.readouterr().out
    assert code == 2
    assert played == []
    assert "STOPPING" in out and "nothing to spend" in out
    assert "no override" in out


def test_no_waiver_path_exists_anywhere_in_the_repo():
    """The gate has no per-run override, and this fails the moment one returns.

    A one-time, reason-attached waiver is research-workflow machinery: it makes
    sense when the person spending the money is the person who wrote the run,
    and it makes none in a tool other people install. The public knob is
    configuration — `EPB_MAX_BALANCE_SHARE`, set once, in the open, visible on
    every printed line. If a waiver comes back, the three tests above stop
    describing the truth and have to be rewritten to exercise it end to end.
    """
    import pathlib

    hits = []
    for path in sorted(pathlib.Path("src").rglob("*.py")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if "waive" in line.lower():
                hits.append(f"{path}:{n}: {line.strip()}")
    assert hits == [], (
        "a waiver has come back; the gate tests above must now exercise it:\n"
        + "\n".join(hits)
    )


def test_the_threshold_is_configuration_and_a_typo_cannot_widen_it(monkeypatch):
    """`EPB_MAX_BALANCE_SHARE` moves the gate; anything unparseable does not.

    Failing open on a bad value would mean a typo silently widening a spend
    gate, which is the one direction this must never fail in.
    """
    from src.engine import DEFAULT_MAX_BALANCE_SHARE, balance_gate

    assert balance_gate() == DEFAULT_MAX_BALANCE_SHARE == 0.70

    monkeypatch.setenv("EPB_MAX_BALANCE_SHARE", "0.5")
    assert balance_gate() == 0.5

    for bad in ("banana", "", "9", "-1", "0"):
        monkeypatch.setenv("EPB_MAX_BALANCE_SHARE", bad)
        assert balance_gate() == DEFAULT_MAX_BALANCE_SHARE, bad


# ---------------------------------------------------------------- labels


def test_a_share_is_always_labelled_with_the_pool_it_is_a_share_of():
    """A grant account's gate divides the grant while the line above prints the
    whole pool. Two different numbers a reader would otherwise take for one."""
    grant = Balance(110.0, granted=10.0, gate_basis="granted")
    assert check_spend(5.0, grant).basis == "the free grant"
    assert check_spend(5.0, Balance(10.0)).basis == "the remaining balance"


def test_an_empty_gate_pool_is_not_a_missing_exchange_rate():
    """An empty pool is an empty pool, whichever pool the gate was told to use, and
    the remedy printed must not be the FX one — that sends the reader to fix the
    wrong thing.

    The balance below is gated on a grant that has been spent. The DeepSeek
    parser does not produce that shape — an account with no grant is gated on
    everything there — but `check_spend` takes whatever basis it is handed and
    has to answer honestly for all of them.
    """
    from src.engine import EMPTY_POOL

    spent = Balance(100.0, granted=0.0, gate_basis="granted")
    spent.topped_up = 100.0
    verdict = check_spend(1.0, spent)
    assert verdict.kind == EMPTY_POOL
    assert "USD_PER" not in verdict.reason
    assert "nothing to spend" in verdict.reason


