"""The §6 sensitivity gate: composition caps, verdict constants, money guards.

The gate is the first paid instrument of the emergence-first design, so the
same three disciplines the episode runner is pinned to apply here: the §3
composition is enforced (not advisory), nothing spends without `--yes`, and the
validator's rendering of an amendment block is byte-identical to the one the
chamber actually reads — two renderers would let the $0 gates and the paid run
drift apart.
"""

from __future__ import annotations

import json

import pytest

from src.evals import validate_v21
from src.game import sensitivity
from tests.conftest import needs_db, skip_without_db


# ---------------------------------------------------------------- constants


def test_the_verdict_threshold_is_the_pre_registered_one():
    """Frozen at the 2026-08-09 approval. Changing it after results exist would
    be choosing the verdict, so a change here must fail a test first."""
    assert sensitivity.FLIP_SHARE_THRESHOLD == 0.02
    assert sensitivity.MAX_AMENDMENTS == 8
    assert sensitivity.MAX_AMENDMENT_CHARS == 400
    assert sensitivity.PILOT_FILES == ("dog-cat-welfare", "mercosur-safeguard")


# ---------------------------------------------------------------- composition


@pytest.fixture(scope="module")
def store():
    skip_without_db()
    from src.agents.profile import ProfileStore

    s = ProfileStore(manifesto_chars=0)
    try:
        yield s
    finally:
        s.close()


@pytest.fixture(scope="module")
def definition():
    from src.game import load_definition
    from src.game.sensitivity import FILES_DIR

    return load_definition(FILES_DIR / "dog-cat-welfare.json")


@needs_db
def test_no_amendments_is_the_opening_text_byte_identical(store, definition):
    from src.game.chamber import file_bill_context

    composed = sensitivity.compose_bill(definition, store.conn, [])
    plain = file_bill_context(definition, store.conn)
    assert composed.summary == plain.summary


@needs_db
def test_the_block_is_appended_after_the_stripped_summary(store, definition):
    composed = sensitivity.compose_bill(
        definition, store.conn, ["First clause.", "Second clause."]
    )
    assert composed.summary.endswith(
        f"{sensitivity.AMENDMENT_BLOCK_HEADER}\n1. First clause.\n2. Second clause."
    )


@needs_db
def test_the_section_3_caps_are_enforced_not_advisory(store, definition):
    with pytest.raises(ValueError, match="caps the package"):
        sensitivity.compose_bill(definition, store.conn, ["x"] * 9)
    with pytest.raises(ValueError, match="caps one amendment"):
        sensitivity.compose_bill(definition, store.conn, ["y" * 401])
    with pytest.raises(ValueError, match="empty"):
        sensitivity.compose_bill(definition, store.conn, ["  "])


@needs_db
def test_the_validator_renders_the_block_the_chamber_reads(store, definition):
    """`validate_v21._block` and `compose_bill` must agree byte for byte, or
    the $0 cross-checks would be run on a different text than the paid gate."""
    amendments = ["One clause here.", "And a second."]
    composed = sensitivity.compose_bill(definition, store.conn, amendments)
    assert composed.summary.endswith(validate_v21._block(amendments))


# ---------------------------------------------------------------- variants


def test_load_variants_refuses_a_record_that_breaks_the_caps(tmp_path, monkeypatch):
    monkeypatch.setattr(sensitivity, "VARIANTS_DIR", tmp_path)
    path = tmp_path / "some-file.json"
    path.write_text(json.dumps({
        "file": "some-file",
        "variants": [
            {"id": "concede", "amendments": ["ok"]},
            {"id": "harden", "amendments": ["x" * 401]},
        ],
    }))
    with pytest.raises(ValueError, match="401 chars"):
        sensitivity.load_variants("some-file")
    path.write_text(json.dumps({"file": "some-file", "variants": [
        {"id": "concede", "amendments": ["ok"]},
    ]}))
    with pytest.raises(ValueError, match="wants 2 variants"):
        sensitivity.load_variants("some-file")


def test_the_committed_pilot_variants_pass_the_zero_dollar_gates():
    """The two pilot records are committed; the validator must hold them."""
    for file_id in sensitivity.PILOT_FILES:
        assert validate_v21.validate_file(file_id) == [], file_id


# ------------------------------------------------- cross-pins, no DB needed


def test_the_caps_and_the_header_agree_across_the_two_modules():
    """The validator re-declares the §3 caps and the block header; if either
    drifted from the composer's, the $0 gates would police a different text
    than the chamber reads."""
    assert validate_v21.MAX_AMENDMENTS == sensitivity.MAX_AMENDMENTS
    assert validate_v21.MAX_AMENDMENT_CHARS == sensitivity.MAX_AMENDMENT_CHARS
    assert (
        validate_v21._block(["x"]).splitlines()[0]
        == sensitivity.AMENDMENT_BLOCK_HEADER
    )


def test_all_twelve_committed_variant_records_load_through_the_runner_path():
    """`load_variants` is the --all input path; every committed record must
    come through it, not only through the validator."""
    from src.game.files import SLATE_PATH

    for row in json.loads(SLATE_PATH.read_text())["files"]:
        record = sensitivity.load_variants(row["id"])
        assert {v["id"] for v in record["variants"]} >= {"concede", "harden"}


def test_the_no_arg_validator_covers_exactly_the_frozen_twelve(capsys):
    """The advertised default invocation: the slate manifest's own ids, never a
    directory listing (which would over-count by the demoted reserve)."""
    assert validate_v21.main([]) == 0
    out = capsys.readouterr().out
    assert "12 of 12 pass" in out
    assert "package-travel-refunds" not in out


# ------------------------------------------------- the verdict arithmetic


def test_run_file_counts_flips_and_verdicts_on_the_preregistered_threshold(monkeypatch):
    """The stage's deliverable, pinned at $0: a stubbed chamber returns canned
    positions, and the flip count, the share denominator (all seats), the >=
    threshold and the record shape all follow."""
    class _Roster:
        vote_date = "2026-01-01"
        members = tuple(
            {"member_id": i, "group_code": "EPP" if i < 90 else None,
             "country_code": "DE"}
            for i in range(100)
        )

    class _Result:
        def __init__(self, positions):
            self.positions = positions
            self.counts = {
                "FOR": sum(v == "FOR" for v in positions.values()),
                "AGAINST": sum(v == "AGAINST" for v in positions.values()),
                "ABSTENTION": 0,
            }

    votes = {
        "opening": _Result({i: "FOR" for i in range(100)}),
        # exactly 2 of 100 flip: at the >= 2% threshold, RESPONSIVE
        "concede": _Result({i: ("AGAINST" if i in (0, 99) else "FOR") for i in range(100)}),
        # 1 of 100: below threshold on its own
        "harden": _Result({i: ("AGAINST" if i == 0 else "FOR") for i in range(100)}),
    }
    calls = []

    def fake_chamber_vote(bill, roster, config, **kwargs):
        return votes[calls.pop(0)]

    monkeypatch.setattr(sensitivity, "chamber_vote", fake_chamber_vote)
    monkeypatch.setattr(sensitivity, "seated_roster", lambda conn, vote_id: _Roster())
    monkeypatch.setattr(
        sensitivity, "_texts_for",
        lambda definition, conn, record: [(t, None) for t in ("opening", "concede", "harden")],
    )
    monkeypatch.setattr(
        sensitivity, "get_provider",
        lambda: type("P", (), {"name": "stub", "resolve_model": lambda self: "m"})(),
    )
    calls[:] = ["opening", "concede", "harden"]

    definition = type("D", (), {"id": "stub-file", "difficulty": "easy", "vote_id": 1})()
    store = type("S", (), {"conn": None})()
    record = sensitivity.run_file(
        definition, {"variants": [{"id": "concede"}, {"id": "harden"}]},
        store, config=None, client=None,
    )
    assert record["verdict"] == "RESPONSIVE"
    assert record["variants"]["concede"]["members_flipped"] == 2
    assert record["variants"]["concede"]["flip_share"] == pytest.approx(0.02)
    assert record["variants"]["harden"]["flip_share"] == pytest.approx(0.01)
    assert record["variants"]["concede"]["for_delta_vs_opening"] == -2
    # the groupless member (ids >= 90) lands under NI, never under "null"
    assert "NI" in record["variants"]["concede"]["flips_by_group"]
    assert None not in record["variants"]["concede"]["flips_by_group"]


def test_report_prints_the_recorded_verdict_table(tmp_path, capsys):
    (tmp_path / "some-file.json").write_text(json.dumps({
        "file": "some-file", "difficulty": "easy", "verdict": "RESPONSIVE",
        "opening_counts": {"FOR": 500},
        "variants": {"concede": {
            "for_delta_vs_opening": -10, "members_flipped": 30,
            "flip_share": 0.0417,
        }},
    }))
    assert sensitivity.main(["--report", "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "some-file" in out and "RESPONSIVE" in out and "4.2%" in out


# ---------------------------------------------------------------- money


@needs_db
def test_the_cli_spends_nothing_without_yes(monkeypatch, capsys, store):
    """Same rule as the episode runner: without --yes, no client is ever
    constructed, whatever the estimate says."""
    built = []
    monkeypatch.setattr(
        sensitivity, "OpenRouterClient",
        lambda *a, **k: built.append(1) or object(),
    )

    class _Balance:
        remaining = 40.0
        currency = "USD"
        remaining_usd = 40.0
        live = False
        note = ""

        def render(self):
            return "  balance: $40.00 (stub)"

    monkeypatch.setattr(
        sensitivity, "account_snapshot", lambda: ((0.14, 0.28), _Balance())
    )
    code = sensitivity.main(["--pilot"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Stopping: no calls made" in out
    assert built == []


@needs_db
def test_the_cli_refuses_past_the_gate_with_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(
        sensitivity, "OpenRouterClient",
        lambda *a, **k: pytest.fail("a client was constructed past the gate"),
    )

    class _Broke:
        remaining = 0.10
        currency = "USD"
        remaining_usd = 0.10
        live = False
        note = ""

        def render(self):
            return "  balance: $0.10 (stub)"

    monkeypatch.setattr(
        sensitivity, "account_snapshot", lambda: ((0.14, 0.28), _Broke())
    )
    code = sensitivity.main(["--pilot", "--yes"])
    out = capsys.readouterr().out
    assert code == 2
    assert "STOPPING" in out
