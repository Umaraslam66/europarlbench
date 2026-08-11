"""The tabled-amendments evidence job, tested without touching the network.

`src/data/amendments.py` is a one-off fetcher, but the part that can go quietly wrong
is not the fetching — it is the parsing. The EP prints amendments as a fixed two-column
table, and a parser that loses the column split produces text that reads like sense and
is not (the existing text and the amendment interleaved line by line). These tests pin
the state machine on the two real layouts, expressed as the line stream the PDF reader
produces, so no PDF has to be committed and no request is made.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from src.data.amendments import (
    build,
    amendment_documents,
    amendment_numbers_in_roll_calls,
    coverage_table,
    document_identifier,
    parse_amendments,
    report_references,
    roll_calls,
    slug,
)

# --------------------------------------------------------------------- identifiers


@pytest.mark.parametrize("reference,expected", [
    ("A10-0272/2025", "A-10-2025-0272"),
    ("A9-0014/2024", "A-9-2024-0014"),
    ("C10-0263/2025", "C-10-2025-0263"),   # a proposal reference; no amendment docs exist
    ("A10-0104/2026", "A-10-2026-0104"),
    ("", None),
    ("something else", None),
])
def test_document_identifier(reference, expected):
    assert document_identifier(reference) == expected


def test_slug_is_a_safe_directory_name():
    assert slug("2025/0102(COD)") == "2025-0102-COD"
    assert slug("2023/0435(COD)") == "2023-0435-COD"


def test_a_proposal_reference_has_no_amendment_documents(monkeypatch):
    """A C-reference must resolve to nothing without going near the network.

    Parliament voting on the Commission proposal under urgent procedure leaves roll
    calls that name amendment numbers but no published amendment documents. The job has
    to say so rather than search.
    """
    monkeypatch.setattr("src.data.amendments.document_index",
                        lambda *a, **k: pytest.fail("should not have consulted the index"))
    assert amendment_documents("C-10-2025-0263") == []


def test_amendment_documents_selects_only_its_own_children(monkeypatch):
    index = [
        "A-10-2025-0272",                      # the report itself, not an amendment list
        "A-10-2025-0272-AM-001-242",
        "A-10-2025-0272-AM-243-252",
        "A-10-2025-0272-ERR01",                # a corrigendum
        "A-10-2025-0273-AM-001-005",           # a different report
        "A-10-2025-02720-AM-001-001",          # a longer number that merely starts the same
    ]
    monkeypatch.setattr("src.data.amendments.document_index", lambda *a, **k: index)
    assert amendment_documents("A-10-2025-0272") == [
        "A-10-2025-0272-AM-001-242",
        "A-10-2025-0272-AM-243-252",
    ]


# --------------------------------------------------------------------- the vote database


COLUMNS = ("id, timestamp, procedure_reference, reference, amendment_number, "
           "amendment_subject, description, result, count_for, count_against, "
           "count_abstention")


def _vote(vote_id, proc, ref, number, subject="Separate vote", description="x"):
    return (vote_id, f"2026-01-20 12:{vote_id % 60:02d}:00", proc, ref, number,
            subject, description, "ADOPTED", 400, 200, 20)


def _db():
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE votes ({COLUMNS.replace(', ', ' TEXT, ')} TEXT)")
    conn.executemany(f"INSERT INTO votes ({COLUMNS}) VALUES ({','.join('?' * 11)})", [
        _vote(1, "2025/0102(COD)", "A10-0272/2025", "158"),
        _vote(2, "2025/0102(COD)", "A10-0272/2025", "159"),
        _vote(3, "2025/0102(COD)", "A10-0272/2025", "50=\n80=\n120="),   # a block vote
        _vote(4, "2025/0102(COD)", "A10-0272/2025", "13D"),              # a deletion
        _vote(5, "2025/0102(COD)", "A10-0272/2025", None, "Proposal", "Commission text"),
        _vote(6, "2025/0102(COD)", "A10-0272/2025", ""),
        _vote(7, "2023/0226(COD)", "A9-0014/2024", "7"),
        _vote(8, "2023/0226(COD)", "A10-0175/2026", "9"),
        _vote(9, "2023/0226(COD)", "A10-0175/2026", "10"),
    ])
    return conn


def test_every_integer_in_the_amendment_column_counts():
    """Block votes and deletion markers are how the EP writes 'these several at once'."""
    assert amendment_numbers_in_roll_calls(_db(), "2025/0102(COD)") == [13, 50, 80, 120, 158, 159]


def test_report_references_are_ordered_by_how_much_was_voted_on_them():
    """A file can carry more than one report — a term-9 predecessor, or a recommittal."""
    assert report_references(_db(), "2023/0226(COD)") == [
        ("A10-0175/2026", "A-10-2026-0175", 2),
        ("A9-0014/2024", "A-9-2024-0014", 1),
    ]


def test_the_roll_call_block_carries_the_numbers_each_vote_decided():
    """The half of the evidence that closes the loop from a vote to an amendment."""
    votes = roll_calls(_db(), "2025/0102(COD)")
    assert [v["vote_id"] for v in votes] == [1, 2, 3, 4, 5, 6]
    assert votes[2]["amendment_numbers"] == [50, 80, 120]
    assert votes[4]["amendment_numbers"] == []          # the vote on the whole text
    assert votes[0]["result"] == "ADOPTED"


# --------------------------------------------------------------------- the parser
#
# Both fixtures are the line stream `document_lines` produces from a real document,
# transcribed: (left column, right column) per visual line, page furniture already
# dropped. The first is a group-tabled amendment (A-10-2025-0272-AM-256-257), the
# second a committee's consolidated list (A-10-2025-0272-AM-001-242).

GROUP_TABLED = [
    ("Amendment 256", ""),
    ("Vlad Vasile-Voiculescu", ""),
    ("on behalf of the Renew Group", ""),
    ("Report A10-0272/2025", ""),
    ("Tomislav Sokol", ""),
    ("Framework for strengthening the availability and security of supply of critical", ""),
    ("(COM(2025)0102 – C10-0048/2025 –", "2025/0102(COD))"),
    ("Proposal for a regulation", ""),
    ("Recital 12 a (new)", ""),
    ("Text proposed by the Commission", "Amendment"),
    ("", "(12 a) Contraceptives and abortifacient"),
    ("", "medicinal products are essential."),
    ("", "Or. en"),
    ("Amendment 257", ""),
    ("Vlad Vasile-Voiculescu", ""),
    ("on behalf of the Renew Group", ""),
    ("Report A10-0272/2025", ""),
    ("Tomislav Sokol", ""),
    ("Proposal for a regulation", ""),
    ("Article 3 – paragraph 1 – point 5", ""),
    ("Text proposed by the Commission", "Amendment"),
    ("(5) ‘medicinal product of common", "(5) ‘medicinal product of common"),
    ("interest’ means a medicinal product", "interest’ means any medicinal product"),
    ("", "Or. en"),
]

COMMITTEE_LIST = [
    ("AMENDMENTS 001-242", ""),
    ("by the Committee on Public Health", ""),
    ("Report", ""),
    ("Tomislav Sokol", "A10-0272/2025"),
    ("Proposal for a regulation (COM(2025)0102 – C10-0048/2025 –", "2025/0102(COD))"),
    ("Amendment 1", ""),
    ("Proposal for a regulation", ""),
    ("Recital 1", ""),
    ("Text proposed by the Commission", "Amendment"),
    ("(1) Pursuant to Article 9 of the Treaty", "(1) Pursuant to Article 9 of the Treaty"),
    ("the Union is to ensure a high level.", "the Union shall ensure a high level."),
    ("Amendment 2", ""),
    ("Proposal for a regulation", ""),
    ("Article 1 – point 6", ""),
    ("Article 5 – paragraph 3 – point a", ""),
    ("Text proposed by the Commission", "Amendment"),
    ("", "(a) a Union stockpile of last resort."),
]


def test_a_group_tabled_document_keeps_its_movers_and_its_columns_apart():
    amendments, collective = parse_amendments(GROUP_TABLED)
    assert collective is None
    assert [a.number for a in amendments] == ["256", "257"]

    first = amendments[0]
    assert first.movers == ["Vlad Vasile-Voiculescu"]
    assert first.on_behalf_of == "Renew Group"
    assert first.instrument == "Proposal for a regulation"
    assert first.target == "Recital 12 a (new)"
    assert first.original_language == "en"
    # A wholly new recital amends nothing, so the left column is empty by design.
    assert first.existing_text == ""
    assert first.amended_text.startswith("(12 a) Contraceptives")
    assert "medicinal products are essential." in first.amended_text

    second = amendments[1]
    assert second.target == "Article 3 – paragraph 1 – point 5"
    assert "means a medicinal product" in second.existing_text
    assert "means any medicinal product" in second.amended_text
    # The two columns must not have been merged into one another.
    assert "means any medicinal product" not in second.existing_text


def test_the_rapporteur_and_the_report_title_are_not_mistaken_for_movers():
    """Everything between "Report ..." and the instrument is the report's own header."""
    amendments, _ = parse_amendments(GROUP_TABLED)
    for a in amendments:
        assert a.movers == ["Vlad Vasile-Voiculescu"]
        assert "Tomislav Sokol" not in a.movers


def test_a_committee_list_takes_its_mover_from_the_cover():
    amendments, collective = parse_amendments(COMMITTEE_LIST)
    assert collective == "Committee on Public Health"
    assert [a.number for a in amendments] == ["1", "2"]
    assert all(a.movers == [] for a in amendments)
    assert all(a.on_behalf_of == "Committee on Public Health" for a in amendments)
    # No `Or.` line in a committee list: the amendment ends where the next one starts.
    assert amendments[0].amended_text.endswith("the Union shall ensure a high level.")


def test_a_multi_line_target_is_kept_whole():
    amendments, _ = parse_amendments(COMMITTEE_LIST)
    assert amendments[1].target == "Article 1 – point 6 / Article 5 – paragraph 3 – point a"


def test_lines_before_the_first_amendment_heading_are_not_attributed_to_anything():
    """The cover block must not leak into amendment 1."""
    amendments, _ = parse_amendments(COMMITTEE_LIST)
    assert "AMENDMENTS 001-242" not in amendments[0].existing_text
    assert "AMENDMENTS 001-242" not in amendments[0].amended_text


def test_a_document_with_no_amendment_heading_yields_nothing():
    assert parse_amendments([("Some cover page", ""), ("and nothing else", "")]) == ([], None)


def test_a_re_tabled_amendment_keeps_its_rev_suffix():
    """Four documents in the slate are re-tabled amendments: 142/rev, 227/rev1, ..."""
    lines = [
        ("Amendment 142/rev", ""),
        ("Norbert Lins, Christine Singer", ""),
        ("Report A10-0161/2025", ""),
        ("Céline Imart", ""),
        ("Proposal for a regulation", ""),
        ("Article 1 – paragraph 1 – point 6", ""),
        ("Text proposed by the Commission", "Amendment"),
        ("", "6a. Member States may exempt sectors."),
    ]
    amendments, _ = parse_amendments(lines)
    assert [a.number for a in amendments] == ["142/rev"]
    assert amendments[0].movers == ["Norbert Lins, Christine Singer"]


def test_a_sentence_mentioning_an_amendment_does_not_open_one():
    """The heading pattern has to be tight or body text starts new amendments."""
    lines = [
        ("Amendment 1", ""),
        ("Proposal for a regulation", ""),
        ("Recital 1", ""),
        ("Text proposed by the Commission", "Amendment"),
        ("Amendment 5.", "Amendment 5 of the Treaty applies"),
        ("Amendments 3 and 4 are withdrawn", ""),
    ]
    amendments, _ = parse_amendments(lines)
    assert [a.number for a in amendments] == ["1"]
    assert "Amendment 5." in amendments[0].existing_text


# --------------------------------------------------------------------- reporting


def test_the_written_index_carries_the_roll_calls_and_not_a_count(tmp_path, monkeypatch):
    """The whole point of the index is that vote -> substance is one lookup.

    Written after `roll_calls` in the index was silently a per-report integer for a
    while: the loop over reports rebound the same name. A shape assertion on the file
    the job actually writes is the only thing that catches that class of mistake.
    """
    conn = _db()                      # built before connect is patched, or it recurses
    monkeypatch.setattr("src.data.amendments.AMENDMENTS", tmp_path)
    monkeypatch.setattr("src.data.amendments.ensure_dirs", lambda: None)
    monkeypatch.setattr("src.data.amendments.sqlite3.connect", lambda *a, **k: conn)
    monkeypatch.setattr("src.data.amendments.amendment_documents", lambda *a, **k: [])

    index = build("2025/0102(COD)", echo=False)
    written = json.loads((tmp_path / "2025-0102-COD" / "index.json").read_text())

    assert written == index
    assert isinstance(written["roll_calls"], list)
    assert [r["vote_id"] for r in written["roll_calls"]] == [1, 2, 3, 4, 5, 6]
    assert written["roll_calls"][2]["amendment_numbers"] == [50, 80, 120]
    # The per-report row keeps its own count, which is what shadowed the list.
    assert written["reports"][0]["roll_calls"] == 6
    assert written["coverage"]["roll_call_amendment_numbers"] == 6


def test_the_coverage_table_says_when_no_roll_call_named_an_amendment():
    """A zero denominator is a real state (the Return Regulation), not a division error."""
    index = {"procedure_ref": "2025/0059(COD)",
             "coverage": {"documents_found": 4, "documents_parsed": 4,
                          "amendments_parsed": 4, "roll_call_amendment_numbers": 0,
                          "roll_call_numbers_covered": 0, "roll_call_numbers_missing": []}}
    out = coverage_table([index])
    assert "2025/0059(COD)" in out
    assert "none referenced" in out
