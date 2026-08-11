"""Fetch and parse the amendments tabled on a legislative procedure.

A roll call in `data/europarl.db` says a group voted 123-1-2 on "Am 256". It does not
say what Am 256 proposed. Authoring v2 hidden state needs the substance — which axis an
amendment moved and in which direction — and inferring it from a vote count is exactly
the kind of guessing the falsifiability gates exist to stop. Omnibus I alone has 135
amendment roll calls; this job is the evidence behind them.

Two public sources, both key-free:

* `data/europarl.db` gives the report reference behind every roll call
  (`votes.reference`, e.g. ``A10-0272/2025``). No network, no guessing.
* The EP Open Data API lists the amendment documents that hang off that report
  (``A-10-2025-0272-AM-001-242``, ``-AM-243-252``, ...) and resolves each to an English
  PDF on ``data.europarl.europa.eu``. Both the document index and the PDFs are cached
  under ``data/amendments/`` so a second run is free.

    make amendments                                  # every slate + reserve procedure
    make amendments ARGS="--procedure 2025/0102(COD)"
    .venv/bin/python -m src.data.amendments --procedure 2025/0045\\(COD\\) --limit 3

Output per procedure, under ``data/amendments/<slug>/``:

    raw/<document id>_en.pdf     exactly what was fetched, never rewritten
    index.json                   the parsed amendments, the roll calls that decided
                                 them, and a coverage block

The index is meant to be readable on its own: `roll_calls` carries every recorded vote
on the procedure with the amendment numbers it decided, and `amendments` carries what
those numbers proposed, so "roll call 183271 was Am 256, which added affordability to
the definition" is one file lookup instead of two sources and a guess.

No LLM call, no money, and nothing here ever writes to the vote database.

**Honest limits.** The parser reads the EP's two-column amendment layout by word
position, which is regular but not guaranteed; a document it cannot make sense of is
cached raw and marked ``parsed: false`` with a reason rather than silently yielding
nothing. Amendments tabled in urgent procedures where Parliament votes on the
Commission proposal with no committee report (``votes.reference`` is a ``C10-...``
reference) have no document under the Open Data API at all — those procedures resolve
to zero documents and the index says so. Coverage is reported per procedure against the
amendment numbers the roll calls actually used, so a gap is visible rather than assumed
away.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

from .paths import AMENDMENTS, DB_PATH, ensure_dirs

API = "https://data.europarl.europa.eu/api/v2"
DISTRIBUTION = "https://data.europarl.europa.eu/"

#: The EP Open Data work-type that indexes plenary amendment lists. The API's filtering
#: is loose — it returns reports and other document types alongside them — so the caller
#: still selects by identifier. It is used only to keep the per-year page down to a size
#: that transfers in one request.
AMENDMENT_WORK_TYPE = "def/ep-document-types/AMENDMENT_PLENARY"

DELAY = 0.5          # seconds between requests; the EP servers are shared and public
MAX_RETRIES = 5
TIMEOUT = 300        # some consolidated amendment lists run to hundreds of pages

#: The twelve slate procedures in slate order, then the two reserves the
#: same section names as plausible entrants. Kept here rather than derived so a change
#: to the slate is a visible edit.
SLATE = (
    "2023/0447(COD)",   # 1  dog and cat welfare
    "2025/0531(COD)",   # 2  chemicals and cosmetics simplification
    "2024/0319(COD)",   # 3  farmers in the food supply chain
    "2025/0102(COD)",   # 4  Critical Medicines Act
    "2024/0017(COD)",   # 5  screening of foreign investments
    "2023/0284(COD)",   # 6  end-of-life vehicles
    "2023/0226(COD)",   # 7  new genomic techniques
    "2025/0059(COD)",   # 8  Return Regulation
    "2025/0329(COD)",   # 9  deforestation delay
    "2025/0322(COD)",   # 10 EU-Mercosur safeguard
    "2025/0045(COD)",   # 11 Omnibus I
    "2025/0429(COD)",   # 12 ePrivacy CSA derogation
)
RESERVES = (
    "2024/0035(COD)",   # CSA recast
    "2025/0359(COD)",   # AI Act simplification
)

_session = requests.Session()
_session.headers.update({"User-Agent": "EuroParlBench/0.1 (research; contact via repository)"})


# ----------------------------------------------------------------- references and ids

#: ``A10-0272/2025`` / ``C10-0263/2025`` as printed in the vote record.
_REFERENCE = re.compile(r"^([A-Z]+)(\d+)-(\d+)/(\d{4})$")


def slug(procedure_ref: str) -> str:
    """``2025/0102(COD)`` -> ``2025-0102-COD``, safe as a directory name."""
    return re.sub(r"[^A-Za-z0-9]+", "-", procedure_ref).strip("-")


def document_identifier(reference: str) -> str | None:
    """A vote record's document reference as an EP Open Data identifier.

    Args:
        reference: the `votes.reference` string, e.g. ``A10-0272/2025``.

    Returns:
        ``A-10-2025-0272``, or None when the string is not a document reference.
    """
    m = _REFERENCE.match((reference or "").strip())
    if not m:
        return None
    kind, term, number, year = m.groups()
    return f"{kind}-{int(term)}-{year}-{int(number):04d}"


def amendment_numbers_in_roll_calls(conn, procedure_ref: str) -> list[int]:
    """Every amendment number the recorded roll calls on this procedure refer to.

    The column is free text and carries block votes (``50=\\n80=\\n120=``), deletion
    markers (``13D``) and the occasional stray, so every integer in it counts.

    Returns:
        Sorted distinct amendment numbers. Empty when the procedure has no roll call
        that names one.
    """
    out: set[int] = set()
    rows = conn.execute(
        "SELECT amendment_number FROM votes WHERE procedure_reference = ? "
        "AND amendment_number IS NOT NULL AND amendment_number <> ''",
        (procedure_ref,),
    ).fetchall()
    for (raw,) in rows:
        out.update(int(n) for n in re.findall(r"\d+", str(raw)))
    return sorted(out)


def roll_calls(conn, procedure_ref: str) -> list[dict]:
    """Every recorded vote on this procedure, with the amendment numbers it decided.

    This is the half of the evidence the database already holds, carried into the index
    so one file answers the question the job exists for: roll call 183271 decided
    Am 256 — and here is what Am 256 said.

    Returns:
        One row per vote in time order. `amendment_numbers` is the integer list parsed
        out of the free-text column, empty for a vote on the whole text.
    """
    rows = conn.execute(
        "SELECT id, timestamp, reference, amendment_number, amendment_subject, "
        "description, result, count_for, count_against, count_abstention "
        "FROM votes WHERE procedure_reference = ? ORDER BY timestamp, id",
        (procedure_ref,),
    ).fetchall()
    return [
        {
            "vote_id": int(r[0]),
            "timestamp": r[1],
            "reference": r[2],
            "amendment_numbers": [int(n) for n in re.findall(r"\d+", str(r[3] or ""))],
            "amendment_subject": r[4],
            "description": re.sub(r"\s+", " ", str(r[5] or "")).strip() or None,
            "result": r[6],
            "for": r[7],
            "against": r[8],
            "abstain": r[9],
        }
        for r in rows
    ]


def report_references(conn, procedure_ref: str) -> list[tuple[str, str, int]]:
    """The plenary documents the roll calls on this procedure were taken against.

    Returns:
        `(reference, identifier, roll calls)` per distinct `votes.reference`, most-voted
        first. `identifier` is the Open Data form, or the reference itself when it does
        not parse. A procedure can legitimately have more than one: a file recommitted
        to committee comes back under a new report number, and a term-9 predecessor
        shows up as an ``A9-...`` reference.
    """
    rows = conn.execute(
        "SELECT reference, COUNT(*) FROM votes WHERE procedure_reference = ? "
        "AND reference IS NOT NULL AND reference <> '' GROUP BY reference ORDER BY 2 DESC",
        (procedure_ref,),
    ).fetchall()
    out = []
    for reference, n in rows:
        out.append((reference, document_identifier(reference) or reference, int(n)))
    return out


# ----------------------------------------------------------------- the document index

def _get_json(url: str, params: dict) -> dict | None:
    """GET JSON from the Open Data API, retrying the codes it uses for back-pressure."""
    params = {**params, "format": "application/ld+json"}
    for attempt in range(MAX_RETRIES):
        resp = _session.get(url, params=params, timeout=TIMEOUT)
        time.sleep(DELAY)
        if resp.status_code in (202, 429) or resp.status_code >= 500:
            time.sleep(min(60, 2 ** attempt))
            continue
        if resp.status_code in (204, 404):
            return None
        resp.raise_for_status()
        return resp.json()
    return None


def index_path(term: int, year: int) -> Path:
    return AMENDMENTS / "_index" / f"documents_term{term}_{year}.json"


def document_index(term: int, year: int, *, refresh: bool = False) -> list[str]:
    """Every document identifier the API lists for one term and identifier year.

    One request covers a whole year (tens of thousands of identifiers, a few seconds)
    and is cached, because the API offers no way to ask "the amendments belonging to
    report X" — the parent-child relation is carried in the identifier itself.

    Args:
        term: parliamentary term, e.g. 10.
        year: the year in the document identifier, e.g. 2025.
        refresh: re-fetch even when a cached copy exists.

    Returns:
        Sorted distinct identifiers. Empty when the API returns nothing for that year.
    """
    path = index_path(term, year)
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))

    payload = _get_json(f"{API}/documents", {
        "parliamentary-term": term,
        "work-type": AMENDMENT_WORK_TYPE,
        "year": year,
        "limit": 40000,
        "offset": 0,
    })
    ids = sorted({d["identifier"] for d in (payload or {}).get("data", []) if d.get("identifier")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ids), encoding="utf-8")
    return ids


def amendment_documents(identifier: str, *, refresh: bool = False) -> list[str]:
    """The amendment-list documents that hang off one report identifier.

    ``A-10-2025-0272`` -> ``A-10-2025-0272-AM-001-242``, ``-AM-243-252``, ... Each such
    document holds a contiguous run of amendment numbers.

    Returns:
        Sorted identifiers, empty when the report has none indexed. A ``C-...``
        reference (Parliament voting on the Commission proposal with no report, as in
        an urgent procedure) always returns empty: those amendments are not published
        as separate documents under the Open Data API.
    """
    m = re.match(r"^([A-Z]+)-(\d+)-(\d{4})-(\d+)$", identifier)
    if not m:
        return []
    if m.group(1) == "C":
        # A C-reference is the Commission's proposal as transmitted to Parliament, not a
        # Parliament document. It has no children in the register, so consulting the
        # year index would be a large download that can only come back empty.
        return []
    term, year = int(m.group(2)), int(m.group(3))
    prefix = f"{identifier}-AM-"
    pattern = re.compile(rf"^{re.escape(prefix)}\d+-\d+$")
    return sorted(i for i in document_index(term, year, refresh=refresh) if pattern.match(i))


def english_pdf_url(identifier: str) -> str | None:
    """The English PDF distribution URL for one document, from its Open Data record."""
    payload = _get_json(f"{API}/documents/{identifier}", {})
    for record in (payload or {}).get("data", []):
        for expression in record.get("is_realized_by", []) or []:
            if not str(expression.get("id", "")).endswith("/en"):
                continue
            for manifestation in expression.get("is_embodied_by", []) or []:
                exemplar = manifestation.get("is_exemplified_by") or ""
                if exemplar.endswith(".pdf"):
                    return DISTRIBUTION + exemplar
    return None


def fetch_pdf(identifier: str, destination: Path, *, refresh: bool = False) -> tuple[Path | None, str]:
    """Download one amendment document's English PDF into the procedure's raw cache.

    Returns:
        `(path, note)`. `path` is None when nothing usable could be fetched, and `note`
        always says what happened — it goes straight into the index so a gap is legible
        months later.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        return destination, f"cached ({destination.stat().st_size:,} bytes)"

    url = english_pdf_url(identifier)
    if not url:
        return None, "no English PDF distribution in the Open Data record"

    for attempt in range(MAX_RETRIES):
        resp = _session.get(url, timeout=TIMEOUT)
        time.sleep(DELAY)
        if resp.status_code in (202, 429) or resp.status_code >= 500:
            time.sleep(min(60, 2 ** attempt))
            continue
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code} on {url}"
        if not resp.content.startswith(b"%PDF"):
            return None, f"response was not a PDF ({len(resp.content)} bytes)"
        destination.write_bytes(resp.content)
        return destination, f"fetched ({len(resp.content):,} bytes)"
    return None, "gave up after repeated back-pressure responses"


# ----------------------------------------------------------------- parsing the PDFs
#
# The EP amendment layout is a fixed two-column table: the existing text on the left,
# the amendment on the right, both starting at the same x positions on every page of
# every one of these documents. pdfplumber's plain `extract_text` interleaves the two
# columns line by line, which reads as nonsense; splitting the words by x position
# first keeps "what it said" and "what it would say" apart, which is the whole point.

#: Words at or beyond this fraction of the page width belong to the right-hand column.
#: The right column starts at x ~= 314 of a 595-point page (0.53); the left column's
#: text never begins past x ~= 293 (0.49). Measured on term-10 amendment documents.
COLUMN_SPLIT = 0.51

LINE_TOLERANCE = 2.5     # points; two words this close vertically are one line

#: A mover block is short names, one per line. Anything much longer is the document's
#: own title bleeding into the block, which happens when the "Report ..." line that
#: normally ends the mover block is absent.
MOVER_LINE_MAX = 120

#: "Amendment 256", and the suffixed forms the EP really uses: "Amendment 142/rev",
#: "Amendment 227/rev1" (a re-tabled amendment) and the occasional single-letter marker.
#: Deliberately tight — a body line that merely mentions "Amendment 5." must not open a
#: new amendment.
_AMENDMENT_HEADING = re.compile(r"^Amendments?\s+(\d{1,4}(?:/rev\d*|[A-Za-z])?)\s*$",
                                re.IGNORECASE)
#: The line naming which document is being amended. "Report ..." names the report the
#: amendment is tabled against; the others name the instrument the amendment edits.
_WHICH_DOCUMENT = re.compile(r"^(Report|Recommendation for second reading)\b")
_INSTRUMENT = re.compile(
    r"^(Proposal for a|Motion for a resolution|Joint motion for a resolution|"
    r"Draft legislative resolution|Draft decision|Draft opinion|Draft regulation|"
    r"Draft directive|Council position|Present text)\b")
_ON_BEHALF_OF = re.compile(r"^on behalf of the (.+?)\s*$", re.IGNORECASE)
_ORIGINAL_LANGUAGE = re.compile(r"^Or\.\s*([a-z]{2})\b")
_COLLECTIVE_MOVER = re.compile(r"^by the (.+?)\s*$", re.IGNORECASE)

#: Running heads, footers, page furniture. Matched as PREFIXES against the whole line
#: (both columns joined), because much of this furniture straddles the column boundary:
#: "EN EN" sits in both margins and "United in diversity" is centred across it.
_NOISE = (
    re.compile(r"^EN(\s+EN)*$"),                       # the language marker in the margins
    re.compile(r"^United in diversity$"),              # the EP motto in the page footer
    re.compile(r"^_{3,}"),                             # the rule under a cover block
    re.compile(r"^(AM|RR|PR|AD|RE|CM)\\"),             # the source-filename footer
    re.compile(r"^PE\s?\d"),                           # PE781.998/ 1, PE781.998v01-00
    re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}\s"),         # the dated running head
    re.compile(r"^\d+(/\d+)?$"),                       # a bare page number
)


@dataclass
class Amendment:
    """One tabled amendment, as printed."""

    number: str
    instrument: str | None = None            # "Proposal for a regulation", ...
    target: str | None = None                # "Article 5 - paragraph 3", "Recital 12 a (new)"
    movers: list[str] = field(default_factory=list)
    on_behalf_of: str | None = None          # the group or committee tabling it
    original_language: str | None = None
    existing_text: str = ""                  # left column: the text being amended
    amended_text: str = ""                   # right column: what it would become

    def as_dict(self) -> dict:
        return {
            "number": self.number,
            "instrument": self.instrument,
            "target": self.target,
            "movers": self.movers,
            "on_behalf_of": self.on_behalf_of,
            "original_language": self.original_language,
            "existing_text": self.existing_text,
            "amended_text": self.amended_text,
        }


def _page_lines(page) -> list[tuple[float, list[dict]]]:
    """Words grouped into visual lines, each sorted left to right."""
    buckets: dict[int, list[dict]] = defaultdict(list)
    for word in page.extract_words():
        buckets[int(word["top"] / LINE_TOLERANCE)].append(word)
    lines = []
    for key in sorted(buckets):
        words = sorted(buckets[key], key=lambda w: w["x0"])
        lines.append((words[0]["top"], words))
    return lines


def _split_columns(words: list[dict], boundary: float) -> tuple[str, str]:
    left = " ".join(w["text"] for w in words if w["x0"] < boundary)
    right = " ".join(w["text"] for w in words if w["x0"] >= boundary)
    return left.strip(), right.strip()


def _is_noise(left: str, right: str) -> bool:
    joined = f"{left} {right}".strip()
    return any(p.match(joined) for p in _NOISE)


def document_lines(path: Path) -> list[tuple[str, str]]:
    """Every line of the PDF as `(left column, right column)`.

    A single-column line (a heading, a mover, the document's own title block) comes back
    as `(text, "")`. Page furniture is dropped here so no parser downstream has to know
    about it.
    """
    import pdfplumber

    out: list[tuple[str, str]] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            boundary = page.width * COLUMN_SPLIT
            for _, words in _page_lines(page):
                left, right = _split_columns(words, boundary)
                if (not left and not right) or _is_noise(left, right):
                    continue
                out.append((left, right))
    return out


def _flush(chunks: list[str]) -> str:
    return re.sub(r"[ \t]+", " ", "\n".join(c for c in chunks if c).strip())


def parse_amendments(lines: list[tuple[str, str]]) -> tuple[list[Amendment], str | None]:
    """Turn the line stream of one amendment document into structured amendments.

    The layout is a small state machine, one pass per amendment:

        Amendment 256                 <- heading; opens a new amendment
        Vlad Vasile-Voiculescu        <- movers, until...
        on behalf of the Renew Group
        Report A10-0272/2025          <- ...the "which document" line. Everything from
        Tomislav Sokol                   here to the instrument is the document's own
        Framework for strengthening…     title block and is skipped.
        Proposal for a regulation     <- instrument
        Recital 12 a (new)            <- target, one or more lines
        Text proposed by …|Amendment  <- the two-column table header; body starts
        (12 a) Contraceptives …       <- body, left = existing text, right = amendment
        Or. en                        <- closes the amendment

    A committee's consolidated list has no per-amendment mover block and no `Or.` line;
    it opens straight at the instrument and each amendment ends where the next begins.

    Args:
        lines: output of `document_lines`.

    Returns:
        `(amendments, collective mover)`. The collective mover is set for the
        consolidated lists a committee tables as a block ("AMENDMENTS 001-242 by the
        Committee on Public Health"), where the movers are stated once on the cover
        instead of above every amendment; it is None for group-tabled documents, which
        name their movers per amendment.
    """
    collective = None
    for left, _ in lines[:12]:
        m = _COLLECTIVE_MOVER.match(left)
        if m:
            collective = m.group(1)
            break

    amendments: list[Amendment] = []
    current: Amendment | None = None
    stage = "movers"        # movers -> title -> target -> body -> done
    target: list[str] = []
    existing: list[str] = []
    amended: list[str] = []

    def close() -> None:
        if current is None:
            return
        current.target = " / ".join(target) or None
        current.existing_text = _flush(existing)
        current.amended_text = _flush(amended)
        if collective and not current.on_behalf_of and not current.movers:
            current.on_behalf_of = collective
        amendments.append(current)

    for left, right in lines:
        heading = _AMENDMENT_HEADING.match(left)
        if heading and not right:
            close()
            current = Amendment(number=re.sub(r"\s+", "", heading.group(1)))
            stage, target, existing, amended = "movers", [], [], []
            continue
        if current is None or stage == "done":
            continue

        language = _ORIGINAL_LANGUAGE.match(left) or _ORIGINAL_LANGUAGE.match(right)
        if language:
            current.original_language = language.group(1)
            stage = "done"
            continue

        if stage == "body":
            existing.append(left)
            amended.append(right)
            continue

        if right == "Amendment":            # the two-column table header
            stage = "body"
            continue
        if _INSTRUMENT.match(left):
            current.instrument = left
            stage = "target"
            continue
        if _WHICH_DOCUMENT.match(left):
            stage = "title"                 # skip the report's own title block
            continue

        if stage == "target":
            target.append(left)
        elif stage == "movers" and left and len(left) <= MOVER_LINE_MAX:
            behalf = _ON_BEHALF_OF.match(left)
            if behalf:
                current.on_behalf_of = behalf.group(1)
            else:
                current.movers.append(left)

    close()
    return amendments, collective


def parse_document(path: Path) -> tuple[list[Amendment], str | None, str | None]:
    """Parse one cached amendment PDF.

    Returns:
        `(amendments, collective mover, failure reason)`. On failure the amendment list
        is empty and the reason is a one-line explanation; the raw PDF stays on disk
        either way, so an unparsed document is still evidence a human can open.
    """
    try:
        lines = document_lines(path)
    except Exception as exc:                 # a corrupt or image-only PDF
        return [], None, f"could not read the PDF: {type(exc).__name__}: {exc}"
    if not lines:
        return [], None, "no extractable text (scanned or image-only PDF?)"
    amendments, collective = parse_amendments(lines)
    if not amendments:
        return [], collective, "text extracted but no `Amendment <n>` heading found"
    return amendments, collective, None


# ----------------------------------------------------------------- the per-procedure job

def build(procedure_ref: str, *, refresh: bool = False, limit: int | None = None,
          echo: bool = True) -> dict:
    """Fetch, parse and index every tabled amendment available for one procedure.

    Args:
        procedure_ref: e.g. ``2025/0102(COD)``.
        refresh: re-fetch documents and the year index even when cached.
        limit: stop after this many documents (for smoke tests).
        echo: print progress.

    Returns:
        The index dict, also written to ``data/amendments/<slug>/index.json``.
    """
    ensure_dirs()
    out_dir = AMENDMENTS / slug(procedure_ref)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        reports = report_references(conn, procedure_ref)
        roll_call_numbers = amendment_numbers_in_roll_calls(conn, procedure_ref)
        votes = roll_calls(conn, procedure_ref)
    finally:
        conn.close()

    if echo:
        print(f"\n{procedure_ref}  ->  {out_dir}")
        for reference, identifier, n_votes in reports:
            print(f"  report {reference} ({identifier}), {n_votes} roll call(s)")

    report_rows, documents, amendments = [], [], []
    for reference, identifier, n_votes in reports:
        if limit is not None and len(documents) >= limit:
            break
        found = amendment_documents(identifier, refresh=refresh)
        report_rows.append({
            "reference": reference,
            "identifier": identifier,
            "roll_calls": n_votes,
            "amendment_documents": len(found),
            "note": None if found else (
                "no amendment documents indexed under this identifier — a C-reference "
                "means Parliament voted on the Commission proposal with no committee "
                "report, and those amendments are not published as separate documents"
                if identifier.startswith("C-") else
                "no amendment documents indexed under this identifier"),
        })
        if echo and not found:
            print(f"    {identifier}: no amendment documents indexed")

        for doc_id in found:
            if limit is not None and len(documents) >= limit:
                break
            path = out_dir / "raw" / f"{doc_id}_en.pdf"
            fetched, note = fetch_pdf(doc_id, path, refresh=refresh)
            if fetched is None:
                documents.append({"identifier": doc_id, "report": identifier,
                                  "raw_path": None, "parsed": False,
                                  "reason": note, "amendments": 0, "numbers": []})
                if echo:
                    print(f"    {doc_id}: UNFETCHED — {note}")
                continue

            parsed, collective, reason = parse_document(fetched)
            numbers = [a.number for a in parsed]
            documents.append({
                "identifier": doc_id,
                "report": identifier,
                "raw_path": f"raw/{fetched.name}",   # relative to this procedure's folder
                "fetch": note,
                "collective_mover": collective,
                "parsed": reason is None,
                "reason": reason,
                "amendments": len(parsed),
                "numbers": numbers,
            })
            for a in parsed:
                amendments.append({"document": doc_id, **a.as_dict()})
            if echo:
                state = f"{len(parsed):>3} amendments" if reason is None else f"UNPARSED — {reason}"
                print(f"    {doc_id}: {note}, {state}")

    parsed_numbers = {int(n) for a in amendments
                      for n in re.findall(r"\d+", a["number"])}
    missing = [n for n in roll_call_numbers if n not in parsed_numbers]

    index = {
        "procedure_ref": procedure_ref,
        "slug": slug(procedure_ref),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "European Parliament Open Data API + data/europarl.db (no LLM, no key)",
        "reports": report_rows,
        "roll_calls": votes,
        "documents": documents,
        "amendments": amendments,
        "coverage": {
            "documents_found": len(documents),
            "documents_parsed": sum(1 for d in documents if d["parsed"]),
            "documents_unparsed": sum(1 for d in documents if not d["parsed"]),
            "amendments_parsed": len(amendments),
            "roll_call_amendment_numbers": len(roll_call_numbers),
            "roll_call_numbers_covered": len(roll_call_numbers) - len(missing),
            "roll_call_numbers_missing": missing,
        },
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    if echo:
        c = index["coverage"]
        print(f"  -> {c['documents_parsed']}/{c['documents_found']} documents parsed, "
              f"{c['amendments_parsed']} amendments, "
              f"{c['roll_call_numbers_covered']}/{c['roll_call_amendment_numbers']} "
              f"roll-call amendment numbers covered")
    return index


def coverage_table(indexes: list[dict]) -> str:
    """A one-line-per-procedure summary of what was found, for the run log."""
    head = (f"{'procedure':<16} {'docs':>9}  {'amendments':>10}  {'RCV numbers covered':>20}\n"
            + "-" * 62)
    rows = [head]
    for index in indexes:
        c = index["coverage"]
        docs = f"{c['documents_parsed']}/{c['documents_found']}"
        if c["roll_call_amendment_numbers"]:
            cover = (f"{c['roll_call_numbers_covered']}/{c['roll_call_amendment_numbers']}"
                     f" ({c['roll_call_numbers_covered'] / c['roll_call_amendment_numbers']:.0%})")
        else:
            cover = "none referenced"
        rows.append(f"{index['procedure_ref']:<16} {docs:>9}  "
                    f"{c['amendments_parsed']:>10}  {cover:>20}")
    return "\n".join(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--procedure", action="append",
                        help="procedure reference; repeatable. Default: the frozen "
                             "slate plus the two named reserves.")
    parser.add_argument("--refresh", action="store_true",
                        help="re-fetch the document index and the PDFs even when cached")
    parser.add_argument("--limit", type=int,
                        help="stop after N documents per procedure (smoke test)")
    args = parser.parse_args(argv)

    procedures = args.procedure or list(SLATE) + list(RESERVES)
    if not DB_PATH.exists():
        print(f"{DB_PATH} is missing; run `make data` first.")
        return 1

    print(f"Tabled amendments for {len(procedures)} procedure(s). "
          f"$0 in LLM cost; public EP sources only, sequential with a {DELAY}s delay.")
    indexes = [build(ref, refresh=args.refresh, limit=args.limit) for ref in procedures]

    print("\n" + coverage_table(indexes))
    summary = AMENDMENTS / "coverage.json"
    summary.write_text(json.dumps(
        {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "procedures": [{"procedure_ref": i["procedure_ref"], **i["coverage"]} for i in indexes]},
        indent=1), encoding="utf-8")
    print(f"\nwrote {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
