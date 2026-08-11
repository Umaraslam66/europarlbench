"""Fetch and cache the text behind a vote: the OEIL procedure file and the adopted text.

Two sources, both public and key-free:

* OEIL (the EP Legislative Observatory) has a procedure file per `procedure_reference`,
  with the title, policy subjects, status and a written summary of what was adopted.
* The EP Open Data API resolves a `texts_adopted_reference` such as ``P10_TA(2025)0002``
  to an ELI record, from which we take the English XML of the full adopted text.

Everything is cached under data/cache/oeil/ so nothing is fetched twice. Nothing here
bulk-fetches: callers ask for one vote at a time.

NOTE for later stages: OEIL summaries often state the vote result ("adopted by 567 votes
to 25"). That is ground truth leaking into the agent's input. Strip it before any text
from here is put in front of a simulated MEP.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, asdict

import requests
from bs4 import BeautifulSoup

from .paths import DB_PATH, OEIL_CACHE, ensure_dirs

OEIL_PROCEDURE = "https://oeil.europarl.europa.eu/oeil/en/procedure-file?reference={ref}"
OEIL_SUMMARY = "https://oeil.europarl.europa.eu/oeil/en/document-summary?id={sid}"
ADOPTED_TEXT_API = "https://data.europarl.europa.eu/api/v2/adopted-texts/{ident}"
DISTRIBUTION = "https://data.europarl.europa.eu/distribution/doc/{ident}_en.xml"

DELAY = 0.5
MAX_RETRIES = 5

_session = requests.Session()
_session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; EuroParlBench/0.1)"})


@dataclass
class BillText:
    vote_id: int
    procedure_reference: str | None
    texts_adopted_reference: str | None
    title: str | None
    subjects: list[str]
    status: str | None
    procedure_summary: str | None
    adopted_text: str | None
    notes: list[str]


# ---------------------------------------------------------------- fetch helpers

def _cache_path(kind: str, key: str) -> "object":
    ensure_dirs()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", key)[:80]
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    return OEIL_CACHE / f"{kind}_{safe}_{digest}.txt"


def _fetch(url: str, kind: str, key: str) -> str | None:
    """GET text with an on-disk cache. Returns None when the resource is unavailable."""
    path = _cache_path(kind, key)
    if path.exists():
        text = path.read_text(encoding="utf-8")
        return text or None

    body: str | None = None
    for attempt in range(MAX_RETRIES):
        resp = _session.get(url, timeout=90)
        time.sleep(DELAY)
        if resp.status_code in (202, 429) or resp.status_code >= 500:
            time.sleep(min(30, 2**attempt))
            continue
        if resp.status_code == 404:
            break
        resp.raise_for_status()
        body = resp.text
        break

    path.write_text(body or "", encoding="utf-8")
    return body


# ---------------------------------------------------------------- OEIL parsing

def _clean(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text)


def _field_after(lines: list[str], label: str, limit: int = 4) -> list[str]:
    """OEIL renders label/value pairs as consecutive lines. Grab what follows a label."""
    out: list[str] = []
    for i, line in enumerate(lines):
        if line.strip() == label:
            for value in lines[i + 1 : i + 1 + limit]:
                if value in ("Status", "Subject", "Geographical area", "Key events", "pdf"):
                    break
                out.append(value)
            break
    return out


def parse_procedure(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")

    summary_ids = [
        m.group(1)
        for a in soup.find_all("a", href=True)
        if (m := re.search(r"document-summary\?id=(\d+)", a["href"]))
    ]

    text = _clean(soup)
    lines = [ln for ln in text.split("\n") if ln.strip()]

    # The useful part of the page starts at the procedure reference heading.
    start = next((i for i, ln in enumerate(lines) if re.fullmatch(r"\d{4}/\d{4}\([A-Z]+\)", ln)), 0)
    lines = lines[start:]

    title = next(
        (ln for ln in lines[1:8] if len(ln) > 25 and ln.lower() not in {"basic information", "full procedure"}),
        None,
    )

    return {
        "title": title,
        "subjects": _field_after(lines, "Subject", limit=6),
        "status": (_field_after(lines, "Status", limit=1) or [None])[0],
        "summary_ids": list(dict.fromkeys(summary_ids)),
        "page_text": "\n".join(lines),
    }


def parse_summary(html: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    main = soup.find("main") or soup.body
    if main is None:
        return None
    text = _clean(main)
    return text or None


# ---------------------------------------------------------------- adopted text

def adopted_text_identifier(reference: str) -> str | None:
    """``P10_TA(2025)0002`` -> ``TA-10-2025-0002`` (the EP Open Data document id)."""
    m = re.match(r"P(\d+)_TA\((\d{4})\)(\d+)", reference.strip())
    if not m:
        return None
    term, year, number = m.groups()
    return f"TA-{term}-{year}-{int(number):04d}"


def fetch_adopted_text(reference: str) -> tuple[str | None, str]:
    """Return (plain text, note). Note explains any failure."""
    ident = adopted_text_identifier(reference)
    if not ident:
        return None, f"could not parse texts_adopted_reference {reference!r}"

    meta_raw = _fetch(
        ADOPTED_TEXT_API.format(ident=ident) + "?format=application%2Fld%2Bjson",
        "ta_meta",
        ident,
    )
    if not meta_raw:
        return None, f"no adopted-texts record for {ident}"
    try:
        json.loads(meta_raw)
    except json.JSONDecodeError:
        return None, f"adopted-texts record for {ident} was not JSON"

    xml = _fetch(DISTRIBUTION.format(ident=ident), "ta_xml", ident)
    if not xml:
        return None, f"no English XML distribution for {ident}"

    soup = BeautifulSoup(xml, "xml")
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True))
    return (text or None), f"adopted text {ident} ({len(text)} chars)"


# ---------------------------------------------------------------- public entry point

def get_bill_text(vote: dict) -> BillText:
    """Given a row from the `votes` table, retrieve and cache its background text."""
    notes: list[str] = []
    ref = vote.get("procedure_reference")
    ta_ref = vote.get("texts_adopted_reference")

    title = vote.get("procedure_title") or vote.get("display_title")
    subjects: list[str] = []
    status = None
    summary_text = None

    if ref:
        html = _fetch(OEIL_PROCEDURE.format(ref=ref), "proc", ref)
        if html:
            parsed = parse_procedure(html)
            title = parsed["title"] or title
            subjects = parsed["subjects"]
            status = parsed["status"]
            summaries = []
            for sid in parsed["summary_ids"]:
                page = _fetch(OEIL_SUMMARY.format(sid=sid), "summary", sid)
                if page and (body := parse_summary(page)):
                    summaries.append(body)
            summary_text = "\n\n---\n\n".join(summaries) or None
            notes.append(f"OEIL procedure file fetched ({len(parsed['summary_ids'])} summaries)")
        else:
            notes.append(f"OEIL procedure file for {ref} unavailable")
    else:
        notes.append("vote has no procedure_reference")

    adopted = None
    if ta_ref:
        adopted, note = fetch_adopted_text(ta_ref)
        notes.append(note)
    else:
        notes.append("vote has no texts_adopted_reference")

    return BillText(
        vote_id=int(vote["id"]),
        procedure_reference=ref,
        texts_adopted_reference=ta_ref,
        title=title,
        subjects=subjects,
        status=status,
        procedure_summary=summary_text,
        adopted_text=adopted,
        notes=notes,
    )


def get_bill_text_for_vote_id(vote_id: int) -> BillText:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM votes WHERE id = ?", (vote_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise KeyError(f"no vote with id {vote_id}")
    return get_bill_text(dict(row))


# ---------------------------------------------------------------- smoke test

def smoke_test() -> int:
    """Run against three real 2025-2026 votes: with adopted text, without, and one more."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        with_text = conn.execute(
            """SELECT * FROM votes WHERE is_main=1 AND timestamp >= '2025-01-01'
               AND texts_adopted_reference IS NOT NULL AND procedure_reference IS NOT NULL
               ORDER BY timestamp LIMIT 1"""
        ).fetchone()
        without_text = conn.execute(
            """SELECT * FROM votes WHERE is_main=1 AND timestamp >= '2025-01-01'
               AND texts_adopted_reference IS NULL AND procedure_reference IS NOT NULL
               ORDER BY timestamp LIMIT 1"""
        ).fetchone()
        recent = conn.execute(
            """SELECT * FROM votes WHERE is_main=1 AND timestamp >= '2026-01-01'
               AND texts_adopted_reference IS NOT NULL AND procedure_reference IS NOT NULL
               ORDER BY timestamp DESC LIMIT 1"""
        ).fetchone()
    finally:
        conn.close()

    print("Bill-text smoke test (3 votes, cached under data/cache/oeil/):")
    failures = 0
    for label, row in [("with adopted text", with_text), ("no adopted text", without_text), ("most recent 2026", recent)]:
        if row is None:
            print(f"  [{label}] no matching vote in the database")
            failures += 1
            continue
        bt = get_bill_text(dict(row))
        print(f"\n  [{label}] vote {bt.vote_id}  {row['timestamp']}  {bt.procedure_reference}")
        print(f"    title    : {(bt.title or '')[:100]}")
        print(f"    subjects : {'; '.join(bt.subjects) or '(none)'}")
        print(f"    status   : {bt.status}")
        print(f"    summary  : {len(bt.procedure_summary or '')} chars")
        print(f"    adopted  : {len(bt.adopted_text or '')} chars")
        for n in bt.notes:
            print(f"    note     : {n}")
        if not bt.procedure_summary and not bt.adopted_text:
            failures += 1
    return failures


def main() -> int:
    failures = smoke_test()
    print(f"\nSmoke test finished with {failures} vote(s) yielding no text at all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
