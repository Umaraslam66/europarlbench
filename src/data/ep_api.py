"""Enrich MEPs from the European Parliament Open Data API (JSON-LD, no auth).

For every MEP of parliamentary term 10 we pull national political party, country and
committee memberships with dates, and write them into the SQLite database as
`mep_details` (one row per MEP) and `mep_committees` (one row per committee stint).

Every HTTP response is cached under data/cache/ep_api/, so a second run is free.
The API is polite-only: modest concurrency and a small delay between requests.
"""

from __future__ import annotations

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from tqdm import tqdm

from .paths import DB_PATH, EP_API_CACHE, ensure_dirs

BASE = "https://data.europarl.europa.eu/api/v2"
TERM = 10
WORKERS = 3
DELAY = 0.4  # seconds, per request, inside each worker
MAX_RETRIES = 6  # the API returns 429 readily; back off and try again

NATIONAL_PARTY = "def/ep-entities/NATIONAL_POLITICAL_GROUP"
EU_GROUP = "def/ep-entities/EU_POLITICAL_GROUP"
COMMITTEE_CLASSES = (
    "def/ep-entities/COMMITTEE_PARLIAMENTARY_STANDING",
    "def/ep-entities/COMMITTEE_PARLIAMENTARY_SPECIAL",
    "def/ep-entities/COMMITTEE_PARLIAMENTARY_SUB",
    "def/ep-entities/COMMITTEE_INQUIRY",
)

_session = requests.Session()
_session.headers.update({"Accept": "application/ld+json", "User-Agent": "EuroParlBench/0.1"})


def _get_json(url: str, params: dict[str, Any], cache_name: str) -> dict:
    """GET with an on-disk cache. cache_name is the filename under data/cache/ep_api/."""
    ensure_dirs()
    path = EP_API_CACHE / cache_name
    if path.exists() and path.stat().st_size > 0:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    params = {**params, "format": "application/ld+json"}
    payload = None
    for attempt in range(MAX_RETRIES):
        resp = _session.get(url, params=params, timeout=60)
        time.sleep(DELAY)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = float(resp.headers.get("Retry-After") or 0) or min(60, 2**attempt)
            time.sleep(wait)
            continue
        if resp.status_code == 404:
            return {"data": []}
        resp.raise_for_status()
        payload = resp.json()
        break
    if payload is None:
        raise RuntimeError(f"gave up on {url} after {MAX_RETRIES} attempts (rate limited)")
    tmp = path.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    tmp.replace(path)
    return payload


def list_term_meps(term: int = TERM) -> list[str]:
    """All MEP ids that sat in the given parliamentary term (including replacements)."""
    payload = _get_json(
        f"{BASE}/meps",
        {"parliamentary-term": term, "limit": 2000, "offset": 0},
        f"meps_term{term}.json",
    )
    return [row["identifier"] for row in payload.get("data", [])]


def fetch_mep(mep_id: str) -> dict | None:
    payload = _get_json(f"{BASE}/meps/{mep_id}", {}, f"mep_{mep_id}.json")
    data = payload.get("data") or []
    return data[0] if data else None


def fetch_org(org_id: str) -> dict | None:
    payload = _get_json(f"{BASE}/corporate-bodies/{org_id}", {}, f"org_{org_id}.json")
    data = payload.get("data") or []
    return data[0] if data else None


def _en(value: Any) -> str | None:
    """prefLabel/altLabel come back either as a plain string or a language dict."""
    if isinstance(value, dict):
        return value.get("en") or next(iter(value.values()), None)
    return value


def _period(membership: dict) -> tuple[str | None, str | None]:
    period = membership.get("memberDuring") or {}
    return period.get("startDate"), period.get("endDate")


def _country(person: dict) -> str | None:
    uri = person.get("citizenship")
    return uri.rsplit("/", 1)[-1] if isinstance(uri, str) else None


def _memberships(person: dict) -> list[dict]:
    raw = person.get("hasMembership") or []
    return [m for m in raw if isinstance(m, dict)]


TERM10_START = "2024-07-16"


def _overlaps_term10(membership: dict) -> bool:
    """True when the membership is still open or ended during term 10."""
    _, end = _period(membership)
    return end is None or end >= TERM10_START


def _org_id(membership: dict) -> str | None:
    org = membership.get("organization")
    if isinstance(org, list):
        org = org[0] if org else None
    return org.rsplit("/", 1)[-1] if isinstance(org, str) else None


def _latest(rows: list[tuple[str | None, str | None, Any]]) -> Any:
    """Pick the record that is open-ended, else the one with the latest start date."""
    if not rows:
        return None
    open_ended = [r for r in rows if not r[1]]
    pool = open_ended or rows
    return max(pool, key=lambda r: r[0] or "")[2]


def build_rows(people: list[dict], org_lookup: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    details: list[dict] = []
    committees: list[dict] = []

    for person in people:
        mep_id = int(person["identifier"])
        party_candidates = []
        group_candidates = []

        for m in _memberships(person):
            if not _overlaps_term10(m):
                continue  # pre-term-10 history is not what we are grounding agents on
            cls = m.get("membershipClassification")
            org_id = _org_id(m)
            if not org_id:
                continue
            org = org_lookup.get(org_id) or {}
            start, end = _period(m)
            label = org.get("label")
            full = _en(org.get("prefLabel")) or label

            if cls == NATIONAL_PARTY:
                party_candidates.append((start, end, (label, full)))
            elif cls == EU_GROUP:
                group_candidates.append((start, end, (label, full)))
            elif cls in COMMITTEE_CLASSES:
                committees.append(
                    {
                        "mep_id": mep_id,
                        "committee_code": label,
                        "committee_label": full,
                        "committee_type": cls.rsplit("/", 1)[-1],
                        "role": (m.get("role") or "").rsplit("/", 1)[-1] or None,
                        "start_date": start,
                        "end_date": end,
                    }
                )

        party = _latest(party_candidates) or (None, None)
        group = _latest(group_candidates) or (None, None)
        current = sorted(
            {c["committee_code"] for c in committees if c["mep_id"] == mep_id and not c["end_date"] and c["committee_code"]}
        )

        details.append(
            {
                "mep_id": mep_id,
                "full_name": person.get("label"),
                "family_name": person.get("familyName"),
                "given_name": person.get("givenName"),
                "country_code": _country(person),
                "national_party": party[0],
                "national_party_full": party[1],
                "ep_group_label": group[0],
                "ep_group_full": group[1],
                "current_committees": ",".join(current) or None,
                "photo_url": person.get("img"),
            }
        )

    return details, committees


def enrich(term: int = TERM) -> dict[str, int]:
    ensure_dirs()
    ids = list_term_meps(term)
    print(f"EP Open Data: {len(ids)} MEPs in term {term}")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        people = list(
            tqdm(pool.map(fetch_mep, ids), total=len(ids), desc="  MEP records", unit="mep")
        )
    people = [p for p in people if p]

    # Many MEPs have decades of memberships. We only need the organisations attached to
    # memberships that overlap term 10, which roughly halves the number of lookups.
    org_ids = sorted(
        {
            oid
            for p in people
            for m in _memberships(p)
            if (oid := _org_id(m)) and _overlaps_term10(m)
        }
    )
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        orgs = list(
            tqdm(pool.map(fetch_org, org_ids), total=len(org_ids), desc="  organisations", unit="org")
        )
    org_lookup = {o["identifier"]: o for o in orgs if o and "identifier" in o}

    details, committees = build_rows(people, org_lookup)

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("DROP TABLE IF EXISTS mep_details")
        conn.execute(
            """CREATE TABLE mep_details (
                mep_id INTEGER PRIMARY KEY,
                full_name TEXT, family_name TEXT, given_name TEXT,
                country_code TEXT,
                national_party TEXT, national_party_full TEXT,
                ep_group_label TEXT, ep_group_full TEXT,
                current_committees TEXT, photo_url TEXT)"""
        )
        conn.executemany(
            """INSERT OR REPLACE INTO mep_details VALUES
               (:mep_id,:full_name,:family_name,:given_name,:country_code,
                :national_party,:national_party_full,:ep_group_label,:ep_group_full,
                :current_committees,:photo_url)""",
            details,
        )
        conn.execute("DROP TABLE IF EXISTS mep_committees")
        conn.execute(
            """CREATE TABLE mep_committees (
                mep_id INTEGER, committee_code TEXT, committee_label TEXT,
                committee_type TEXT, role TEXT, start_date TEXT, end_date TEXT)"""
        )
        conn.executemany(
            """INSERT INTO mep_committees VALUES
               (:mep_id,:committee_code,:committee_label,:committee_type,:role,:start_date,:end_date)""",
            committees,
        )
        conn.execute("CREATE INDEX idx_mep_committees_mep ON mep_committees (mep_id)")
        conn.execute("CREATE INDEX idx_mep_committees_code ON mep_committees (committee_code)")
        conn.commit()
    finally:
        conn.close()

    print(f"  mep_details    {len(details):>6,} rows")
    print(f"  mep_committees {len(committees):>6,} rows")
    return {"mep_details": len(details), "mep_committees": len(committees)}


def verify_id_join(sample: int = 8) -> None:
    """Sanity-check that EP Open Data ids and HowTheyVote member ids are the same ids.

    We compare names for a handful of well-known MEPs; if they line up, the join is
    a plain id join and nothing name-based is needed.
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            """SELECT m.id, m.first_name, m.last_name, m.country_code,
                      d.given_name, d.family_name, d.country_code
               FROM members m JOIN mep_details d ON d.mep_id = m.id
               ORDER BY m.id LIMIT ?""",
            (sample,),
        ).fetchall()
        matched = conn.execute(
            "SELECT COUNT(*) FROM members m JOIN mep_details d ON d.mep_id = m.id"
        ).fetchone()[0]
        seated = conn.execute(
            """SELECT COUNT(*) FROM (SELECT DISTINCT member_id FROM group_memberships
               WHERE term=10 AND end_date IS NULL) s
               JOIN mep_details d ON d.mep_id = s.member_id"""
        ).fetchone()[0]
    finally:
        conn.close()

    print(f"\nMEP id join check: {matched} HowTheyVote members match an EP Open Data id "
          f"({seated} of the currently seated MEPs covered)")
    for r in rows:
        agree = (r[1] or "").lower() == (r[4] or "").lower() and (r[2] or "").lower() == (r[5] or "").lower()
        print(f"  id {r[0]:>6}  HTV: {r[1]} {r[2]} ({r[3]})  |  EP: {r[4]} {r[5]} ({r[6]})  "
              f"{'names agree' if agree else 'NAMES DIFFER'}")


def main() -> int:
    enrich()
    verify_id_join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
