"""The bill context an agent sees, and the code that strips the answer out of it.

Leakage control is the law here. OEIL procedure summaries are written *after* the
vote. They say "adopted by 567 votes to 25, with 66 abstentions", they name the
groups that tabled the text, and the procedure file keeps growing for months
afterwards. Handing any of that to an agent and then scoring its prediction
measures nothing.

Two mechanisms, both in code, neither in the prompt:

**1. Date filtering.** An OEIL procedure summary arrives as a series of blocks,
each headed by its title, its procedure reference and its own date. We keep
blocks dated on or before the vote and drop everything later. A block whose date
cannot be parsed is dropped rather than risked.

**2. Sentence-level stripping** (`strip_outcomes`). Every remaining sentence is
tested against five families of pattern. A sentence that matches any of them is
removed whole — not edited, removed — because a half-scrubbed sentence is worse
than no sentence. The families are listed in `STRIP_FAMILIES` below and each
removal is recorded with the family that caused it, so the stripping can be
audited without reading the regexes.

The bias is deliberately toward cutting too much. Losing a paragraph of bill
description costs a little accuracy. Leaking one tally invalidates the run.

**Known judgment call: the vote-day block.** The summary written on the day of
the vote is usually the only substantive description of what was voted on —
for the resolution-type votes that dominate the sets it is often the *only*
block that exists. We keep it and strip it hard, rather than drop it and leave
the agent with a bare title. It is still an after-the-fact write-up, so its
framing ("Parliament called for X") weakly implies the text passed. Set
`include_vote_day_summary=False` to drop it and see the cost.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date

from ..data.bill_text import get_bill_text
from ..data.paths import DB_PATH

#: Default ceiling on the summary portion of the context, in characters.
DEFAULT_MAX_CONTEXT_CHARS = 6000

# --------------------------------------------------------------------------
# The pattern families. One entry per family; the name is what gets logged.
# --------------------------------------------------------------------------

_NUM = r"\d[\d  ,.]*"

#: Political groups across terms 9 and 10, in the spellings OEIL actually uses.
_GROUPS = r"""(?:
    EPP | S\s?&\s?D | ECR | GUE/NGL | EUL/NGL | ALDE | EFDD | ENF | ID | PfE | ESN
  | Renew(?:\s+Europe)? | Greens?/EFA | Verts/ALE
  | European\s+People['’]s\s+Party
  | Socialists\s+and\s+Democrats
  | European\s+Conservatives\s+and\s+Reformists
  | Patriots\s+for\s+Europe
  | Europe\s+of\s+Sovereign\s+Nations
  | Identity\s+and\s+Democracy
  | The\s+Left(?:\s+group)?
  | non-attached\s+Members?
)"""

_OUTCOME_VERB = r"""(?:
    adopted | rejected | approved | carried | passed | endorsed | ratified
  | voted | turned\s+down | threw\s+out | gave\s+its\s+consent | consented
  | granted\s+discharge | refused\s+discharge | did\s+not\s+adopt | failed\s+to\s+adopt
  | was\s+not\s+adopted | were\s+not\s+adopted | agreed\s+to\s+the\s+text
)"""

#: Verbs of *editing the text*. When Parliament, the plenary or "Members" is the
#: actor of one of these, OEIL is describing what the House did to the bill —
#: which is the outcome. Verbs of opinion (stressed, regretted, urged, welcomed,
#: called for, noted, recalled, reiterated, condemned, demanded) are deliberately
#: absent: those are bill content and must survive.
_EDIT_VERB = r"""(?:
    supported | clarified | introduced | inserted | added | deleted | removed
  | amended | modified | redrafted | reworded | replaced | strengthened
  | tightened | loosened | broadened | narrowed | extended | lowered | raised
  | specified | backed | endorsed | voted | adopted | approved | rejected
  | agreed\s+to | made\s+changes | brought\s+in | set\s+the\s+threshold
)"""

_CHAMBER = r"""(?:
    European\s+Parliament | Parliament | plenary | MEPs | Members\b | the\s+House
  | Committee\s+on\s+\w | the\s+committee | committee\s+responsible
  | the\s+Council | the\s+Assembly | co-legislators
)"""

STRIP_FAMILIES: dict[str, list[str]] = {
    # 1. Numeric vote tallies, in every phrasing OEIL uses.
    "vote_tally": [
        rf"\b{_NUM}\s*votes?\s+to\s+{_NUM}",
        rf"\bby\s+{_NUM}\s*votes?\b",
        rf"\b{_NUM}\s*(?:votes?\s+)?(?:in\s+favou?r|against|abstentions?|abstaining)\b",
        rf"\bwith\s+{_NUM}\s*abstentions?\b",
        rf"\b{_NUM}\s*(?:MEPs?|Members?)\s+vot",
        r"\bvotes\s*[:=]\s*\d",
        r"\bvote\s+(?:count|result|totals?)\b",
        r"\b(?:for|against|abstention)s?\s*:\s*\d",
        r"\bunanimously\b",
        r"\bby\s+(?:a\s+)?(?:large|clear|narrow|simple|qualified|absolute|overwhelming|show\s+of\s+hands)\s+majority\b",
        r"\bmajority\s+of\s+\d",
        r"\broll-?call\s+vote\b",
        r"\bresult\s+of\s+the\s+vote\b",
    ],
    # 2. Who tabled, sponsored or signed the text.
    "sponsorship": [
        r"\btabled\s+by\b",
        r"\bon\s+behalf\s+of\s+the\b[^.;]{0,80}?\bGroups?\b",
        r"\bco-?signed\s+by\b",
        r"\bjoint\s+motion\s+for\s+a\s+resolution\b",
        r"\bmotions?\s+for\s+(?:a\s+)?resolutions?\s+(?:tabled|submitted|lodged)\b",
        r"\b(?:submitted|lodged|presented)\s+by\s+the\b[^.;]{0,60}?\bGroups?\b",
        r"\bsupported\s+by\s+the\b[^.;]{0,60}?\bGroups?\b",
    ],
    # 3. Any named political group at all. Group names essentially never appear
    #    in substantive bill description, so their presence means attribution.
    "group_named": [
        rf"(?<![\w/]){_GROUPS}(?![\w/])",
        r"\bthe\s+[A-Z][\w/&'’-]{1,30}\s+Group\b",
        r"\bpolitical\s+groups?\b",
    ],
    # 4. An outcome verb applied to the chamber or the committee.
    "outcome_statement": [
        rf"\b{_CHAMBER}\b[^.;]{{0,120}}?\b{_OUTCOME_VERB}\b",
        rf"\b{_OUTCOME_VERB}\b[^.;]{{0,60}}?\bby\s+{_CHAMBER}\b",
        r"\bthe\s+(?:report|resolution|proposal|text|amendments?|motion|recommendation|"
        r"legislative\s+resolution|objection)\s+(?:was|were)\s+(?:not\s+)?"
        r"(?:adopted|rejected|approved|carried|passed|endorsed)\b",
        r"\bwas\s+(?:not\s+)?(?:adopted|rejected|approved|carried|passed|endorsed)\s+"
        r"(?:in\s+plenary|at\s+first\s+reading|by\s+the\s+plenary)\b",
    ],
    # 6. OEIL narrating the plenary's own action on this text. Formulaic, and
    #    distinct from legitimate bill content. The discriminator is the verb:
    #    verbs of *editing the text* die, verbs of *expressing a view* live.
    #    "Parliament supported the introduction of a threshold" is the outcome;
    #    "Members stressed that..." and "Parliament welcomed the adoption of the
    #    recast regulation" (an older act, named as background) are content.
    "plenary_action_narration": [
        # (a) Discharge decisions. On a DEC procedure the grant/refuse/postpone
        #     verb *is* the answer, so any sentence pairing it with "discharge"
        #     goes, including committee recommendations that telegraph it.
        r"\bdischarge\b[^.;]{0,140}?\b(?:grant|grants|granted|granting|refuse|refuses|"
        r"refused|refusing|postpone|postpones|postponed|postponing|clos(?:e|ed|ing))\b",
        r"\b(?:grant|grants|granted|granting|refuse|refuses|refused|refusing|postpone|"
        r"postpones|postponed|postponing|clos(?:e|ed|ing))\b[^.;]{0,140}?\bdischarge\b",
        r"\bdecision\s+on\s+(?:the\s+)?discharge\b",
        # (b) Plenary amendment narration.
        rf"\b(?:Parliament|plenary|Members|MEPs|the\s+House)\b[^.;]{{0,70}}?\b{_EDIT_VERB}\b",
        r"\b(?:main\s+)?amendments?\s+adopted\b",
        r"\bthe\s+main\s+amendments?\b",
        r"\b(?:adopted|agreed|voted|tabled)\s+in\s+plenary\b",
        r"\bin\s+plenary\s+(?:session\s+)?(?:are|were|is|was)\b",
        r"\bwith\s+th(?:ese|is)\s+amendments?\b",
        r"\bas\s+amended\s+by\s+(?:the\s+)?(?:European\s+)?Parliament\b",
        r"\bthe\s+text\s+as\s+amended\b",
        r"\bin\s+its\s+(?:first-reading\s+|negotiating\s+)?position\b",
        r"\bParliament['’]s\s+(?:first-reading\s+)?(?:position|amendments)\b",
        # (c) Attribution of enacted content, with no action verb at all. OEIL
        #     writes "According to Parliament, companies will have an additional
        #     year" and "The amendments made by the Members will also reduce...":
        #     amendment content stated as fact, attributed to the plenary. The
        #     verb-keyed rules above cannot see these. Committee attribution is
        #     left alone — a committee report is pre-vote — but "proposed by the
        #     Members" is not, because on an after-the-fact summary an amendment
        #     attributed to plenary actors is one the plenary carried.
        r"\bAccording\s+to\s+(?:the\s+)?(?:European\s+)?"
        r"(?:Parliament|Members|MEPs|plenary|the\s+House)\b",
        r"\b(?:amendments?|changes?|modifications?|additions?|deletions?|text|version|"
        r"wording|provisions?|proposals?)\s+(?:made|introduced|proposed|tabled|adopted|"
        r"put\s+forward|brought\s+in|sought)\s+by\s+(?:the\s+)?(?:European\s+)?"
        r"(?:Parliament|Members|MEPs|plenary|the\s+House)\b",
        r"\b(?:the\s+)?(?:Members|MEPs)['’]\s+(?:amendments?|changes?|version|text|"
        r"position|proposals?|wording)\b",
        r"\bParliament['’]s\s+(?:amendments?|changes?|version|text|wording|proposals?)\b",
        r"\bat\s+the\s+(?:request|initiative|insistence)\s+of\s+(?:the\s+)?"
        r"(?:Parliament|Members|MEPs)\b",
    ],
    # 5. OEIL's standard post-vote trailers and status strings.
    "procedure_trailer": [
        r"\b(?:Committee\s+report|Budgetary\s+text|Recommendation)\s+tabled\s+for\s+plenary\b",
        r"\btabled\s+for\s+plenary\b",
        r"\breport\s+referred\s+back\s+to\s+committee\b",
        r"^\s*Text\s+adopted\s+by\s+Parliament",
        r"^\s*Decision\s+by\s+Parliament",
        r"^\s*Legislative\s+resolution\b.{0,80}$",
        r"^\s*Procedure\s+completed\b",
        r"^\s*Commission\s+response\s+to\s+text\s+adopted",
        r"\bentered\s+into\s+force\s+on\b",
        r"\bpublished\s+in\s+the\s+Official\s+Journal\b",
        r"\bthe\s+final\s+act\s+(?:was|has\s+been)\s+signed\b",
    ],
}

_COMPILED = {
    name: [re.compile(p, re.IGNORECASE | re.VERBOSE) for p in pats]
    for name, pats in STRIP_FAMILIES.items()
}

#: Rapporteur credit lines carry a group tag: "the report by X ADEMOV (EPP, BG)".
#: These are removed inline rather than by cutting the sentence, because the rest
#: of the sentence describes the report. The group tag itself must not survive.
_RAPPORTEUR_TAG = re.compile(
    rf"\(\s*{_GROUPS}\s*(?:,\s*[A-Z]{{2}}\s*)?\)", re.IGNORECASE | re.VERBOSE
)

_BULLET = re.compile(r"^\s*(?:[-–—•*]|\(?[a-z0-9]{1,3}[.)])\s+")
_DATE_LINE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_PROC_REF_LINE = re.compile(r"^\d{4}/\d{4}\([A-Z]+\)$")
_BLOCK_SEP = "\n\n---\n\n"


# --------------------------------------------------------------------------
# The stripper
# --------------------------------------------------------------------------


@dataclass
class StripResult:
    text: str
    kept_units: int = 0
    removed_units: int = 0
    #: (family, the text that was removed) — for auditing, never shown to an agent.
    removals: list[tuple[str, str]] = field(default_factory=list)

    @property
    def removed_by_family(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for family, _ in self.removals:
            out[family] = out.get(family, 0) + 1
        return out


def _unwrap(text: str) -> list[str]:
    """OEIL hard-wraps mid-sentence. Rejoin wrapped lines into real units."""
    units: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            units.append(re.sub(r"\s+", " ", " ".join(buffer)).strip())
            buffer.clear()

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            flush()
            continue
        if _BULLET.match(line):
            flush()
        buffer.append(line)
    flush()
    return [u for u in units if u]


def _sentences(unit: str) -> list[str]:
    """Split a paragraph into sentences. Bullets stay whole."""
    if _BULLET.match(unit):
        return [unit]
    parts = re.split(r"(?<=[.!?])\s+(?=[\"“(A-Z])", unit)
    return [p.strip() for p in parts if p.strip()]


def _match_family(sentence: str) -> str | None:
    for name, patterns in _COMPILED.items():
        for pat in patterns:
            if pat.search(sentence):
                return name
    return None


def strip_outcomes(text: str | None) -> StripResult:
    """Remove every sentence that states an outcome, a tally or a sponsor.

    Sentences are removed whole. The result is re-tested afterwards, so the
    output of this function is a fixed point: running it twice changes nothing.
    """
    if not text:
        return StripResult(text="")

    kept: list[str] = []
    result = StripResult(text="")

    for unit in _unwrap(text):
        pieces: list[str] = []
        for sentence in _sentences(unit):
            cleaned = _RAPPORTEUR_TAG.sub("", sentence).strip()
            cleaned = re.sub(r"\s{2,}", " ", cleaned)
            family = _match_family(cleaned)
            if family is not None:
                result.removals.append((family, sentence))
                result.removed_units += 1
                continue
            pieces.append(cleaned)
            result.kept_units += 1
        if pieces:
            kept.append(" ".join(pieces) if not _BULLET.match(unit) else pieces[0])

    # Second pass. If anything still matches, drop it — the run is worth more
    # than the paragraph.
    survivors: list[str] = []
    for unit in kept:
        family = _match_family(unit)
        if family is not None:
            result.removals.append((f"{family}:second_pass", unit))
            result.removed_units += 1
            result.kept_units -= 1
            continue
        survivors.append(unit)

    result.text = "\n".join(survivors).strip()
    return result


def contains_leak(text: str) -> list[tuple[str, str]]:
    """Self-check used by tests and the audit script. Empty list means clean."""
    hits: list[tuple[str, str]] = []
    for unit in _unwrap(text):
        for sentence in _sentences(unit):
            family = _match_family(sentence)
            if family is not None:
                hits.append((family, sentence))
    return hits


# --------------------------------------------------------------------------
# Blocks and dates
# --------------------------------------------------------------------------


@dataclass
class SummaryBlock:
    stage_date: date | None
    body: str
    dropped_reason: str | None = None


def split_summary_blocks(summary: str) -> list[SummaryBlock]:
    """Split an OEIL summary into dated blocks, header lines removed.

    Each block starts with the procedure title, the procedure reference and a
    ``dd/mm/yyyy`` date. A block with no parsable date is returned with
    ``stage_date=None`` so the caller can drop it.
    """
    blocks: list[SummaryBlock] = []
    for raw in summary.split(_BLOCK_SEP):
        lines = [ln.strip() for ln in raw.split("\n")]
        stage_date = None
        body_start = 0
        for i, line in enumerate(lines[:8]):
            m = _DATE_LINE.match(line)
            if m:
                d, mo, y = (int(x) for x in m.groups())
                try:
                    stage_date = date(y, mo, d)
                except ValueError:
                    stage_date = None
                body_start = i + 1
                break
            if _PROC_REF_LINE.match(line) or i == 0:
                body_start = i + 1
        body = "\n".join(lines[body_start:]).strip()
        blocks.append(SummaryBlock(stage_date=stage_date, body=body))
    return blocks


# --------------------------------------------------------------------------
# The context object
# --------------------------------------------------------------------------


@dataclass
class BillContext:
    vote_id: int
    vote_date: date
    title: str
    procedure_reference: str | None
    procedure_type: str | None
    policy_areas: list[str]
    summary: str
    #: Provenance, for the audit trail. Never rendered into a prompt.
    blocks_total: int = 0
    blocks_kept: int = 0
    blocks_dropped_future: int = 0
    blocks_dropped_undated: int = 0
    removed_by_family: dict[str, int] = field(default_factory=dict)
    truncated: bool = False

    def render(self) -> str:
        lines = [
            "=== BILL BEFORE THE HOUSE ===",
            f"Title: {self.title}",
        ]
        if self.procedure_reference:
            lines.append(f"Procedure reference: {self.procedure_reference}")
        if self.procedure_type:
            lines.append(f"Procedure type: {self.procedure_type}")
        if self.policy_areas:
            lines.append("Policy areas: " + "; ".join(self.policy_areas))
        lines.append(f"Date of the vote: {self.vote_date.isoformat()}")
        lines.append("")
        if self.summary:
            lines.append("What the text is about:")
            lines.append(self.summary)
        else:
            lines.append(
                "No usable description of the text is available beyond the title and "
                "policy areas above."
            )
        return "\n".join(lines)

    def provenance(self) -> dict:
        return {
            "vote_id": self.vote_id,
            "vote_date": self.vote_date.isoformat(),
            "procedure_reference": self.procedure_reference,
            "summary_chars": len(self.summary),
            "blocks_total": self.blocks_total,
            "blocks_kept": self.blocks_kept,
            "blocks_dropped_future": self.blocks_dropped_future,
            "blocks_dropped_undated": self.blocks_dropped_undated,
            "removed_by_family": self.removed_by_family,
            "truncated": self.truncated,
        }


def _vote_date(vote: dict) -> date:
    return date.fromisoformat(str(vote["timestamp"])[:10])


def policy_areas_for(conn: sqlite3.Connection, vote_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT s.code, s.label FROM oeil_subject_votes v "
        "JOIN oeil_subjects s ON s.code = v.oeil_subject_code "
        "WHERE v.vote_id = ? ORDER BY s.code",
        (vote_id,),
    ).fetchall()
    return [f"{r[0]} {r[1]}" for r in rows]


def primary_area(conn: sqlite3.Connection, vote_id: int) -> str | None:
    """The vote's top-level OEIL policy area — the part before the first dot.

    A vote can carry several OEIL subject codes; the smallest top-level code is
    taken so the answer is deterministic. This is the `area` argument threaded
    through `ProfileStore.build`, `group_profile` and the delegation tables, which
    is why it lives here beside `policy_areas_for` rather than in the batch
    runner: it is a property of a vote, and callers that are not a command line
    need it too.

    Args:
        conn: an open SQLite connection.
        vote_id: the vote.

    Returns:
        The area code, or None when the vote has no OEIL subject.

    Cost: one indexed query. No API call, no money.
    """
    row = conn.execute(
        "SELECT MIN(SUBSTR(oeil_subject_code, 1, INSTR(oeil_subject_code || '.', '.') - 1)) "
        "FROM oeil_subject_votes WHERE vote_id = ?",
        (vote_id,),
    ).fetchone()
    return row[0] if row and row[0] else None


def build_bill_context(
    vote: dict,
    conn: sqlite3.Connection | None = None,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    include_vote_day_summary: bool = True,
) -> BillContext:
    """Everything an agent is allowed to know about the bill, and nothing else."""
    own_conn = conn is None
    if own_conn:
        from ..data.paths import connect_readonly

        conn = connect_readonly()

    try:
        vote_day = _vote_date(vote)
        areas = policy_areas_for(conn, int(vote["id"]))
        # The adopted text is the bill *as amended and passed* — a post-vote
        # artefact by construction, so it is never part of the context. Blanking
        # the reference also stops bill_text.py fetching a document we discard.
        vote = {**vote, "texts_adopted_reference": None}
        bt = get_bill_text(vote)

        raw_title = bt.title or vote.get("procedure_title") or vote.get("display_title") or ""
        title = strip_outcomes(raw_title).text or raw_title

        blocks = split_summary_blocks(bt.procedure_summary or "") if bt.procedure_summary else []
        kept_bodies: list[str] = []
        dropped_future = dropped_undated = 0
        removed: dict[str, int] = {}

        for block in blocks:
            if block.stage_date is None:
                dropped_undated += 1
                continue
            if block.stage_date > vote_day:
                dropped_future += 1
                continue
            if block.stage_date == vote_day and not include_vote_day_summary:
                dropped_future += 1
                continue
            stripped = strip_outcomes(block.body)
            for family, n in stripped.removed_by_family.items():
                removed[family] = removed.get(family, 0) + n
            if stripped.text:
                kept_bodies.append(stripped.text)

        summary = "\n\n".join(kept_bodies).strip()
        truncated = False
        if max_chars and len(summary) > max_chars:
            cut = summary[:max_chars]
            nl = cut.rfind("\n")
            summary = (cut[:nl] if nl > max_chars // 2 else cut).rstrip()
            truncated = True

        return BillContext(
            vote_id=int(vote["id"]),
            vote_date=vote_day,
            title=title,
            procedure_reference=vote.get("procedure_reference"),
            procedure_type=vote.get("procedure_type"),
            policy_areas=areas,
            summary=summary,
            blocks_total=len(blocks),
            blocks_kept=len(kept_bodies),
            blocks_dropped_future=dropped_future,
            blocks_dropped_undated=dropped_undated,
            removed_by_family=removed,
            truncated=truncated,
        )
    finally:
        if own_conn:
            conn.close()


def build_bill_context_for_vote_id(vote_id: int, **kwargs) -> BillContext:
    from ..data.paths import connect_readonly

    conn = connect_readonly()
    try:
        row = conn.execute("SELECT * FROM votes WHERE id = ?", (vote_id,)).fetchone()
        if row is None:
            raise KeyError(f"no vote with id {vote_id}")
        return build_bill_context(dict(row), conn=conn, **kwargs)
    finally:
        conn.close()
