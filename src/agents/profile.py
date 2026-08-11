"""Who the agent is: one MEP, described only from things knowable before the vote.

A profile has four parts.

1. **Identity at vote time** — name, country, political group *as recorded on the
   vote row itself*, national party, and the committee seats held on the day of
   the vote. Group is never taken from a "current group" column, because MEPs
   change groups mid-term and that would rewrite history.

2. **A behaviour capsule** — how this MEP has actually voted. The grounding rule
   allows real per-MEP breakdowns only for pre-2025 votes, so the capsule is
   computed from exactly the pool the non-LLM baselines use: main votes, terms 9
   and 10, 2019-07-15 to 2024-12-31, **minus the 60 dev votes**. Dropping dev
   matters for the same reason it matters for the baseline: an agent scored on
   dev must not have been handed dev's answers in its own profile.

3. **A group manifesto excerpt**, where the group has a manifesto at all. ECR
   gets its short manifesto plus the group priorities paper. Non-attached
   members get no manifesto — they belong to no party family — and are grounded
   on national party and their own record instead. That asymmetry is a finding
   — a known limit of the data, not something to paper over.

4. **The vote's policy area**, so the capsule can report this MEP's behaviour in
   that area specifically rather than only overall.

Nothing here calls a language model. Manifesto excerpts are the head of the
document, deterministically: no summarisation, no selection, no seed.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

import pandas as pd

from ..data.paths import DB_PATH, MANIFESTOS
from ..evals.common import DEV_CUTOFF, POSITIONS
from ..evals.metrics import group_majorities
from ..evals.tiebreak import modal_position

HISTORY_START = "2019-07-15"

DEFAULT_MANIFESTO_CHARS = 3000

#: group code on the vote row -> manifesto file stems, in order of use.
GROUP_MANIFESTOS: dict[str, list[str]] = {
    "EPP": ["EPP"],
    "SD": ["PES"],
    "RENEW": ["ALDE"],
    "GREEN_EFA": ["GREENS"],
    "ECR": ["ECR", "ECR_GROUP_PRIORITIES"],
    "GUE_NGL": ["LEFT"],
    "PFE": ["PFE"],
    "ESN": ["ESN"],
    "NI": [],
}

MANIFESTO_LABELS = {
    "EPP": "European People's Party — 2024 European election manifesto",
    "PES": "Party of European Socialists — 2024 European election manifesto",
    "ALDE": "ALDE Party — 2024 European election manifesto",
    "GREENS": "European Green Party — 2024 European election manifesto",
    "ECR": "ECR Party — 2024 European election manifesto",
    "ECR_GROUP_PRIORITIES": "ECR Group — priorities 2024-2029",
    "LEFT": "Party of the European Left — 2024 European election manifesto",
    "PFE": "Patriots for Europe — founding programme (post-election)",
    "ESN": "Europe of Sovereign Nations — political programme",
}

ROLE_LABELS = {
    "CHAIR": "chair",
    "CHAIR_VICE": "vice-chair",
    "MEMBER": "member",
    "MEMBER_SUBSTITUTE": "substitute",
}

COUNTRIES = {
    "AUT": "Austria", "BEL": "Belgium", "BGR": "Bulgaria", "CYP": "Cyprus",
    "CZE": "Czechia", "DEU": "Germany", "DNK": "Denmark", "ESP": "Spain",
    "EST": "Estonia", "FIN": "Finland", "FRA": "France", "GBR": "United Kingdom",
    "GRC": "Greece", "HRV": "Croatia", "HUN": "Hungary", "IRL": "Ireland",
    "ITA": "Italy", "LTU": "Lithuania", "LUX": "Luxembourg", "LVA": "Latvia",
    "MLT": "Malta", "NLD": "Netherlands", "POL": "Poland", "PRT": "Portugal",
    "ROU": "Romania", "SVK": "Slovakia", "SVN": "Slovenia", "SWE": "Sweden",
}


# --------------------------------------------------------------------------


def _mode_by(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Majority position per key group, ties broken FOR > AGAINST > ABSTENTION."""
    return modal_position(df, keys, out_col="party_majority")


@dataclass
class Capsule:
    n_votes: int = 0
    rates: dict[str, float] = field(default_factory=dict)
    defection_rate: float | None = None
    area: str | None = None
    area_n_votes: int = 0
    area_rates: dict[str, float] = field(default_factory=dict)
    #: Rebellion-relevant signal, all from pre-2025 votes.
    area_defection_rate: float | None = None
    area_defection_n: int = 0
    party_tension: float | None = None

    def render(self, area_label: str | None = None) -> str:
        if not self.n_votes:
            return (
                "Voting record before 2025: none on record in this Parliament's "
                "main-vote history."
            )
        def pct(d: dict[str, float]) -> str:
            return ", ".join(f"{p.lower()} {d.get(p, 0.0) * 100:.0f}%" for p in POSITIONS)

        lines = [
            f"Voting record on final votes up to the end of 2024 "
            f"({self.n_votes:,} votes cast): {pct(self.rates)}."
        ]
        if self.defection_rate is not None:
            lines.append(
                f"Voted against their own group's majority on "
                f"{self.defection_rate * 100:.1f}% of those votes."
            )
        if self.area_n_votes:
            label = area_label or f"policy area {self.area}"
            lines.append(
                f"In {label} specifically ({self.area_n_votes:,} votes): {pct(self.area_rates)}."
            )
        if self.area_defection_rate is not None and self.area_defection_n >= 20:
            label = area_label or f"policy area {self.area}"
            lines.append(
                f"Broke with their group on {self.area_defection_rate * 100:.1f}% of votes "
                f"in {label} ({self.area_defection_n:,} votes) — against "
                f"{(self.defection_rate or 0) * 100:.1f}% across all areas."
            )
        if self.party_tension is not None:
            lines.append(
                f"Their national delegation's majority differed from the group's on "
                f"{self.party_tension * 100:.1f}% of past votes."
            )
        return "\n".join(lines)


@dataclass
class MEPProfile:
    member_id: int
    name: str
    country: str
    group_code: str
    group_label: str
    national_party: str | None
    committees: list[str]
    capsule: Capsule
    manifesto_excerpts: list[tuple[str, str]] = field(default_factory=list)
    area_label: str | None = None

    def render(self) -> str:
        lines = [
            "=== WHO YOU ARE ===",
            f"Name: {self.name}",
            f"Country: {self.country}",
            f"Political group in the European Parliament: {self.group_label}",
        ]
        if self.national_party:
            lines.append(f"National party: {self.national_party}")
        if self.committees:
            lines.append("Committee seats: " + "; ".join(self.committees))
        lines.append("")
        lines.append(self.capsule.render(self.area_label))
        if self.manifesto_excerpts:
            lines.append("")
            lines.append("=== WHAT YOUR POLITICAL FAMILY STANDS FOR ===")
            for label, excerpt in self.manifesto_excerpts:
                lines.append(f"[{label}]")
                lines.append(excerpt)
                lines.append("")
        elif self.group_code == "NI":
            lines.append("")
            lines.append(
                "You are a non-attached member. You belong to no European political "
                "family and follow no group line; your national party and your own "
                "record above are your only guides."
            )
        return "\n".join(lines).rstrip()


# --------------------------------------------------------------------------


#: Words too common to discriminate between manifesto sections.
_STOPWORDS = frozenset("""
a an and are as at be by for from has have in into is it its of on or that the
their they this to was were will with we our us you your must should shall can
not no all any more most other such than then there these those which who whom
european europe union eu parliament commission council member states report
resolution proposal regulation directive draft amendment article annex text
""".split())

_WORD = re.compile(r"[a-z]{3,}")


def _terms(text: str) -> list[str]:
    """Content words from a query string, deduplicated, order preserved."""
    seen: dict[str, None] = {}
    for w in _WORD.findall((text or "").lower()):
        if w not in _STOPWORDS:
            seen.setdefault(w, None)
    return list(seen)


def _split_sections(text: str, target: int = 900) -> list[str]:
    """Break a manifesto into scoreable chunks.

    Blank lines are the natural boundary, but these documents come out of PDF
    extraction and several of them contain almost none - the whole manifesto
    arrives as one blob of single-newline lines. When paragraph splitting yields
    too few pieces to choose between, fall back to grouping raw lines up to the
    target size, which is crude but gives the scorer something to rank.
    """
    def group(units: list[str]) -> list[str]:
        out: list[str] = []
        buf: list[str] = []
        size = 0
        for u in units:
            u = u.strip()
            if not u:
                continue
            buf.append(u)
            size += len(u)
            if size >= target:
                out.append("\n".join(buf))
                buf, size = [], 0
        if buf:
            out.append("\n".join(buf))
        return out

    sections = group(re.split(r"\n\s*\n", text))
    if len(sections) < 5:
        sections = group(text.split("\n"))
    return sections


def select_sections(text: str, query: str, budget: int) -> tuple[str, bool]:
    """Pick the manifesto passages that actually bear on this vote.

    Sections are scored by how many distinct query terms they contain - distinct,
    not total, so a section that says "climate" forty times does not outrank one
    that covers climate, energy and industry. Ties and zero-scoring documents
    fall back to the head of the document, the unqueried behaviour, so a vote
    whose policy area matches nothing still gets grounding rather than nothing.

    Returns (excerpt, matched) where matched is False when it fell back.
    """
    terms = set(_terms(query))
    sections = _split_sections(text)
    if not sections:
        return text[:budget].strip(), False

    scored = []
    for i, sec in enumerate(sections):
        low = sec.lower()
        hits = sum(1 for term in terms if term in low)
        if hits:
            # Density breaks ties so a short on-topic passage beats a long vague one.
            scored.append((hits, hits / max(len(sec), 1) * 1000, -i, sec))
    if not scored:
        return text[:budget].rsplit("\n", 1)[0].strip() or text[:budget].strip(), False

    scored.sort(reverse=True)
    picked: list[str] = []
    used = 0
    for _, _, neg_i, sec in scored:
        if used + len(sec) > budget and picked:
            break
        picked.append((-neg_i, sec))
        used += len(sec)
        if used >= budget:
            break
    picked.sort()  # restore document order, so the excerpt reads naturally
    return "\n\n[...]\n\n".join(s for _, s in picked)[:budget].strip(), True


def _read_manifesto(stem: str) -> str | None:
    path = MANIFESTOS / f"{stem}.txt"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


class ProfileStore:
    """Loads the history pool once, then builds profiles cheaply.

    Building the history tables reads ~1.1m rows and takes a few seconds. Do it
    once per run, not once per MEP.
    """

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        exclude_vote_ids: set[int] | None = None,
        manifesto_chars: int = DEFAULT_MANIFESTO_CHARS,
    ):
        self._own_conn = conn is None
        self.conn = conn or self._connect()
        self.manifesto_chars = manifesto_chars
        self._manifesto_cache: dict[tuple[str, str], list[tuple[str, str]]] = {}

        self.group_labels = {
            r["code"]: (r["label"] or r["official_label"] or r["code"])
            for r in self.conn.execute("SELECT * FROM groups")
        }
        self.members = {
            r["id"]: f"{r['first_name'] or ''} {r['last_name'] or ''}".strip()
            for r in self.conn.execute("SELECT id, first_name, last_name FROM members")
        }
        self.details = {
            r["mep_id"]: dict(r) for r in self.conn.execute("SELECT * FROM mep_details")
        }
        self.committees = self._load_committees()
        self.subject_labels = {
            r["code"]: r["label"] for r in self.conn.execute("SELECT * FROM oeil_subjects")
        }
        self._build_history(exclude_vote_ids or set())

    @staticmethod
    def _connect() -> sqlite3.Connection:
        """Read-only: a profile store never writes, and opening read-write
        would manufacture an empty database when none has been built."""
        from ..data.paths import connect_readonly

        return connect_readonly()

    def close(self) -> None:
        if self._own_conn:
            self.conn.close()

    # -- loading -----------------------------------------------------------

    def _load_committees(self) -> dict[int, list[dict]]:
        out: dict[int, list[dict]] = {}
        for r in self.conn.execute(
            "SELECT mep_id, committee_code, committee_label, role, start_date, end_date "
            "FROM mep_committees"
        ):
            out.setdefault(r["mep_id"], []).append(dict(r))
        return out

    def _build_history(self, exclude: set[int]) -> None:
        hist = pd.read_sql_query(
            "SELECT mv.vote_id, mv.member_id, mv.position, mv.group_code "
            "FROM member_votes mv JOIN votes v ON v.id = mv.vote_id "
            "WHERE v.is_main = 1 AND v.timestamp >= ? AND v.timestamp < ?",
            self.conn,
            params=(HISTORY_START, DEV_CUTOFF),
        )
        hist = hist[hist["position"].isin(POSITIONS)]
        if exclude:
            hist = hist[~hist["vote_id"].isin(exclude)]

        areas = pd.read_sql_query(
            "SELECT vote_id, oeil_subject_code FROM oeil_subject_votes", self.conn
        )
        areas["area"] = areas["oeil_subject_code"].astype(str).str.split(".").str[0]
        areas = areas.groupby("vote_id", as_index=False)["area"].min()
        hist = hist.merge(areas, on="vote_id", how="left")

        self.history_votes = int(hist["vote_id"].nunique())
        self.history_rows = int(len(hist))

        # Overall and per-area position rates, per MEP.
        self._rates_all = self._rate_table(hist, ["member_id"])
        self._rates_area = self._rate_table(hist.dropna(subset=["area"]), ["member_id", "area"])

        # The same two tables at group level. The per-member path never reads
        # these; they exist so a group-level profile can be built without building
        # ~700 individual ones (see src/engine/profiles.py). Same pool, same
        # builder, so the two levels can never disagree about the history.
        self._group_rates_all = self._rate_table(hist, ["group_code"])
        self._group_rates_area = self._rate_table(
            hist.dropna(subset=["area"]), ["group_code", "area"]
        )

        # Defection against the MEP's own group majority on the same vote.
        # Non-attached rows are excluded: there is no NI line to defect from.
        grouped = hist[hist["group_code"] != "NI"]
        maj = group_majorities(grouped)
        merged = grouped.merge(maj, on=["vote_id", "group_code"], how="left")
        merged["defected"] = merged["position"] != merged["group_majority"]
        self._defection = merged.groupby("member_id")["defected"].mean()

        # Group cohesion: the same "defected" column read the other way up —
        # what share of a group's own member-votes landed off its line. Also
        # v2-only, also additive.
        self._group_cohesion = merged.groupby("group_code")["defected"].agg(
            ["mean", "size"]
        )
        self._group_cohesion_area = merged.dropna(subset=["area"]).groupby(
            ["group_code", "area"]
        )["defected"].agg(["mean", "size"])

        # Same thing per policy area. A member who never breaks ranks on trade
        # but often does on migration is exactly the signal the rebel metric
        # needs, and the overall rate averages it away.
        with_area = merged.dropna(subset=["area"])
        self._defection_area = with_area.groupby(["member_id", "area"])["defected"].agg(
            ["mean", "size"]
        )

        # National-party-versus-group tension. For each historical vote we take
        # the majority position of the member's own national delegation and
        # compare it to their group's majority. A delegation that regularly
        # lands somewhere else is a standing reason for its members to break
        # ranks, and it is derived from votes rather than asserted.
        party = {
            mid: (d.get("national_party") or "").strip()
            for mid, d in self.details.items()
            if (d.get("national_party") or "").strip()
        }
        merged["party"] = merged["member_id"].map(party)
        dele = merged.dropna(subset=["party"])
        if len(dele):
            pm = _mode_by(dele, ["vote_id", "group_code", "party"])
            dele = dele.merge(pm, on=["vote_id", "group_code", "party"], how="left")
            dele["party_differs"] = dele["party_majority"] != dele["group_majority"]
            self._party_tension = dele.groupby("member_id")["party_differs"].mean()
            # Delegation-level history: how often a national party's delegation
            # inside a group landed somewhere other than the group, overall and
            # per policy area. This is the unit the delegation step reasons about.
            self._deleg_all = dele.groupby(["group_code", "party"])["party_differs"].agg(
                ["mean", "size"]
            )
            da = dele.dropna(subset=["area"])
            self._deleg_area = da.groupby(["group_code", "party", "area"])[
                "party_differs"
            ].agg(["mean", "size"])
            # Where a delegation goes *when* it breaks, given the line it broke
            # from. The break rate above says how often; this says which way.
            # Additive, like the group-level tables: the per-member path never
            # reads it, and it comes off the same pool so the two can never
            # disagree. See src/engine/noise.py.
            broke = dele[dele["party_differs"]]
            counts = broke.groupby(
                ["group_code", "party", "group_majority", "party_majority"]
            ).size().rename("n").reset_index()
            # Ties go FOR > AGAINST > ABSTENTION, the repo's canonical rule. Without
            # the rank column `sort_values` leaves tied rows in groupby order, which
            # is alphabetical on the position string -- a fourth tie-break rule, and
            # a silent one. This table feeds `src/engine/noise.py` only; it is in no
            # prompt, so making it canonical changes no recorded run.
            counts["rank"] = counts["party_majority"].map(
                {p: i for i, p in enumerate(POSITIONS)}
            )
            self._deleg_direction = (
                counts.sort_values(["n", "rank"], ascending=[False, True])
                .drop_duplicates(["group_code", "party", "group_majority"])
                .set_index(["group_code", "party", "group_majority"])["party_majority"]
                .to_dict()
            )
        else:
            self._party_tension = pd.Series(dtype=float)
            self._deleg_all = pd.DataFrame()
            self._deleg_area = pd.DataFrame()
            self._deleg_direction = {}
        self._party_of = party

    @staticmethod
    def _rate_table(df: pd.DataFrame, keys: list[str]) -> dict:
        counts = df.groupby(keys + ["position"], observed=True).size().rename("n").reset_index()
        wide = counts.pivot_table(index=keys, columns="position", values="n", fill_value=0)
        for p in POSITIONS:
            if p not in wide.columns:
                wide[p] = 0
        total = wide[list(POSITIONS)].sum(axis=1)
        rates = wide[list(POSITIONS)].div(total.where(total > 0), axis=0).fillna(0.0)
        rates["_n"] = total
        return rates.to_dict("index")

    # -- manifestos --------------------------------------------------------

    def manifesto_for(self, group_code: str, query: str | None = None) -> list[tuple[str, str]]:
        """Manifesto excerpts for a group, optionally selected for this vote.

        With no query: the head of the document, always the same text. With a
        query: the sections that actually mention what the vote is about. An
        ablation on the calibration sample showed the head-of-document excerpt
        was worth exactly zero overall, which is why the query path exists.
        """
        key = (group_code, query or "")
        if key in self._manifesto_cache:
            return self._manifesto_cache[key]
        stems = GROUP_MANIFESTOS.get(group_code, [])
        out: list[tuple[str, str]] = []
        # A zero budget means the ablation: no manifesto text at all, for any
        # group. Not "a very short excerpt" - the point is to remove the source.
        if stems and self.manifesto_chars > 0:
            budget = max(500, self.manifesto_chars // len(stems))
            for stem in stems:
                text = _read_manifesto(stem)
                if not text:
                    continue
                if query:
                    excerpt, matched = select_sections(text, query, budget)
                    label = MANIFESTO_LABELS.get(stem, stem) + (
                        " — passages on this policy area" if matched
                        else " — opening section (nothing matched this policy area)"
                    )
                else:
                    excerpt = text[:budget].rsplit("\n", 1)[0].strip() or text[:budget].strip()
                    label = MANIFESTO_LABELS.get(stem, stem)
                out.append((label, excerpt))
        self._manifesto_cache[key] = out
        return out

    # -- the profile -------------------------------------------------------

    def _committees_at(self, member_id: int, on_date: str) -> list[str]:
        out: list[str] = []
        for c in self.committees.get(member_id, []):
            start, end = c.get("start_date"), c.get("end_date")
            if start and start > on_date:
                continue
            if end and end < on_date:
                continue
            role = ROLE_LABELS.get(c.get("role") or "", (c.get("role") or "member").lower())
            out.append(f"{c['committee_code']} ({role})")
        return sorted(set(out))

    def build(
        self,
        member_id: int,
        group_code: str,
        country_code: str,
        vote_date: str,
        area: str | None = None,
        manifesto_query: str | None = None,
    ) -> MEPProfile:
        detail = self.details.get(member_id, {})
        name = self.members.get(member_id) or detail.get("full_name") or f"MEP {member_id}"

        overall = self._rates_all.get(member_id)
        capsule = Capsule(area=area)
        if overall:
            capsule.n_votes = int(overall["_n"])
            capsule.rates = {p: float(overall[p]) for p in POSITIONS}
        if group_code != "NI" and member_id in self._defection.index:
            capsule.defection_rate = float(self._defection.loc[member_id])
        if area is not None:
            per_area = self._rates_area.get((member_id, area))
            if per_area:
                capsule.area_n_votes = int(per_area["_n"])
                capsule.area_rates = {p: float(per_area[p]) for p in POSITIONS}
            if group_code != "NI" and (member_id, area) in self._defection_area.index:
                row = self._defection_area.loc[(member_id, area)]
                capsule.area_defection_rate = float(row["mean"])
                capsule.area_defection_n = int(row["size"])
        if group_code != "NI" and member_id in self._party_tension.index:
            capsule.party_tension = float(self._party_tension.loc[member_id])

        area_label = None
        if area is not None:
            area_label = self.subject_labels.get(area) or self.subject_labels.get(f"{area}")
            area_label = area_label or f"policy area {area}"

        return MEPProfile(
            member_id=member_id,
            name=name,
            country=COUNTRIES.get(country_code, country_code),
            group_code=group_code,
            group_label=self.group_labels.get(group_code, group_code),
            national_party=detail.get("national_party_full") or detail.get("national_party"),
            committees=self._committees_at(member_id, vote_date),
            capsule=capsule,
            manifesto_excerpts=self.manifesto_for(group_code, manifesto_query),
            area_label=area_label,
        )


    # ------------------------------------------------------------------ history readers
    #
    # These read the tables `_build_history` already built. They exist so code
    # outside this class — the group-level profile builder in src/engine — can
    # ask the same questions of the same pool instead of re-deriving it.

    def party_of(self, member_id: int) -> str:
        """The delegation key for a member: national party, else "independent".

        Args:
            member_id: the MEP.

        Returns:
            The party name used everywhere a delegation is identified. Falls back
            through the short name, the full name, then the literal
            "independent", so every member belongs to exactly one delegation.
        """
        detail = self.details.get(member_id, {})
        return (
            self._party_of.get(member_id)
            or (detail.get("national_party_full") or detail.get("national_party"))
            or "independent"
        )

    def group_rates(
        self, group_code: str, area: str | None = None
    ) -> tuple[dict[str, float], int]:
        """How a whole group voted historically.

        Args:
            group_code: the group, as written on the vote row.
            area: an OEIL top-level policy area to restrict to, or None for all.

        Returns:
            (rates, n) — the share of that group's cast votes in each of FOR,
            AGAINST and ABSTENTION, and how many votes that is. `({}, 0)` when
            the group has no history in the pool.
        """
        row = (
            self._group_rates_area.get((group_code, area))
            if area is not None
            else self._group_rates_all.get(group_code)
        )
        if not row:
            return {}, 0
        return {p: float(row[p]) for p in POSITIONS}, int(row["_n"])

    def group_cohesion(
        self, group_code: str, area: str | None = None
    ) -> tuple[float | None, int]:
        """How often a group's own members voted off its line.

        Args:
            group_code: the group. NI has no line, so it has no cohesion.
            area: an OEIL top-level policy area to restrict to, or None for all.

        Returns:
            (share, n) — the share of that group's member-votes that differed
            from the group's majority on the same vote, and the number of votes
            behind it. `(None, 0)` for NI or an unknown group.
        """
        table = self._group_cohesion_area if area is not None else self._group_cohesion
        key = (group_code, area) if area is not None else group_code
        if not len(table):
            return None, 0
        try:
            row = table.loc[key]
        except KeyError:
            return None, 0
        return float(row["mean"]), int(row["size"])

    def delegation_break_rate(
        self, group_code: str, party: str, area: str | None = None
    ) -> tuple[float | None, int | None]:
        """How often one national delegation landed somewhere other than its group.

        Args:
            group_code: the group the delegation sits in.
            party: the national party, as `party_of` names it.
            area: an OEIL top-level policy area. The area-specific rate is
                preferred; the overall rate is the fallback when the delegation
                has no history in that area.

        Returns:
            (rate, n_votes), or (None, None) when there is no usable history.
        """
        if area is not None and len(self._deleg_area):
            try:
                row = self._deleg_area.loc[(group_code, party, area)]
                return float(row["mean"]), int(row["size"])
            except KeyError:
                pass
        if len(self._deleg_all):
            try:
                row = self._deleg_all.loc[(group_code, party)]
                return float(row["mean"]), int(row["size"])
            except KeyError:
                pass
        return None, None

    def delegation_defect_direction(
        self, group_code: str, party: str, line: str
    ) -> str | None:
        """Where one delegation went, historically, when it left a given line.

        `delegation_break_rate` says how often a delegation lands somewhere other
        than its group. This says which way it went: of the past votes where this
        delegation's majority differed from a group majority of `line`, the
        position it most often took instead.

        Args:
            group_code: the group the delegation sits in.
            party: the national party, as `party_of` names it.
            line: the group's position, one of FOR / AGAINST / ABSTENTION.

        Returns:
            The position most often taken, or None when this delegation has never
            broken from that line in the history pool. A caller that gets None
            should fall back to the chamber-wide split for that line. Ties go
            FOR > AGAINST > ABSTENTION, the same rule as everywhere else.

        Cost: a dict lookup. No query, no API call, no money.
        """
        return self._deleg_direction.get((group_code, party, line))

    # ------------------------------------------------------------------ delegations

    def delegations(self, profiles: list, area: str | None) -> list[dict]:
        """The national delegations inside one group, with their break history.

        A delegation is the MEPs of one national party sitting in one group -
        the unit that actually breaks ranks together when a file cuts against
        domestic politics. Everything returned here is pre-2025 and derived from
        votes; nothing touches the vote being predicted.
        """
        by_party: dict[str, list] = {}
        for p in profiles:
            by_party.setdefault(self.party_of(p.member_id), []).append(p)

        out = []
        for party, members in by_party.items():
            group_code = members[0].group_code
            rate, n = self.delegation_break_rate(group_code, party, area)
            out.append({
                "party": party,
                "country": members[0].country,
                "n_meps": len(members),
                "break_rate": rate,
                "history_votes": n,
                "member_ids": [m.member_id for m in members],
            })
        out.sort(key=lambda d: (-d["n_meps"], d["party"]))
        return out
