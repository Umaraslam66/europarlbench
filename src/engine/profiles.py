"""A political group as a grounded agent, without building 700 members first.

The per-member layer only ever needs groups as a by-product: the deliberation
step builds every seated MEP's profile, buckets them by group code, and reads the
group off the bucket. That is ~700 profile builds to describe nine groups, and
the game's negotiators need the nine without the seven hundred.

This module reads the group and delegation tables directly. **It reuses the same
builders `agents/profile.py` uses** — the same history pool, the same manifesto
selector, the same delegation break rates — so what a group is told about itself
matches what its members are told about it. The only thing that differs is the
aggregation level.

Three parts, mirroring `MEPProfile`:

1. **Identity** — the group's label, how many members it has and how many
   national delegations they come from, as seated on a given vote.
2. **A voting-history capsule** — how the group has voted, and how often its own
   members landed off its line, overall and in this policy area. All pre-2025,
   from the same pool the non-LLM baselines use, calibration votes removed.
3. **The delegation structure** — the national parties inside the group, largest
   first, with the share of past votes each landed away from the group line.
4. **A manifesto excerpt**, from `ProfileStore.manifesto_for` — byte for byte the
   text an individual member of the group gets.

Nothing here calls a language model and nothing here costs money. Only the game
reads this; the per-member paths never do.

Named `profiles` rather than `group_profile` on purpose. A submodule whose name
matches a name the package re-exports gets shadowed by it: `src.engine.__init__`
binds the *function* `group_profile`, so `import src.engine.group_profile as m`
used to hand back the function and `m.GroupProfile` raised AttributeError.
`tests/test_engine.py` now checks that no exported name collides with a
submodule, so the trap cannot be reintroduced.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from ..agents.deliberate import MAX_DELEGATIONS_LISTED, MIN_DELEGATION_SIZE
from ..agents.profile import COUNTRIES, ProfileStore
from ..evals.common import POSITIONS


@dataclass
class GroupDelegation:
    """One national party's MEPs inside one group.

    Attributes:
        party: the national party, as `ProfileStore.party_of` names it.
        country: the country in full, or the raw code if it is not a known one.
        n_meps: how many of the group's seated members belong to it.
        break_rate: share of past votes on which this delegation's majority
            differed from its group's, or None when there is no usable history.
        history_votes: how many past votes that share is computed over.
        member_ids: the members, ascending.
    """

    party: str
    country: str
    n_meps: int
    break_rate: float | None
    history_votes: int | None
    member_ids: list[int] = field(default_factory=list)

    def render(self) -> str:
        """One line describing this delegation, for a group's prompt text.

        Returns:
            A single bullet — party, country, seat count, and either the share of
            past votes it landed away from the group line or "no usable voting
            history". The phrasing is the one `deliberate.build_delegation_messages`
            already uses, so a group and its delegation call describe the same
            delegation the same way.
        """
        history = (
            f"has voted against the group line on {self.break_rate:.1%} of "
            f"{self.history_votes:,} past votes"
            if self.break_rate is not None else "no usable voting history"
        )
        return f"- {self.party} ({self.country}), {self.n_meps} MEPs; {history}"


@dataclass
class GroupCapsule:
    """How a group has voted, and how well it has held together.

    The member-level equivalent is `agents.profile.Capsule`; this is the same
    numbers computed over a whole group instead of one person.

    Attributes:
        n_votes: cast votes by this group's members in the history pool.
        rates: share of those in each of FOR, AGAINST, ABSTENTION.
        cohesion: share of them that differed from the group's own majority on
            the same vote. None for NI, which has no line to differ from.
        area: the policy area the area figures below are restricted to.
        area_n_votes / area_rates / area_cohesion: the same three, in that area.
    """

    n_votes: int = 0
    rates: dict[str, float] = field(default_factory=dict)
    cohesion: float | None = None
    area: str | None = None
    area_n_votes: int = 0
    area_rates: dict[str, float] = field(default_factory=dict)
    area_cohesion: float | None = None

    def render(self, area_label: str | None = None) -> str:
        """The group's voting record as prompt text.

        This is the block a group negotiator is grounded on: what the group has
        actually done, rather than what its manifesto says it believes. It sits
        inside `GroupProfile.render()` in the same slot `Capsule.render()`
        occupies inside `MEPProfile.render()`.

        Args:
            area_label: how to name the policy area in the two area sentences —
                normally the OEIL subject label. None falls back to
                "policy area <code>". Ignored when there is no area history.

        Returns:
            One to four lines: the group's overall position mix, how often its
            own members voted off its line, and the same two again for the policy
            area when there is history for it. A single line saying nothing is on
            record when the group has no history in the pool.
        """
        if not self.n_votes:
            return (
                "Voting record before 2025: none on record in this Parliament's "
                "main-vote history."
            )

        def pct(d: dict[str, float]) -> str:
            return ", ".join(f"{p.lower()} {d.get(p, 0.0) * 100:.0f}%" for p in POSITIONS)

        lines = [
            f"Voting record on final votes up to the end of 2024 "
            f"({self.n_votes:,} votes cast by its members): {pct(self.rates)}."
        ]
        if self.cohesion is not None:
            lines.append(
                f"Its members voted against the group's own majority on "
                f"{self.cohesion * 100:.1f}% of those votes."
            )
        if self.area_n_votes:
            label = area_label or f"policy area {self.area}"
            lines.append(
                f"In {label} specifically ({self.area_n_votes:,} votes): "
                f"{pct(self.area_rates)}."
            )
            if self.area_cohesion is not None:
                lines.append(
                    f"Its members broke ranks on {self.area_cohesion * 100:.1f}% of "
                    f"votes in {label} — against "
                    f"{(self.cohesion or 0) * 100:.1f}% across all areas."
                )
        return "\n".join(lines)


@dataclass
class GroupProfile:
    """One political group, grounded the way an MEP profile grounds one member."""

    group_code: str
    group_label: str
    vote_id: int
    n_members: int
    capsule: GroupCapsule
    delegations: list[GroupDelegation] = field(default_factory=list)
    manifesto_excerpts: list[tuple[str, str]] = field(default_factory=list)
    area_label: str | None = None

    def render(
        self,
        min_delegation_size: int = MIN_DELEGATION_SIZE,
        max_delegations: int = MAX_DELEGATIONS_LISTED,
    ) -> str:
        """The group as prompt text.

        Args:
            min_delegation_size: delegations smaller than this are counted but
                not listed. Below it a "delegation" is one or two people, where
                breaking ranks is an individual act.
            max_delegations: how many to list, largest first.

        Returns:
            A block in the same register as `MEPProfile.render()`.
        """
        listed = [d for d in self.delegations if d.n_meps >= min_delegation_size]
        lines = [
            "=== WHO YOU ARE ===",
            f"Political group in the European Parliament: {self.group_label}",
            f"Members: {self.n_members} across {len(self.delegations)} national "
            f"delegations",
            "",
            self.capsule.render(self.area_label),
        ]
        if listed:
            lines += ["", "=== NATIONAL DELEGATIONS IN YOUR GROUP ==="]
            lines += [d.render() for d in listed[:max_delegations]]
            hidden = len(self.delegations) - len(listed[:max_delegations])
            if hidden > 0:
                lines.append(
                    f"- and {hidden} smaller delegations of fewer than "
                    f"{min_delegation_size} MEPs"
                )
        if self.manifesto_excerpts:
            lines += ["", "=== WHAT YOUR POLITICAL FAMILY STANDS FOR ==="]
            for label, excerpt in self.manifesto_excerpts:
                lines += [f"[{label}]", excerpt, ""]
        elif self.group_code == "NI":
            lines += [
                "",
                "You are the non-attached members. You are not a political family "
                "and you take no group line; each member answers to their national "
                "party and their own record alone.",
            ]
        return "\n".join(lines).rstrip()


def _latest_vote_id(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT id FROM votes ORDER BY timestamp DESC, id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        raise LookupError("the votes table is empty; cannot establish a seating")
    return int(row[0])


def group_profile(
    group_code: str,
    store: ProfileStore,
    *,
    vote_id: int | None = None,
    area: str | None = None,
    manifesto_query: str | None = None,
) -> GroupProfile:
    """Build a group-level grounding profile, without building member profiles.

    Args:
        group_code: the group as written on the vote rows — EPP, SD, RENEW,
            GREEN_EFA, ECR, PFE, GUE_NGL, ESN, or NI.
        store: a loaded `ProfileStore`. Its history pool, manifesto cache and
            delegation tables are what this reads; nothing is recomputed.
        vote_id: which vote's seating defines the group's membership. Groups
            change shape mid-term, so membership is always as-of a vote rather
            than "current". Defaults to the most recent vote in the database.
        area: an OEIL top-level policy area (the part before the first dot) to
            report the group's behaviour in specifically, or None.
        manifesto_query: passed to `ProfileStore.manifesto_for`. None gives the
            head of the manifesto; a query selects the passages that mention what
            the vote is about (the `manifesto_v2` setting).

    Returns:
        A `GroupProfile`. `render()` turns it into prompt text.

    Raises:
        LookupError: the votes table is empty, so there is no seating to read.

    Cost: no API call and no money. One indexed SQLite query plus lookups in
    tables the `ProfileStore` already holds in memory.
    """
    conn = store.conn
    seat_vote = vote_id if vote_id is not None else _latest_vote_id(conn)

    seated = conn.execute(
        "SELECT member_id, country_code FROM member_votes "
        "WHERE vote_id = ? AND group_code = ? ORDER BY member_id",
        (seat_vote, group_code),
    ).fetchall()

    by_party: dict[str, list[tuple[int, str]]] = {}
    for row in seated:
        member_id, country_code = int(row[0]), row[1]
        by_party.setdefault(store.party_of(member_id), []).append(
            (member_id, country_code)
        )

    delegations: list[GroupDelegation] = []
    for party, members in by_party.items():
        rate, n = store.delegation_break_rate(group_code, party, area)
        delegations.append(GroupDelegation(
            party=party,
            country=COUNTRIES.get(members[0][1], members[0][1]),
            n_meps=len(members),
            break_rate=rate,
            history_votes=n,
            member_ids=sorted(m for m, _ in members),
        ))
    delegations.sort(key=lambda d: (-d.n_meps, d.party))

    rates, n_votes = store.group_rates(group_code)
    cohesion, _ = store.group_cohesion(group_code)
    capsule = GroupCapsule(
        n_votes=n_votes, rates=rates, cohesion=cohesion, area=area
    )
    if area is not None:
        capsule.area_rates, capsule.area_n_votes = store.group_rates(group_code, area)
        capsule.area_cohesion, _ = store.group_cohesion(group_code, area)

    area_label = None
    if area is not None:
        area_label = store.subject_labels.get(area) or f"policy area {area}"

    return GroupProfile(
        group_code=group_code,
        group_label=store.group_labels.get(group_code, group_code),
        vote_id=seat_vote,
        n_members=len(seated),
        capsule=capsule,
        delegations=delegations,
        manifesto_excerpts=store.manifesto_for(group_code, manifesto_query),
        area_label=area_label,
    )
