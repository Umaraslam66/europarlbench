"""Structured facts, not a transcript: promises, offers, positions, concessions.

The ledger is the memory of the game, and betrayal is a mechanical consequence
of it. Two rules do all the work here:

* **A promise is a ledger entry with structured terms** — group, dimension,
  position. Not a sentence, not a sentiment. Something a comparison can be run
  against.
* **Breaking one is a state comparison.** If a later text state contradicts a
  promise's terms, the wronged group's betrayal flag sets. No LLM judgment
  decides whether betrayal happened, and there is nothing for a model to argue
  its way out of.

**Reflection is mechanical too.** What a group carries between rounds is a
bounded stance summary, not a transcript replay. That summary is rendered
here from the structured entries — what this group was offered, what it said,
what it committed to, what was broken — and it is bounded by entry count, not by
hoping the prose stays short. No LLM call: reflection over an already-structured
record is a rendering problem, and paying for eight summarisation calls a round
would double the cost of the negotiation half of the game to reproduce facts we
already hold exactly.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .files import FileDefinition
from .state import TextState

#: How many of a group's own entries its reflection carries, most recent last.
#: AUTHORED bound: the rule says bounded and does not say by how much.
REFLECTION_ENTRIES = 12

#: How many public entries a group's reflection carries alongside its own.
REFLECTION_PUBLIC_ENTRIES = 6

#: The rapporteur, as an actor name in the ledger.
RAPPORTEUR = "rapporteur"

#: Audience value for an entry every group sees.
PUBLIC = "public"


@dataclass(frozen=True)
class Promise:
    """A commitment the rapporteur made, in terms a comparison can check.

    Attributes:
        round: the round it was made in.
        group: who it was made to.
        dimension: the axis it is about.
        position: the position the text was promised to hold on that axis.

    Every promise in this game has exactly these terms, because a promise IS
    the triple (group, dimension, position). A commitment with no dimension —
    what `demand_support` produces — is a *commitment*, not a promise, and lives
    on `Ledger.commitments`.
    """

    round: int
    group: str
    dimension: str
    position: int

    def broken_by(self, state: TextState) -> bool:
        """Whether this text state contradicts the promise's terms."""
        return state.get(self.dimension) != self.position


@dataclass(frozen=True)
class LedgerEntry:
    """One structured fact, the moment it happened.

    Attributes:
        round: the round it happened in.
        kind: what sort of fact. One of `proposal`, `offer`, `demand`,
            `statement`, `whip`, `reply`, `commitment`, `concession`,
            `betrayal`, `vote_called`, `illegal_action`.
        actor: `rapporteur` or a group code.
        audience: the CHANNEL this entry belongs to — `public`, or the group code
            of a private channel. Every private channel in this game today is
            between the rapporteur and one group; `rapporteur_sees` is what makes
            that an assertion rather than an assumption.
        rapporteur_sees: whether the rapporteur is a party to this entry's
            private channel. True for every entry the current protocol produces,
            because the rapporteur is at one end of every private exchange. It
            exists so a future group-private fact — a side deal, an internal
            note — is written as `rapporteur_sees=False` and is then structurally
            invisible to the rapporteur, instead of leaking because a call site
            forgot to filter. Ignored on public entries.
        text: the prose form, already bounded. What a negotiator reads.
        dimension / position / group: the structured terms, when the fact has
            them. These, not `text`, are what any mechanical rule reads.
    """

    round: int
    kind: str
    actor: str
    audience: str
    text: str
    dimension: str | None = None
    position: int | None = None
    group: str | None = None
    rapporteur_sees: bool = True

    def visible_to(self, code: str) -> bool:
        """Whether `code` — a group code or `RAPPORTEUR` — sees this entry.

        The one visibility rule in the game. Both the group views and the
        rapporteur view go through it, so there is no second, laxer path. The
        rapporteur is party to every private channel and so does see the whole
        ledger — but that holds because this rule says so, not because a call
        site quietly assumes it.
        """
        if self.audience == PUBLIC:
            return True
        if code == RAPPORTEUR:
            return self.rapporteur_sees
        return self.audience == code

    def as_dict(self) -> dict:
        """This entry as plain JSON, for the episode log."""
        out = {
            "round": self.round,
            "kind": self.kind,
            "actor": self.actor,
            "audience": self.audience,
            "text": self.text,
        }
        for name in ("dimension", "position", "group"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out


@dataclass
class Ledger:
    """Everything that has happened, structured, plus what it implies.

    Attributes:
        entries: the facts, in the order they happened.
        promises: every promise the rapporteur made, in order.
        commitments: group code -> the round it committed its votes in. A group
            appears once; committing twice is not committing twice as hard.
        betrayed: group code -> the round its betrayal flag set. Once set it
            stays for the episode, so the value is the FIRST betrayal.
        broken_promises: the promises that were broken, with the round it
            happened in.
        whipped: group codes the rapporteur has whipped.
    """

    entries: list[LedgerEntry] = field(default_factory=list)
    promises: list[Promise] = field(default_factory=list)
    commitments: dict[str, int] = field(default_factory=dict)
    betrayed: dict[str, int] = field(default_factory=dict)
    broken_promises: list[tuple[int, Promise]] = field(default_factory=list)
    whipped: set[str] = field(default_factory=set)

    # ------------------------------------------------------------ writing

    def record(
        self,
        round: int,
        kind: str,
        actor: str,
        audience: str,
        text: str,
        *,
        dimension: str | None = None,
        position: int | None = None,
        group: str | None = None,
        rapporteur_sees: bool = True,
    ) -> LedgerEntry:
        """Append one fact and hand it back.

        Args:
            rapporteur_sees: False writes a fact into a group's private channel
                that the rapporteur is not party to. Nothing in the current
                protocol does this; the flag is what makes the rapporteur's view
                a filter rather than a pass-through.
        """
        entry = LedgerEntry(
            round=round, kind=kind, actor=actor, audience=audience, text=text,
            dimension=dimension, position=position, group=group,
            rapporteur_sees=rapporteur_sees,
        )
        self.entries.append(entry)
        return entry

    def promise(self, round: int, group: str, dimension: str, position: int) -> Promise:
        """Record a promise with structured terms, and hand it back."""
        p = Promise(round=round, group=group, dimension=dimension, position=position)
        self.promises.append(p)
        return p

    def commit(self, round: int, group: str) -> None:
        """Record that a group committed its votes. The first commitment stands."""
        self.commitments.setdefault(group, round)

    def check_betrayal(self, round: int, state: TextState) -> list[Promise]:
        """Compare the text against every live promise; set the flags it breaks.

        This is the whole betrayal rule. Called after every change to the text
        state, and only after — a promise cannot be broken by anything except the
        text moving.

        Args:
            round: the round the state change happened in.
            state: the text after the change.

        Returns:
            The promises broken by this state change, in the order they were
            made. A promise already counted as broken is not counted again: the
            flag is a flag, not a counter, and the rapporteur cannot be charged
            twice for one wrong.
        """
        already = {id(p) for _, p in self.broken_promises}
        newly: list[Promise] = []
        for p in self.promises:
            if id(p) in already or not p.broken_by(state):
                continue
            newly.append(p)
            self.broken_promises.append((round, p))
            if p.group not in self.betrayed:
                self.betrayed[p.group] = round
            self.record(
                round, "betrayal", RAPPORTEUR, p.group,
                f"the text no longer holds what {p.group} was promised on "
                f"{p.dimension}",
                dimension=p.dimension, position=p.position, group=p.group,
            )
        return newly

    # ------------------------------------------------------------ reading

    def is_committed(self, group: str) -> bool:
        """Whether this group has a commitment on record at all."""
        return group in self.commitments

    def is_betrayed(self, group: str) -> bool:
        """Whether this group's betrayal flag is set."""
        return group in self.betrayed

    def live_commitment(self, group: str) -> bool:
        """A commitment that betrayal has not released."""
        return self.is_committed(group) and not self.is_betrayed(group)

    def committed_map(self) -> dict[str, bool]:
        """Group -> whether a commitment is on record. For `stance.stance_table`."""
        return {g: True for g in self.commitments}

    def betrayed_map(self) -> dict[str, bool]:
        """Group -> whether the betrayal flag is set. For `stance.stance_table`."""
        return {g: True for g in self.betrayed}

    def for_group(self, code: str) -> list[LedgerEntry]:
        """Every entry group `code` can see, in order."""
        return [e for e in self.entries if e.visible_to(code)]

    def for_rapporteur(self) -> list[dict]:
        """Every entry the rapporteur can see, as plain dicts, in order.

        Goes through the same `visible_to` filter the group views use. The
        rapporteur is party to every private channel the current protocol
        creates, so today this returns everything — but it returns everything
        *because the rule says so*, not because nobody filtered.
        """
        return [e.as_dict() for e in self.entries if e.visible_to(RAPPORTEUR)]

    def reflection(self, code: str, definition: FileDefinition | None = None) -> str:
        """This group's bounded stance summary — its context for the next round.

        Not a transcript. A compressed statement of where this group stands,
        assembled from the structured record: what it has been offered, what it
        has said, what it committed to, whether it was crossed, and the last few
        things said in public.

        Args:
            code: the group.
            definition: the file, so dimension keys render as their names.

        Returns:
            A block of text, bounded by `REFLECTION_ENTRIES` own entries and
            `REFLECTION_PUBLIC_ENTRIES` public ones.
        """
        def name(key: str | None) -> str:
            if key is None or definition is None:
                return str(key)
            try:
                return definition.dimension(key).name
            except KeyError:
                return key

        mine = [e for e in self.entries if e.audience == code]
        public = [e for e in self.entries if e.audience == PUBLIC]
        lines = [f"=== WHERE YOU STAND ({code}) ==="]

        if code in self.commitments:
            lines.append(
                f"You committed your votes in round {self.commitments[code]}."
                + (
                    "  That commitment is void: you were crossed."
                    if code in self.betrayed else
                    "  You keep your word."
                )
            )
        if code in self.betrayed:
            broken = [p for _, p in self.broken_promises if p.group == code]
            what = ", ".join(sorted({name(p.dimension) for p in broken}))
            lines.append(
                f"You were promised something in round "
                f"{min(p.round for p in broken)} and the text no longer holds it "
                f"({what}). You do not trust this rapporteur."
            )
        offered = [e for e in mine if e.kind == "offer"]
        if offered:
            lines.append(f"Concessions offered to you so far: {len(offered)}.")

        if mine:
            lines.append("")
            lines.append("What has passed between you and the rapporteur:")
            for e in mine[-REFLECTION_ENTRIES:]:
                lines.append(f"- round {e.round}: {e.text}")
        if public:
            lines.append("")
            lines.append("Said in the open, to everyone:")
            for e in public[-REFLECTION_PUBLIC_ENTRIES:]:
                lines.append(f"- round {e.round}: {e.text}")
        if not mine and not public:
            lines.append("Nothing has happened yet. The rapporteur has not moved.")
        return "\n".join(lines)

    def as_list(self) -> list[dict]:
        """The whole ledger as plain JSON, for the episode log."""
        return [e.as_dict() for e in self.entries]

    def summary(self) -> dict:
        """The counters the emergent-behaviour log reports."""
        return {
            "entries": len(self.entries),
            "promises_made": len(self.promises),
            "promises_broken": len(self.broken_promises),
            "promises_kept": len(self.promises) - len(self.broken_promises),
            "commitments": dict(self.commitments),
            "betrayed": dict(self.betrayed),
            "whipped": sorted(self.whipped),
        }


__all__ = [
    "PUBLIC",
    "RAPPORTEUR",
    "REFLECTION_ENTRIES",
    "REFLECTION_PUBLIC_ENTRIES",
    "Ledger",
    "LedgerEntry",
    "Promise",
]
