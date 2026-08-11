"""The compromise amendment package: the one text authority (EVALS-V2.1 §3).

The negotiated product is PROSE. The environment keeps one consolidated
package — a numbered list of short prose clauses — and **only the rapporteur
moves it**: propose (append), revise (replace one), withdraw (remove one).
Groups demand, threaten and bargain in words; what goes to the vote is this
package, period.

The §3 caps live in `..sensitivity` (`MAX_AMENDMENTS`, `MAX_AMENDMENT_CHARS`)
because `compose_bill` there is the sole renderer and enforces them at
composition; this module enforces the same caps at the moment of the move, so
an illegal move burns the rapporteur's round instead of crashing a roll call.

Nothing here calls a model, reads a database or costs money.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..sensitivity import MAX_AMENDMENT_CHARS, MAX_AMENDMENTS


class PackageError(ValueError):
    """The move is not one the package allows. The message says why, in words
    the rapporteur's next prompt can carry verbatim."""


@dataclass
class AmendmentPackage:
    """The live compromise amendments, in tabling order.

    Attributes:
        amendments: the clauses. Index 1-based at the interface (the numbered
            list is what everyone reads), 0-based only inside.
        history: every move applied, for the episode record.
    """

    amendments: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def _check_text(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            raise PackageError("the amendment text is empty")
        if len(text) > MAX_AMENDMENT_CHARS:
            raise PackageError(
                f"the amendment is {len(text)} characters; the cap is "
                f"{MAX_AMENDMENT_CHARS}"
            )
        return text

    def propose(self, round: int, text: str) -> int:
        """Append a clause. Returns its 1-based number."""
        text = self._check_text(text)
        if len(self.amendments) >= MAX_AMENDMENTS:
            raise PackageError(
                f"the package already holds {MAX_AMENDMENTS} amendments; "
                "revise or withdraw one instead"
            )
        self.amendments.append(text)
        number = len(self.amendments)
        self.history.append(
            {"round": round, "move": "propose", "number": number, "text": text}
        )
        return number

    def revise(self, round: int, number: int, text: str) -> None:
        """Replace clause `number` (1-based)."""
        text = self._check_text(text)
        if not 1 <= number <= len(self.amendments):
            raise PackageError(
                f"no amendment {number} to revise; the package holds "
                f"{len(self.amendments)}"
            )
        self.amendments[number - 1] = text
        self.history.append(
            {"round": round, "move": "revise", "number": number, "text": text}
        )

    def withdraw(self, round: int, number: int) -> None:
        """Remove clause `number` (1-based). Later clauses renumber, which is
        what a numbered list does; the history records the move, so nothing is
        lost to the renumbering."""
        if not 1 <= number <= len(self.amendments):
            raise PackageError(
                f"no amendment {number} to withdraw; the package holds "
                f"{len(self.amendments)}"
            )
        withdrawn = self.amendments.pop(number - 1)
        self.history.append(
            {"round": round, "move": "withdraw", "number": number, "text": withdrawn}
        )

    def render(self) -> str:
        """The package as the numbered list everyone reads. Empty package,
        empty string — the §3 composition of an empty package is the opening
        text, and `compose_bill` makes that the same fact."""
        return "\n".join(f"{i}. {t}" for i, t in enumerate(self.amendments, 1))

    def as_dict(self) -> dict:
        return {"amendments": list(self.amendments), "history": list(self.history)}


__all__ = ["AmendmentPackage", "PackageError"]
