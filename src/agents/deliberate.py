"""Two-step deliberation: a group works out its line, then each member votes.

Structure mirrors the chamber. Seven hundred
agents cannot share one conversation, so:

1. **One call per group per vote.** A handful of that group's actual members are
   sampled as voices - their national parties, committee seats and voting
   records - and the group is asked what line it will take and where it expects
   to lose people. Nine calls a vote, not seven hundred.
2. **One call per MEP.** Each member sees every group's announced line, their
   own group's reasoning, and their own record, and casts a vote.

**The failure mode this design has to fight.** Handing a group line to every
member of that group is a machine for producing unanimity. The one-call-per-MEP
path with no group line already scores *below* the always-FOR floor on the rebel
metric; a deliberation layer that homogenises further would look fine on accuracy
and be actively worse at the thing deliberation exists to improve. Two deliberate
counterweights:

* the member prompt carries rebellion-relevant signal - this member's own
  defection rate *in this policy area*, and how often their national delegation
  has landed somewhere other than the group - not just the line;
* the group call is asked to name where it expects dissent, so the line arrives
  with its own exceptions attached rather than as an order.

Whether that is enough is an empirical question, which is why every run reports
the within-group disagreement distribution.

Prompt order is cache-first throughout: bill and all announced lines come first
and are byte-identical for every member voting on that bill.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from .context import BillContext
from .llm import OpenRouterClient, chat_or_error
from .member_vote import Prediction, _json_objects, normalise_position, parse_answer
from .profile import MEPProfile

import json

#: How many member voices go into a group's deliberation call.
DEFAULT_VOICES = 4

#: Smallest delegation the delegation step reasons about explicitly. Below this
#: a "delegation" is one or two people, where breaking ranks is an individual
#: act already covered by the member's own defection history, and asking a model
#: to rule on forty one-person delegations per group costs tokens for nothing.
MIN_DELEGATION_SIZE = 3

#: Cap on delegations listed per group, largest first, to bound the call.
MAX_DELEGATIONS_LISTED = 12

DELEGATION_SYSTEM = (
    "You are analysing how national delegations inside one political group of the "
    "European Parliament will behave on a vote. A delegation is the MEPs of a single "
    "national party sitting in that group.\n\n"
    "Delegations are the unit that actually breaks ranks: when a file cuts against a "
    "national party's domestic politics, its MEPs tend to break together rather than "
    "one at a time. Most delegations follow the group line on most votes. You are given "
    "each delegation's size and how often it has historically landed somewhere other "
    "than its group.\n\n"
    "For each delegation say whether it follows the group line or breaks from it, and "
    "if it breaks, how it votes instead. Use the historical break rate as your base "
    "rate and the subject of the text as the reason to depart from it.\n\n"
    'Answer with a single JSON object and nothing else: {"delegations": [{"party": '
    '"<exact party name given>", "stance": "FOLLOW", "position": "FOR", "why": "<short>"}]}. '
    '"stance" is FOLLOW or BREAK. "position" is required only when stance is BREAK and '
    "must be FOR, AGAINST or ABSTENTION."
)


@dataclass
class DelegationStance:
    party: str
    stance: str          # FOLLOW or BREAK
    position: str | None  # only when BREAK
    why: str = ""


def build_delegation_messages(
    group_label: str, line: "GroupLine", delegations: list[dict], bill: BillContext
) -> list[dict]:
    listed = [d for d in delegations if d["n_meps"] >= MIN_DELEGATION_SIZE]
    listed = listed[:MAX_DELEGATIONS_LISTED]
    parts = [
        bill.render(), "",
        f"=== GROUP: {group_label} ===",
        f"The group line on this text is {line.position}.",
    ]
    if line.reasoning:
        parts.append(f"Group reasoning: {line.reasoning}")
    if line.expected_dissent:
        parts.append(f"The group expects dissent from: {line.expected_dissent}")
    parts += ["", "=== NATIONAL DELEGATIONS IN THIS GROUP ==="]
    for d in listed:
        hist = (
            f"has voted against the group line on {d['break_rate']:.1%} of "
            f"{d['history_votes']:,} past votes in this policy area"
            if d["break_rate"] is not None else "no usable voting history"
        )
        parts.append(f"- {d['party']} ({d['country']}), {d['n_meps']} MEPs; {hist}")
    parts += [
        "", "=== THE QUESTION ===",
        "For each delegation listed, does it follow the group line or break from it?",
        'Reply with only: {"delegations": [{"party": "...", "stance": "FOLLOW|BREAK", '
        '"position": "FOR|AGAINST|ABSTENTION", "why": "<short>"}]}',
    ]
    return [
        {"role": "system", "content": DELEGATION_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ], listed


def _norm_party(name: str) -> str:
    """Normalise a party name for matching: no country suffix, no punctuation."""
    s = str(name or "").strip().lower()
    s = re.sub(r"\([^)]*\)", " ", s)          # "PS (Belgium)" -> "PS"
    s = re.sub(r"[\u2013\u2014,;/|]", " ", s)  # dashes and separators
    s = re.sub(r"[^a-z0-9\u00c0-\u024f ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def match_party(returned: str, known: list[str]) -> str | None:
    """Map a party name the model wrote back onto one we actually asked about.

    Models do not echo the label verbatim. They append the country
    ("PS (Belgium)"), expand the acronym, or reformat punctuation. An exact
    lowercase match - which is what the first implementation did - throws away
    a correct answer because it is spelled helpfully, and that alone cost about
    a third of the delegation stances in the calibration sample.
    """
    norm_known = {_norm_party(k): k for k in known}
    r = _norm_party(returned)
    if not r:
        return None
    if r in norm_known:
        return norm_known[r]
    # One name contained in the other: "ps" vs "ps belgium", "cdu" vs "cdu csu".
    for nk, orig in norm_known.items():
        if not nk:
            continue
        if r.startswith(nk + " ") or nk.startswith(r + " ") or r == nk:
            return orig
    # Token overlap, for expanded names: "partido popular" vs "pp" fails here
    # deliberately - guessing across an acronym boundary is how you mislabel a
    # delegation, and a dropped stance is safer than a wrong one.
    r_tokens = set(r.split())
    best, best_score = None, 0
    for nk, orig in norm_known.items():
        k_tokens = set(nk.split())
        if not k_tokens:
            continue
        overlap = len(r_tokens & k_tokens)
        if overlap and overlap >= max(len(k_tokens), 1) and overlap > best_score:
            best, best_score = orig, overlap
    return best


def parse_delegation_answer(text: str, known: list[str]) -> dict[str, DelegationStance]:
    out: dict[str, DelegationStance] = {}
    for blob in _json_objects(text or ""):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        rows = obj.get("delegations") if isinstance(obj, dict) else None
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            party = match_party(row.get("party", ""), known)
            if not party:
                continue
            stance = str(row.get("stance", "")).strip().upper()
            pos = normalise_position(row.get("position"))
            if stance == "BREAK" and pos:
                out[party] = DelegationStance(party, "BREAK", pos,
                                              str(row.get("why", ""))[:200])
            else:
                out[party] = DelegationStance(party, "FOLLOW", None,
                                              str(row.get("why", ""))[:200])
        if out:
            break
    return out


def delegation_stances(
    client: OpenRouterClient,
    group_label: str,
    line: "GroupLine",
    delegations: list[dict],
    bill: BillContext,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> tuple[dict[str, DelegationStance], bool]:
    messages, listed = build_delegation_messages(group_label, line, delegations, bill)
    if not listed:
        return {}, False
    resp, error = chat_or_error(
        client, messages, temperature=temperature, max_tokens=max_tokens
    )
    if error is not None:
        return {}, True
    parsed = parse_delegation_answer(resp.text, [d["party"] for d in listed])
    return parsed, not parsed

GROUP_SYSTEM = (
    "You are the coordinator of a political group in the European Parliament, working "
    "out what line the group will take on a text before the vote. You are given the "
    "text, what the group's manifesto says, and a sample of the group's members with "
    "their national parties, committee seats and voting records.\n\n"
    "Groups in this Parliament are disciplined but not monolithic: national "
    "delegations defect on issues that cut against their domestic politics, and a "
    "group line that ignores that is wrong before it is written.\n\n"
    'Answer with a single JSON object and nothing else: {"line": "FOR", "reasoning": '
    '"<one or two lines>", "expected_dissent": "<which national delegations or kinds '
    'of member are likely to break ranks, or \'none expected\'>"}. '
    '"line" must be exactly one of FOR, AGAINST, ABSTENTION.'
)

MEP_SYSTEM = (
    "You are simulating one named Member of the European Parliament during a roll-call "
    "vote. You are given the text before the House, the lines every political group has "
    "announced, and who you are - your party, your committees and how you have actually "
    "voted in the past.\n\n"
    "Your group's line is information, not an instruction. Most members follow it most "
    "of the time. Members break ranks when their national party is at odds with the "
    "group, when the file touches their committee expertise, or simply because their "
    "own record shows they do. Your voting record below says how often you have broken "
    "ranks in this policy area specifically. Use it: if that number is high, you are the "
    "kind of member who does, and voting the line every time would be out of character.\n\n"
    'Answer with a single JSON object and nothing else: {"position": "FOR", "reason": '
    '"<one short line>"}. "position" must be exactly one of FOR, AGAINST, ABSTENTION.'
)


@dataclass
class GroupLine:
    group_code: str
    group_label: str
    position: str
    reasoning: str = ""
    expected_dissent: str = ""
    parse_error: bool = False
    from_cache: bool = False


@dataclass
class DeliberationStats:
    group_calls: int = 0
    group_parse_errors: int = 0
    delegation_calls: int = 0
    delegation_parse_errors: int = 0
    delegations_listed: int = 0
    delegations_breaking: int = 0
    #: (vote_id, group_code, n_members, n_off_line) for the disagreement report.
    disagreement: list[tuple[int, str, int, int]] = field(default_factory=list)


def sample_voices(profiles: list[MEPProfile], n: int, seed: int) -> list[MEPProfile]:
    """A deterministic sample of a group's members, for the deliberation call."""
    ordered = sorted(profiles, key=lambda p: p.member_id)
    if len(ordered) <= n:
        return ordered
    idx = sorted(random.Random(seed).sample(range(len(ordered)), n))
    return [ordered[i] for i in idx]


def _voice_block(p: MEPProfile) -> str:
    bits = [f"- {p.name} ({p.country}"]
    if p.national_party:
        bits.append(f", {p.national_party}")
    bits.append(")")
    line = "".join(bits)
    if p.committees:
        line += f"; committees {', '.join(c.split(' ')[0] for c in p.committees[:4])}"
    c = p.capsule
    if c.n_votes:
        line += (
            f"; historically votes for {c.rates.get('FOR', 0):.0%} of the time"
        )
        if c.defection_rate is not None:
            line += f", breaks with the group {c.defection_rate:.1%} of the time"
    return line


def build_group_messages(
    group_label: str, voices: list[MEPProfile], bill: BillContext, manifesto: list
) -> list[dict]:
    parts = [bill.render(), "", f"=== YOUR GROUP: {group_label} ==="]
    for label, excerpt in manifesto:
        parts += [f"[{label}]", excerpt, ""]
    parts.append("A sample of your members:")
    parts += [_voice_block(p) for p in voices]
    parts += [
        "",
        "=== THE QUESTION ===",
        "What line does the group take on this text, and where do you expect to lose "
        "members?",
        'Reply with only: {"line": "FOR|AGAINST|ABSTENTION", "reasoning": "<one or two '
        'lines>", "expected_dissent": "<who is likely to break ranks>"}',
    ]
    return [
        {"role": "system", "content": GROUP_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


def parse_group_answer(text: str) -> tuple[str | None, str, str]:
    for blob in _json_objects(text or ""):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        pos = normalise_position(obj.get("line") or obj.get("position"))
        if pos:
            return (
                pos,
                str(obj.get("reasoning") or "").strip().replace("\n", " ")[:400],
                str(obj.get("expected_dissent") or "").strip().replace("\n", " ")[:300],
            )
    pos, _ = parse_answer(text or "")
    return pos, "", ""


def group_line(
    client: OpenRouterClient,
    group_code: str,
    group_label: str,
    voices: list[MEPProfile],
    bill: BillContext,
    manifesto: list,
    temperature: float = 0.0,
    max_tokens: int = 400,
) -> GroupLine:
    messages = build_group_messages(group_label, voices, bill, manifesto)
    resp, error = chat_or_error(
        client, messages, temperature=temperature, max_tokens=max_tokens
    )
    if error is not None:
        return GroupLine(group_code, group_label, "FOR", parse_error=True)
    pos, reasoning, dissent = parse_group_answer(resp.text)
    if not pos:
        return GroupLine(group_code, group_label, "FOR", parse_error=True,
                         from_cache=resp.from_cache)
    return GroupLine(group_code, group_label, pos, reasoning, dissent,
                     from_cache=resp.from_cache)


def render_announced(lines: dict[str, GroupLine]) -> str:
    """Every group's announced line - identical for all members of a vote."""
    out = ["=== LINES ANNOUNCED BY THE GROUPS ==="]
    for code in sorted(lines):
        gl = lines[code]
        out.append(f"{gl.group_label}: {gl.position}")
    return "\n".join(out)


def build_mep_messages(
    profile: MEPProfile,
    bill: BillContext,
    announced: str,
    own: GroupLine | None,
    delegation: "DelegationStance | None" = None,
) -> list[dict]:
    """Cache-first: bill and announced lines shared, member-specific part last."""
    parts = [bill.render(), "", announced, "", "=== YOUR TASK ===",
             "You will be told which Member you are. Decide how that member votes."]
    parts += ["", profile.render()]
    if own is not None:
        parts += [
            "",
            f"=== YOUR GROUP'S POSITION ===",
            f"{own.group_label} has announced: {own.position}.",
        ]
        if own.reasoning:
            parts.append(f"The group's reasoning: {own.reasoning}")
        if own.expected_dissent:
            parts.append(
                f"The group itself expects dissent from: {own.expected_dissent}"
            )
        parts.append(
            "You are free to vote against this line. Weigh it against your own record "
            "and your national party's position."
        )
        if delegation is not None:
            if delegation.stance == "BREAK" and delegation.position:
                parts += [
                    "",
                    "=== YOUR NATIONAL DELEGATION ===",
                    f"Your delegation ({delegation.party}) is breaking with the group on "
                    f"this text and voting {delegation.position}.",
                ]
                if delegation.why:
                    parts.append(f"Their reason: {delegation.why}")
                parts.append(
                    "Delegations that break usually break together. Vote with your "
                    "delegation unless your own record gives you a reason not to."
                )
            else:
                parts += [
                    "",
                    "=== YOUR NATIONAL DELEGATION ===",
                    f"Your delegation ({delegation.party}) is staying with the group line.",
                ]
    else:
        parts += [
            "",
            "=== NO GROUP LINE ===",
            "You are non-attached. No group speaks for you and no line binds you.",
        ]
    parts += [
        "",
        "=== THE QUESTION ===",
        "How do you cast your vote on this text?",
        'Reply with only: {"position": "FOR|AGAINST|ABSTENTION", "reason": "<one short line>"}',
    ]
    return [
        {"role": "system", "content": MEP_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


def predict_one_deliberative(
    client: OpenRouterClient,
    profile: MEPProfile,
    bill: BillContext,
    announced: str,
    own: GroupLine | None,
    temperature: float = 0.0,
    max_tokens: int = 300,
    delegation: "DelegationStance | None" = None,
) -> Prediction:
    from .member_vote import RETRY_REMINDER

    messages = build_mep_messages(profile, bill, announced, own, delegation)
    first, error = chat_or_error(
        client, messages, temperature=temperature, max_tokens=max_tokens
    )
    if error is not None:
        return Prediction(bill.vote_id, profile.member_id, "ABSTENTION",
                          parse_error=True, api_error=error)

    pos, reason = parse_answer(first.text)
    if pos:
        return Prediction(bill.vote_id, profile.member_id, pos, reason,
                          from_cache=first.from_cache)

    retry = messages + [
        {"role": "assistant", "content": first.text[:2000]},
        {"role": "user", "content": RETRY_REMINDER},
    ]
    second, error = chat_or_error(
        client, retry, temperature=temperature, max_tokens=max_tokens
    )
    if error is not None:
        return Prediction(bill.vote_id, profile.member_id, "ABSTENTION",
                          parse_error=True, retried=True, api_error=error)
    pos, reason = parse_answer(second.text)
    if pos:
        return Prediction(bill.vote_id, profile.member_id, pos, reason, retried=True,
                          from_cache=second.from_cache)
    return Prediction(bill.vote_id, profile.member_id, "ABSTENTION",
                      reason="unparseable reply", parse_error=True, retried=True)
