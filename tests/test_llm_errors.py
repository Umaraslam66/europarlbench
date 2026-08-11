"""The one error contract every call site shares, and the hard-abort gate.

`chat_or_error` is the only place in `src/agents/` that decides what happens
when a call fails. Two rules, and both are load-bearing:

* a 401/402/403 kills the run — a batch that swallowed a dead account would
  write a prediction file full of manufactured ABSTENTIONs that looks complete;
* anything else is absorbed and recorded, because one bad reply out of 14,368
  is not a reason to throw the run away.

No network, no API key, no database. These use a fake client.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.agents.context import BillContext
from src.agents.deliberate import (
    GroupLine, delegation_stances, group_line, predict_one_deliberative,
)
from src.agents.llm import FatalLLMError, LLMError, LLMResponse, chat_or_error
from src.agents.member_vote import predict_one
from src.agents.profile import Capsule, MEPProfile


class _Raises:
    """A client whose every call fails the same way."""

    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_tokens=400, **extra):
        self.calls += 1
        raise self.exc


class _Answers:
    def __init__(self, text):
        self.text = text
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_tokens=400, **extra):
        self.calls += 1
        return LLMResponse(text=self.text, from_cache=True, model_used="fake")


def _bill() -> BillContext:
    return BillContext(
        vote_id=1,
        vote_date=date(2025, 1, 1),
        title="A bill",
        procedure_reference="2025/0001(COD)",
        procedure_type="COD",
        policy_areas=["3 Community policies"],
        summary="What the text is about.",
    )


def _profile() -> MEPProfile:
    return MEPProfile(
        member_id=7,
        name="A Member",
        country="Ireland",
        group_code="EPP",
        group_label="European People's Party",
        national_party="Some Party",
        committees=[],
        capsule=Capsule(),
    )


def _delegations() -> list[dict]:
    return [{
        "party": "Some Party", "country": "Ireland", "n_meps": 5,
        "break_rate": 0.1, "history_votes": 100, "member_ids": [7, 8, 9, 10, 11],
    }]


FATAL = FatalLLMError("OpenRouter returned HTTP 402: out of credit")
SOFT = LLMError("OpenRouter call failed. Last detail: transport error")


def test_chat_or_error_reraises_fatal():
    with pytest.raises(FatalLLMError):
        chat_or_error(_Raises(FATAL), [{"role": "user", "content": "hi"}])


def test_chat_or_error_absorbs_everything_else():
    response, error = chat_or_error(_Raises(SOFT), [{"role": "user", "content": "hi"}])
    assert response is None
    assert error is not None and "transport error" in error


def test_chat_or_error_truncates_the_message_to_200_chars():
    """200 is what the details CSV records; it must not grow silently."""
    response, error = chat_or_error(_Raises(LLMError("x" * 5000)), [])
    assert response is None
    assert len(error) == 200


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda c: predict_one(c, _profile(), _bill()), id="predict_one"),
        pytest.param(
            lambda c: predict_one_deliberative(c, _profile(), _bill(), "", None),
            id="predict_one_deliberative",
        ),
        pytest.param(
            lambda c: group_line(c, "EPP", "EPP", [_profile()], _bill(), []),
            id="group_line",
        ),
        pytest.param(
            lambda c: delegation_stances(
                c, "EPP", GroupLine("EPP", "EPP", "FOR"), _delegations(), _bill()
            ),
            id="delegation_stances",
        ),
    ],
)
def test_every_call_site_lets_a_fatal_error_through(call):
    """The 401/402/403 gate holds at all four call sites, not just one."""
    with pytest.raises(FatalLLMError):
        call(_Raises(FATAL))


def test_a_soft_failure_becomes_an_abstention_with_the_reason_recorded():
    client = _Raises(SOFT)
    prediction = predict_one(client, _profile(), _bill())
    assert prediction.predicted_position == "ABSTENTION"
    assert prediction.parse_error is True
    assert prediction.api_error and "transport error" in prediction.api_error
    assert client.calls == 1, "a soft failure on the first call must not be retried"


def test_a_soft_failure_on_the_deliberative_path_behaves_the_same():
    prediction = predict_one_deliberative(_Raises(SOFT), _profile(), _bill(), "", None)
    assert prediction.predicted_position == "ABSTENTION"
    assert prediction.parse_error is True
    assert prediction.api_error


def test_a_soft_failure_leaves_the_group_line_at_its_default():
    line = group_line(_Raises(SOFT), "EPP", "EPP", [_profile()], _bill(), [])
    assert line.position == "FOR"
    assert line.parse_error is True


def test_a_soft_failure_returns_no_delegation_stances():
    stances, failed = delegation_stances(
        _Raises(SOFT), "EPP", GroupLine("EPP", "EPP", "FOR"), _delegations(), _bill()
    )
    assert stances == {}
    assert failed is True


def test_an_unparseable_reply_still_costs_a_second_call():
    """The reformat retry is not error handling and must survive the unification."""
    client = _Answers("no json here, and no bare keyword either")
    prediction = predict_one(client, _profile(), _bill())
    assert client.calls == 2
    assert prediction.retried is True
    assert prediction.predicted_position == "ABSTENTION"
    assert prediction.parse_error is True
