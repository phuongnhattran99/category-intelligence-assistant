"""A reply without a plan reaches the user only if it is a question back (spike v6.1)."""

from __future__ import annotations

import pytest

from app.agent.plan import (
    ANSWERED_ITSELF,
    NO_PLAN_NO_QUESTION,
    REPAIR_NOTE,
    asks_back,
    make_plan,
    planner_system,
)
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider

HISTORY = [{"role": "user", "content": "How does U.S. trade policy affect Wayfair?"}]
ANSWER = "Tariffs raise the cost of imported furniture, so Wayfair's margins come under pressure."
QUESTION = "Which category and period do you mean?"
PLAN = PlanResponse(
    tool_calls=[
        ToolCall(
            "submit_plan",
            {
                "queries": [
                    {
                        "analysis": "category_summary",
                        "categories": ["Sofas"],
                        "period_start": "2025-10-01",
                        "period_end": "2025-12-31",
                        "compare_to": "same_period_last_year",
                    }
                ]
            },
        )
    ]
)


def system_of(call: dict) -> str:
    return call["messages"][0]["content"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (QUESTION, True),
        ("Could you name the category? For example, Sofas.", True),
        (ANSWER, False),
        ("", False),
        ("   ", False),
    ],
)
def test_asks_back(text, expected):
    assert asks_back(text) is expected


async def test_a_question_back_is_returned_after_one_call():
    planner = FakeProvider(plans=[PlanResponse(text=QUESTION)])
    outcome = await make_plan(planner, HISTORY)
    assert (outcome.kind, outcome.text, outcome.calls) == ("clarify", QUESTION, 1)


async def test_an_answer_instead_of_a_plan_gets_the_repair_call():
    planner = FakeProvider(plans=[PlanResponse(text=ANSWER), PLAN])
    outcome = await make_plan(planner, HISTORY)
    assert (outcome.kind, outcome.calls) == ("plan", 2)
    assert outcome.text == ""
    first, second = (system_of(c) for c in planner.plan_calls)
    assert first == planner_system(None)
    assert second == planner_system(None) + REPAIR_NOTE.format(errors=ANSWERED_ITSELF)


async def test_an_answer_twice_is_never_shown():
    planner = FakeProvider(plans=[PlanResponse(text=ANSWER)])
    outcome = await make_plan(planner, HISTORY)
    assert (outcome.kind, outcome.calls) == ("invalid", 2)
    assert outcome.errors == [ANSWERED_ITSELF]
    assert ANSWER not in outcome.text


async def test_an_answer_then_a_question_is_a_question():
    planner = FakeProvider(plans=[PlanResponse(text=ANSWER), PlanResponse(text=QUESTION)])
    outcome = await make_plan(planner, HISTORY)
    assert (outcome.kind, outcome.text, outcome.calls) == ("clarify", QUESTION, 2)


async def test_an_empty_reply_keeps_its_own_repair_note():
    planner = FakeProvider(plans=[PlanResponse(text=""), PLAN])
    outcome = await make_plan(planner, HISTORY)
    assert outcome.kind == "plan"
    assert system_of(planner.plan_calls[1]).endswith(REPAIR_NOTE.format(errors=NO_PLAN_NO_QUESTION))
