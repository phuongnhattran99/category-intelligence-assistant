"""A follow-up keeps the turn before's context: a quarter without a year takes the
year of the turn before, and after a refused call a turn with a period is never
asked for the refused question's category."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import CATEGORY_QUESTION, with_year, year_question
from app.agent.graph import build_graph, previous_year
from app.llm.provider import PlanResponse, ToolCall
from tests.test_a8 import CATALOG, Drafts, Sales

GP = "Gross profit was $237,056.29."


def _query(start, end, compare="none", categories=("Sofas",)):
    return {
        "analysis": "category_summary",
        "categories": list(categories),
        "period_start": start,
        "period_end": end,
        "compare_to": compare,
    }


def submit(*queries):
    return PlanResponse([ToolCall("submit_plan", {"queries": list(queries)})])


async def two_turns(first, second, plans, drafts=(GP, GP)):
    provider = Drafts(list(drafts), plans=plans)
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    await graph.ainvoke({"question": first}, thread)
    return await graph.ainvoke({"question": second}, thread), provider


@pytest.mark.parametrize(
    ("text", "year", "dated"),
    [
        ("And Q3?", 2025, "And Q3 2025?"),
        ("What about H1 and March?", 2024, "What about H1 2024 and March 2024?"),
        ("Q3 last year?", 2025, "Q3 last year?"),
        ("Q3 2024?", 2025, "Q3 2024?"),
        ("And the same quarter?", 2025, "And the same quarter?"),
        ("How did Lighting do?", 2025, "How did Lighting do?"),
    ],
)
def test_a_part_without_a_year_takes_the_year(text, year, dated):
    assert with_year(text, year) == dated


def test_the_year_of_the_turn_before_is_its_own_period_one_year_only():
    assert previous_year([_query("2025-10-01", "2025-12-31", "same_period_last_year")]) == 2025
    assert previous_year([_query("2024-07-01", "2025-06-30")]) is None
    assert (
        previous_year([_query("2025-01-01", "2025-03-31"), _query("2024-01-01", "2024-03-31")])
        is None
    )
    assert previous_year([]) is None


@pytest.mark.asyncio
async def test_a_quarter_without_a_year_after_q4_2025_is_q3_2025():
    out, provider = await two_turns(
        "What was Sofas revenue in Q4 2025?",
        "And Q3?",
        [submit(_query("2025-10-01", "2025-12-31")), submit(_query("2025-07-01", "2025-09-30"))],
    )
    assert out["answer"] != year_question(["Q3"]) and out["plan_kind"] == "plan"
    assert provider.plan_calls[-1]["messages"][-1]["content"].endswith("Q3 2025?")


@pytest.mark.asyncio
async def test_a_quarter_without_a_year_and_no_turn_before_is_asked_for():
    provider = Drafts(
        [GP], plans=[submit(_query("2025-07-01", "2025-09-30", categories=("Area Rugs",)))]
    )
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    out = await graph.ainvoke(
        {"question": "Q3 numbers for Area Rugs?"}, {"configurable": {"thread_id": "t"}}
    )
    assert out["answer"] == year_question(["Q3"])


@pytest.mark.asyncio
async def test_after_a_refused_call_a_turn_with_a_period_is_not_asked_its_category():
    out, provider = await two_turns(
        "Should we cut Sofas from the range?",
        "ok, just show revenue for Q4 2025 then",
        [
            PlanResponse([], text="Which category do you mean?"),
            submit(_query("2025-10-01", "2025-12-31")),
        ],
        drafts=(GP,),
    )
    assert out["answer"] != CATEGORY_QUESTION and "Which category" not in out["answer"]
    asked = json.dumps(provider.plan_calls[-1]["messages"])
    assert "Sofas" in asked
