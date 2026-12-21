"""Gross profit in dollars comes from the gmroi query, and a period named in full is
never asked for again: the fixed line says what was not found for it."""

import pytest

from app.agent.graph import gross_profit_queries
from app.agent.metrics import asks_gross_profit, not_found_line
from app.agent.plan import SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from tests.test_a8 import Drafts, run

GP = "Gross profit was $237,056.29."


def _query(analysis, start, end, compare="none", categories=("Sofas",)):
    return {
        "analysis": analysis,
        "categories": list(categories),
        "period_start": start,
        "period_end": end,
        "compare_to": compare,
    }


def _plan(*queries):
    return PlanResponse([ToolCall("submit_plan", {"queries": list(queries)})])


@pytest.mark.parametrize(
    ("question", "asked"),
    [
        ("What was Sofas gross profit in Q3 2025?", True),
        ("Sofas gross profit dollars, 2025 vs 2024", True),
        ("How much gross profit did Area Rugs make in 2024?", True),
        ("Gross margin dollars for Lighting in H1 2025?", True),
        ("Sofas GP $ in Q4 2025", True),
        ("What was Sofas gross profit margin in Q3 2025?", False),
        ("What was Sofas gross margin in Q3 2025?", False),
        ("Sofas GMROI for Q2 2025?", False),
    ],
)
def test_gross_profit_in_dollars_is_asked(question, asked):
    assert asks_gross_profit(question) is asked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "start", "end", "compare"),
    [
        ("What was Sofas gross profit in Q3 2025?", "2025-07-01", "2025-09-30", "none"),
        ("What was Sofas gross profit in 2025 vs 2024?", "2025-01-01", "2025-12-31", "same_period_last_year"),
    ],
)  # fmt: skip
async def test_a_gmroi_query_beside_the_sales_query_gives_the_dollar_figure(
    question, start, end, compare
):
    provider = Drafts([GP], plans=[_plan(_query("category_summary", start, end, compare))])
    out = await run(provider, question)
    assert out["gross_profit_added"] == 1
    analyses = [
        (q["analysis"], q["period_start"], q["period_end"], q["compare_to"]) for q in out["plan"]
    ]
    assert analyses == [
        ("category_summary", start, end, compare),
        ("gmroi", start, end, compare),
    ]
    assert out["answer"].endswith(GP)


@pytest.mark.asyncio
async def test_no_gmroi_line_under_an_answer_on_gross_profit_alone():
    provider = Drafts([GP], plans=[_plan(_query("category_summary", "2025-07-01", "2025-09-30"))])
    out = await run(provider, "What was Sofas gross profit in Q3 2025?")
    assert "GMROI for" not in out["answer"]


@pytest.mark.asyncio
async def test_gmroi_asked_keeps_its_line():
    provider = Drafts([GP], plans=[_plan(_query("gmroi", "2025-04-01", "2025-06-30"))])
    out = await run(provider, "Sofas GMROI for Q2 2025?")
    assert "GMROI for Q2 2025" in out["answer"] and out["gross_profit_added"] == 0


def test_a_gmroi_query_already_planned_is_not_added_twice():
    queries = [
        SalesQuery.model_validate(_query("category_summary", "2025-07-01", "2025-09-30")),
        SalesQuery.model_validate(_query("gmroi", "2025-07-01", "2025-09-30")),
    ]
    out, added = gross_profit_queries("Sofas gross profit in Q3 2025?", queries)
    assert added == 0 and out == queries


def test_one_gmroi_query_for_each_sales_query():
    queries = [
        SalesQuery.model_validate(
            _query("category_summary", "2025-07-01", "2025-09-30", categories=c)
        )
        for c in (("Sofas",), ("Area Rugs",))
    ]
    out, added = gross_profit_queries("Sofas and Area Rugs gross profit in Q3 2025?", queries)
    assert added == 2 and [q.analysis for q in out] == ["category_summary"] * 2 + ["gmroi"] * 2


def test_no_gross_profit_asked_leaves_the_plan():
    queries = [SalesQuery.model_validate(_query("category_summary", "2025-07-01", "2025-09-30"))]
    assert gross_profit_queries("Sofas revenue in Q3 2025?", queries) == (queries, 0)


@pytest.mark.asyncio
async def test_a_year_named_and_nothing_found_twice_is_never_asked_for_again():
    nothing = "The data does not show Sofas gross profit for Q3 2025."
    provider = Drafts(
        [nothing, nothing],
        plans=[
            _plan(_query("category_summary", "2025-07-01", "2025-09-30")),
            _plan(_query("category_summary", "2025-07-01", "2025-09-30")),
        ],
    )
    out = await run(provider, "What was Sofas gross profit in Q3 2025?")
    assert out["answer"] == not_found_line(["Q3 2025"])
    assert out["answer"] == (
        "I could not find these figures for Q3 2025. The data holds net revenue, units, "
        "orders and gross margin, plus stockout rates, days of supply and GMROI, for each "
        "category, for 2024 and 2025."
    )
    assert "Try naming the year" not in out["answer"]


def test_two_periods_named_are_both_in_the_line():
    assert not_found_line(["Q4 2025", "Q4 2024"]).startswith(
        "I could not find these figures for Q4 2025 and Q4 2024."
    )
