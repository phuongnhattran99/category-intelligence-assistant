"""A split asked for over a range of months or quarters is split inside that range;
one total over several parts is never the answer to it."""

from datetime import date

import pytest

from app.agent.periods import named_ranges, split_queries, split_range_hint
from app.agent.plan import SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from tests.test_a8 import Drafts, run

GP = "Gross profit was $237,056.29."


def _query(start, end, categories=("Sofas",)):
    return {
        "analysis": "category_summary",
        "categories": list(categories),
        "period_start": start,
        "period_end": end,
        "compare_to": "none",
    }


@pytest.mark.parametrize(
    ("question", "ranges"),
    [
        ("Sofas revenue by month from March to June 2025", [(date(2025, 3, 1), date(2025, 6, 30))]),
        ("Monthly Sofas revenue, Mar-Jun 2025", [(date(2025, 3, 1), date(2025, 6, 30))]),
        ("Sofas units by month between April and July 2024", [(date(2024, 4, 1), date(2024, 7, 31))]),
        ("Sofas by month, November to February 2025", [(date(2024, 11, 1), date(2025, 2, 28))]),
        ("Sofas revenue by quarter from Q1 to Q3 2025", [(date(2025, 1, 1), date(2025, 9, 30))]),
        ("Quarterly Sofas revenue between Q2 2024 and Q1 2025", [(date(2024, 4, 1), date(2025, 3, 31))]),
        ("Sofas revenue by month for March and June 2025", []),
        ("Sofas revenue in June 2025", []),
        ("Sofas by month from March to June 2023", []),
    ],
)  # fmt: skip
def test_ranges_named(question, ranges):
    assert named_ranges(question) == ranges


def test_a_month_range_is_split_inside_it():
    planned = [SalesQuery.model_validate(_query("2025-03-01", "2025-06-30"))]
    parts, n = split_queries("Sofas revenue by month from March to June 2025", planned, "month")
    assert n == 4
    assert [(q.period_start.month, q.period_end.day) for q in parts] == [
        (3, 31),
        (4, 30),
        (5, 31),
        (6, 30),
    ]


def test_a_quarter_range_is_split_inside_it():
    planned = [SalesQuery.model_validate(_query("2025-01-01", "2025-09-30"))]
    parts, n = split_queries("Sofas revenue by quarter from Q1 to Q3 2025", planned, "quarter")
    assert n == 3 and [q.period_start.month for q in parts] == [1, 4, 7]


@pytest.mark.asyncio
async def test_the_range_reaches_the_plan():
    plan = PlanResponse(
        [ToolCall("submit_plan", {"queries": [_query("2025-03-01", "2025-06-30")]})]
    )
    out = await run(Drafts([GP], plans=[plan]), "Sofas revenue by month from March to June 2025")
    assert out["period_split"] == 4 and len(out["plan"]) == 4


@pytest.mark.asyncio
async def test_a_split_asked_for_that_cannot_be_made_gets_the_hint_not_a_total():
    plan = PlanResponse(
        [ToolCall("submit_plan", {"queries": [_query("2025-03-01", "2025-06-30")]})]
    )
    out = await run(Drafts([GP], plans=[plan]), "Sofas revenue by month for March and June 2025")
    assert out["answer"] == split_range_hint("month")
    assert "237" not in out["answer"]


@pytest.mark.asyncio
async def test_one_part_asked_by_part_is_its_own_figure():
    plan = PlanResponse(
        [ToolCall("submit_plan", {"queries": [_query("2025-07-01", "2025-09-30")]})]
    )
    out = await run(Drafts([GP], plans=[plan]), "Sofas revenue by quarter for Q3 2025")
    assert out["answer"] != split_range_hint("quarter") and out["answer"].endswith(GP)
