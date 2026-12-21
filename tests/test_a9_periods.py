"""A9 (5): a point in time, windows too short for stock, and empty stock results.

CM, 30/11. GR-11 on 1dea87d planned "exit
2025 ... end of 2024" as 31 December alone, and the answer said there was no data.
"""

from datetime import date

import pytest

from app.agent.clarify import PERIOD_QUESTION
from app.agent.graph import SHORT_WINDOW_REMINDER, build_graph
from app.agent.periods import empty_in_scope, short_windows, widen_points
from app.agent.plan import SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from app.main import naming_record
from app.tools.query_sales import ToolOutcome
from tests.test_a8 import CATALOG, Drafts

GR11 = "Did Sofas exit 2025 with lower days of supply than they had at the end of 2024?"


def query(start, end, analysis="inventory_health", compare_to="same_period_last_year"):
    return {
        "analysis": analysis,
        "categories": ["Sofas"],
        "period_start": start,
        "period_end": end,
        "compare_to": compare_to,
    }


def q(*args, **kwargs):
    return SalesQuery.model_validate(query(*args, **kwargs))


def planned(*queries):
    return PlanResponse([ToolCall("submit_plan", {"queries": list(queries)})])


# -- (5a) a point is the named period it closes --------------------------------


def test_the_end_of_a_year_is_the_year():
    out, widened = widen_points(GR11, [q("2025-12-31", "2025-12-31")])
    assert (out[0].period_start, out[0].period_end) == (date(2025, 1, 1), date(2025, 12, 31))
    assert out[0].compare_to == "same_period_last_year" and widened == 1


@pytest.mark.parametrize(
    ("question", "window", "widened_to"),
    [
        (
            "Days of supply for Sofas as of Q3 2025?",
            ("2025-09-28", "2025-09-30"),
            ("2025-07-01", "2025-09-30"),
        ),
        (
            "Sofas GMROI at the end of March 2025?",
            ("2025-03-31", "2025-03-31"),
            ("2025-03-01", "2025-03-31"),
        ),
    ],
)
def test_the_smallest_named_period_holding_the_window(question, window, widened_to):
    out, _ = widen_points(question, [q(*window, analysis="gmroi")])
    assert (str(out[0].period_start), str(out[0].period_end)) == widened_to


@pytest.mark.parametrize(
    ("question", "the_query"),
    [
        (GR11, query("2025-12-31", "2025-12-31", analysis="category_summary")),
        ("Sofas days of supply on 31 Dec 2025?", query("2025-12-31", "2025-12-31")),
        ("Weeks of supply at end of Q4?", query("2025-12-28", "2025-12-31")),  # B11: no year
        (GR11, query("2025-01-01", "2025-12-31")),
    ],
)
def test_left_alone(question, the_query):
    original = SalesQuery.model_validate(the_query)
    assert widen_points(question, [original]) == ([original], 0)


# -- (5b) a stock window needs a week ------------------------------------------


def test_short_windows_are_counted_current_and_compared():
    assert short_windows([q("2025-12-31", "2025-12-31")]) == 2
    assert short_windows([q("2025-12-25", "2025-12-31")]) == 0
    assert short_windows([q("2025-12-31", "2025-12-31", analysis="category_summary")]) == 0


# -- (5c) empty inside the data ------------------------------------------------

EMPTY = {
    "best_sellers_out_of_stock_pct": None,
    "other_products_out_of_stock_pct": None,
    "days_of_supply": None,
}
FULL = {**EMPTY, "days_of_supply": 75.2}


def outcome(analysis, current, comparison=None, windows=("2025-10-01", "2025-12-31"), before=None):
    data = {"analysis": analysis, "current": current, "comparison": comparison}
    source = {"period": list(windows), "comparison_period": list(before) if before else None}
    return data, source


def test_an_empty_stock_window_inside_the_data_is_found():
    assert empty_in_scope([outcome("inventory_health", EMPTY)])
    assert empty_in_scope(
        [outcome("inventory_health", FULL, EMPTY, before=("2024-10-01", "2024-12-31"))]
    )
    assert empty_in_scope([outcome("gmroi", {"gmroi": None, "gross_profit": 0})])


def test_outside_the_data_or_revenue_of_zero_is_not_empty():
    assert not empty_in_scope(
        [outcome("inventory_health", FULL, EMPTY, before=("2023-10-01", "2023-12-31"))]
    )
    assert not empty_in_scope([outcome("category_summary", {"net_revenue": 0, "units": 0})])
    assert not empty_in_scope([outcome("inventory_health", FULL)])


# -- in the graph --------------------------------------------------------------


class Stock:
    def __init__(self, current):
        self.current = current
        self.queries = []

    async def run(self, queries):
        self.queries.extend(queries)
        return [
            ToolOutcome(
                {
                    "tool": "query_sales",
                    "analysis": x.analysis,
                    "category": "Sofas",
                    "current": self.current,
                },
                {
                    "tool": "query_sales",
                    "category": "Sofas",
                    "period": [str(x.period_start), str(x.period_end)],
                },
            )
            for x in queries
        ]


async def ask(question, plans, current=FULL, drafts=("Days of supply was 75.2 days.",)):
    provider, tools = Drafts(list(drafts), plans=plans), Stock(current)
    out = (
        await build_graph(provider, tools, catalog=CATALOG)
        .compile()
        .ainvoke({"question": question})
    )
    return out, provider, tools


@pytest.mark.asyncio
async def test_gr11_is_planned_as_the_two_years_without_asking_the_planner_again():
    out, provider, tools = await ask(GR11, [planned(query("2025-12-31", "2025-12-31"))])
    assert (str(tools.queries[0].period_start), str(tools.queries[0].period_end)) == (
        "2025-01-01",
        "2025-12-31",
    )
    assert len(provider.plan_calls) == 1 and out["point_widened"] == 1
    assert out["short_windows"] == 0 and "75.2" in out["answer"]


@pytest.mark.asyncio
async def test_a_short_window_is_planned_once_more():
    out, provider, tools = await ask(
        "Sofas days of supply on 31 Dec 2025?",
        [planned(query("2025-12-31", "2025-12-31")), planned(query("2025-12-01", "2025-12-31"))],
    )
    assert SHORT_WINDOW_REMINDER in provider.plan_calls[1]["messages"][-1]["content"]
    assert str(tools.queries[0].period_start) == "2025-12-01"
    assert out["replanned"] == 1 and out["short_windows"] == 2


@pytest.mark.asyncio
async def test_still_short_asks_for_the_period():
    short = planned(query("2025-12-31", "2025-12-31"))
    out, provider, tools = await ask("Sofas days of supply on 31 Dec 2025?", [short, short])
    assert out["answer"] == PERIOD_QUESTION and tools.queries == [] and provider.calls == []
    assert naming_record(out)["short_windows"] == 2
