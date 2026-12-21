"""Days of supply when nothing was sold: a division by zero, said in a fixed line.

A window with stock and no unit sold, or no stock and no unit sold, gets the
line; the writer never sees that window's days of supply. No stock but units
sold is 0 days and is answered.
"""

import pytest

from app.agent.graph import build_graph, no_sales_line
from app.main import naming_record
from app.tools.query_sales import ToolOutcome
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import planned, query
from tests.test_query_sales import (
    GMROI_COLUMNS,
    GMROI_ROWS,
    HEALTH_COLUMNS,
    HEALTH_ROWS,
    SUMMARY_COLUMNS,
    SUMMARY_ROWS,
    SUPPLY_COLUMNS,
    RecordingRunner,
    tools,
)
from tests.test_query_sales import query as sales_query


def runner(supply_rows):
    return RecordingRunner(
        {
            "category_summary": (SUMMARY_COLUMNS, SUMMARY_ROWS),
            "inventory_health": (HEALTH_COLUMNS, HEALTH_ROWS),
            "days_of_supply": (SUPPLY_COLUMNS, supply_rows),
            "gmroi": (GMROI_COLUMNS, GMROI_ROWS),
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current", "windows", "days"),
    [
        (["current", "2025-12-28", "4600", "0"], ["current"], None),  # stock, no sale
        (["current", "2025-12-28", "0", None], ["current"], None),  # no stock, no sale
        (["current", "2025-12-28", "0", "920"], None, 0.0),  # no stock, sold: 0 days
        (["current", "2025-12-28", "4600", "920"], None, 460.0),
    ],
)
async def test_the_tool_marks_a_window_with_no_unit_sold(current, windows, days):
    rows = [current, ["comparison", "2024-12-29", "4140", "920"]]
    (outcome,) = await tools(runner(rows)).run([sales_query("inventory_health")])
    assert outcome.data.get("no_sales_windows") == windows
    assert outcome.data["current"]["days_of_supply"] == days


def test_the_line():
    assert no_sales_line("Christmas Decorations", "January 2024") == (
        "No units of Christmas Decorations were sold in January 2024, "
        "so days of supply can't be worked out."
    )


class NoSales:
    def __init__(self):
        self.runs = []

    async def run(self, queries):
        self.runs.append(list(queries))
        return [
            ToolOutcome(
                {
                    "tool": "query_sales",
                    "analysis": "inventory_health",
                    "category": "Christmas Decorations",
                    "current": {
                        "best_sellers_out_of_stock_pct": 0.0,
                        "other_products_out_of_stock_pct": 12.5,
                        "days_of_supply": None,
                    },
                    "no_sales_windows": ["current"],
                },
                {
                    "tool": "query_sales",
                    "category": "Christmas Decorations",
                    "period": [str(x.period_start), str(x.period_end)],
                },
            )
            for x in queries
        ]


@pytest.mark.asyncio
async def test_p12_gets_the_line_and_the_writer_never_sees_days_of_supply():
    window = ("2024-01-01", "2024-01-31")
    plan = planned({**query(*window, compare_to="none"), "categories": ["Christmas Decorations"]})
    provider = Drafts(["12.5% of other products were out of stock."], plans=[plan])
    graph = build_graph(provider, NoSales(), catalog=CATALOG).compile()
    out = await graph.ainvoke(
        {"question": "What were days of supply for Christmas Decorations in January 2024?"}
    )
    written = provider.calls[0][1]["content"]
    assert "days_of_supply" not in written and "no_sales_windows" not in written
    line = no_sales_line("Christmas Decorations", "January 2024")
    assert out["answer"].startswith("Category: Christmas Decorations (only 20 products")
    assert out["answer"].index(line) < out["answer"].index("12.5%")
    assert len(provider.plan_calls) == 1 and out["empty_result"] == 0
    assert out["no_sales_line"] == 1 and naming_record(out)["no_sales_line"] == 1
