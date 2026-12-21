"""An orders or units figure named for a metric the data does not hold is counted."""

import pytest

from app.agent.validators import metric_name_mismatches
from tests.test_a8 import Drafts, plan, run

TOOLS = [
    {
        "tool": "query_sales",
        "analysis": "category_summary",
        "current": {"net_revenue": 838616.01, "units": 804, "orders": 802},
        "comparison": {"net_revenue": 917292.99, "units": 904, "orders": 900},
        "change": {"units": -100, "orders": -98},
    }
]


@pytest.mark.parametrize(
    ("answer", "count"),
    [
        ("Sofas had 802 customers in Q4 2025.", 1),
        ("Customers: 802 vs 900", 2),
        ("Customers: 802 in Q4 2025 vs 900 in Q4 2024.", 1),
        ("The number of buyers fell by 98.", 1),
        ("Sofas drew 804 shoppers.", 1),
        ("Site traffic was 900 visits.", 1),
        ("Sofas had 802 orders in Q4 2025.", 0),
        ("802 orders from returning customers", 0),
        ("Units sold: 804 | Orders: 802", 0),
        ("Customers spent $838,616.01 on Sofas.", 0),
        ("Sofas had 777 customers.", 0),
        ("Net revenue was $838,616.01.", 0),
    ],
)
def test_counted_only_when_the_figure_is_orders_or_units(answer, count):
    assert metric_name_mismatches(answer, TOOLS) == count


def test_no_tool_figures_nothing_counted():
    assert metric_name_mismatches("Sofas had 802 customers.", []) == 0


@pytest.mark.asyncio
async def test_the_count_reaches_the_turn_and_the_answer_is_unchanged():
    from tests.test_a8 import Sales

    class Counts(Sales):
        async def run(self, queries):
            outcomes = await super().run(queries)
            for o in outcomes:
                o.data["current"] = {"orders": 802}
            return outcomes

    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent.graph import build_graph
    from tests.test_a8 import CATALOG

    provider = Drafts(["Sofas had 802 customers in Q4 2025."], plans=[plan()])
    graph = build_graph(provider, Counts(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    out = await graph.ainvoke(
        {"question": "How many orders did Sofas get in Q4 2025?"},
        {"configurable": {"thread_id": "t"}},
    )
    assert out["metric_name_mismatch"] == 1
    assert out["answer"].endswith("Sofas had 802 customers in Q4 2025.")


@pytest.mark.asyncio
async def test_an_answer_with_no_count_counts_nothing():
    out = await run(Drafts(["Gross profit was $237,056.29."], plans=[plan()]), "Sofas GP Q4 2025?")
    assert out["metric_name_mismatch"] == 0
