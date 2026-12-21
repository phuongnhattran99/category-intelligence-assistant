"""Causes a citation stands behind stay in 10-K answers; the code writes the figure a
question about a cause is about."""

import pytest

from app.agent.graph import (
    CAUSE_NOTE,
    MAIN_FIGURE_SHOWN,
    build_graph,
    main_figure,
)
from app.agent.validators import strip_unsourced_causes
from app.tools.query_sales import ToolOutcome
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import planned, query

SOFAS_Q4 = {
    "category": "Sofas",
    "period": "Q4 2025",
    "comparison_period": "Q4 2024",
    "current": {"net_revenue": 838616.01, "units": 804, "orders": 802, "gross_margin_pct": 28.3},
    "comparison": {"net_revenue": 917292.99, "units": 904, "orders": 900, "gross_margin_pct": 27.5},
    "change": {
        "net_revenue": -78676.98,
        "net_revenue_pct": -8.6,
        "units": -100,
        "units_pct": -11.1,
        "orders": -98,
        "gross_margin_pts": 0.8,
    },
}
SOFAS_Q3 = {
    **SOFAS_Q4,
    "period": "Q3 2025",
    "comparison_period": "Q3 2024",
    "current": {"net_revenue": 965270.43, "units": 872, "orders": 871, "gross_margin_pct": 28.1},
    "comparison": {"net_revenue": 943438.99, "units": 909, "orders": 909, "gross_margin_pct": 27.7},
    "change": {"net_revenue_pct": 2.3, "units_pct": -4.1, "orders": -38, "gross_margin_pts": 0.4},
}
PLAN = [query("2025-10-01", "2025-12-31", analysis="category_summary")]
REVENUE = "Sofas net revenue: $838,616.01 in Q4 2025 vs $917,292.99 in Q4 2024 (-8.6%)."


# -- (a) a cause in a 10-K answer ----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        # D19 on c748845: one citation for the paragraph, at its end.
        "Wayfair explains that its sales are sensitive to changes in consumer spending "
        "because its business depends on consumer demand for its products. It notes that "
        "consumers may view many of the items it offers as discretionary rather than "
        "essential[1].",
        # E06 on c748845: a lead-in line, then the points it introduces, cited.
        "Wayfair's 2025 revenue grew because\n\n* higher average order value resulting from "
        "brand and consumer-mix shifts, and\n* higher number of orders compared with 2024 [4]",
    ],
)
def test_a_cause_a_citation_stands_behind_stays(answer):
    assert strip_unsourced_causes(answer) == answer


@pytest.mark.parametrize(
    ("answer", "kept"),
    [
        (
            "Wayfair's revenue grew 5% in 2025 [1].\n\nThis was probably driven by stronger "
            "demand for furniture.",
            "Wayfair's revenue grew 5% in 2025 [1].",
        ),
        (
            "Sales are sensitive to consumer spending because the products are discretionary "
            "[2]. The fall was likely due to weaker housing activity.",
            "Sales are sensitive to consumer spending because the products are discretionary [2].",
        ),
    ],
)
def test_a_cause_after_the_last_citation_goes(answer, kept):
    assert strip_unsourced_causes(answer) == kept


# -- (b) the figure a question about a cause is about --------------------------


@pytest.mark.parametrize(
    ("question", "line"),
    [
        ("Why did Sofas revenue fall in Q4 2025?", REVENUE),
        ("Was the Sofas drop in Q4 2025 just seasonal?", REVENUE),
        ("Was inventory a factor in Sofas' Q4 2025 performance?", REVENUE),
        (
            "Why did Sofas margin rise in Q4 2025?",
            "Sofas gross margin: 28.3% in Q4 2025 vs 27.5% in Q4 2024 (+0.8 pts).",
        ),
        (
            "Why did Sofas units fall in Q4 2025?",
            "Sofas units: 804 in Q4 2025 vs 904 in Q4 2024 (-11.1%).",
        ),
        (
            "What drove Sofas orders down in Q4 2025?",
            "Sofas orders: 802 in Q4 2025 vs 900 in Q4 2024 (-98).",
        ),
    ],
)
def test_the_main_figure(question, line):
    assert main_figure(question, PLAN, [SOFAS_Q4])[1] == line


def test_the_period_the_question_names():
    assert (
        main_figure("Why did Sofas revenue fall in Q4 2025?", PLAN, [SOFAS_Q3, SOFAS_Q4])[1]
        == REVENUE
    )


@pytest.mark.parametrize(
    ("question", "plan", "results"),
    [
        ("How did Sofas do in Q4 2025?", PLAN, [SOFAS_Q4]),
        ("Why did Sofas revenue fall in Q4 2025?", PLAN, [{**SOFAS_Q4, "comparison": None}]),
        (
            "Why did revenue fall in Q4 2025?",
            [{**PLAN[0], "categories": ["Sofas", "Area Rugs"]}],
            [SOFAS_Q4],
        ),
    ],
)
def test_no_main_figure(question, plan, results):
    assert main_figure(question, plan, results) is None


class Summaries:
    def __init__(self, *data):
        self.data = data

    async def run(self, queries):
        return [ToolOutcome(d, {"tool": "query_sales", "category": "Sofas"}) for d in self.data]


@pytest.mark.asyncio
async def test_g05_lines_in_order_and_the_revenue_cannot_go():
    # The writer leaves the revenue out, as G05 did once in three on 20c68be.
    draft = "Units: 804 in Q4 2025 vs 904 in Q4 2024 (-100). Orders: 802 vs 900 (-98)."
    plan = planned(
        query("2025-10-01", "2025-12-31", analysis="category_summary"),
        query("2025-07-01", "2025-09-30", analysis="category_summary"),
    )
    provider = Drafts([draft], plans=[plan])
    graph = build_graph(provider, Summaries(SOFAS_Q4, SOFAS_Q3), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "Was the Sofas drop in Q4 2025 just seasonal?"})
    lines = [line for line in out["answer"].split("\n") if line.strip()]
    assert lines[0].startswith("Category: Sofas") and lines[1].startswith("Period:")
    assert lines[2] == REVENUE
    assert lines[3].startswith("There's no market data here")
    assert lines[4] == CAUSE_NOTE
    assert lines[5] == draft
    asked = provider.calls[0][-1]["content"]
    assert MAIN_FIGURE_SHOWN.format("Net revenue") in asked
