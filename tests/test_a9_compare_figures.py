"""A turn with a comparison gives each figure for both periods, or with its change."""

import pytest

from app.agent.graph import COMPARE_BOTH_NOTE, build_graph
from app.agent.validators import comparison_gaps
from app.tools.query_sales import ToolOutcome
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import planned, query

G02 = (
    "Were the Q4 2025 Sofas stockouts concentrated in the best-sellers or spread across the range?"
)
STOCK = {
    "category": "Sofas",
    "comparison_period": "Q4 2024",
    "analysis": "inventory_health",
    "current": {"best_sellers_out_of_stock_pct": 30.07, "other_products_out_of_stock_pct": 17.08},
    "comparison": {
        "best_sellers_out_of_stock_pct": 14.34,
        "other_products_out_of_stock_pct": 15.26,
    },
    "change": {"best_sellers_out_of_stock_pts": 15.73, "other_products_out_of_stock_pts": 1.82},
}
REVENUE = {
    "category": "Sofas",
    "comparison_period": "Q4 2024",
    "analysis": "category_summary",
    "current": {"net_revenue": 838616.01},
    "comparison": {"net_revenue": 917292.99},
    "change": {"net_revenue": -78676.98, "net_revenue_pct": -8.58},
}


BOTH = ["Sofas|best_sellers_out_of_stock_pct", "Sofas|other_products_out_of_stock_pct"]


@pytest.mark.parametrize(
    ("answer", "gaps"),
    [
        ("Best-sellers were out 30.1% and other Sofas 17.1% of the time.", BOTH),
        ("Best-sellers 30.1% (14.3% in Q4 2024); other Sofas 17.1% (15.3%).", []),
        ("Best-sellers rose from 14.3% to 30.1%, up 15.7 points vs Q4 2024; others from 15.3% to 17.1%.", []),
        # A change alone does not stand for the figure of the period compared.
        ("Best-sellers 30.1%, up 15.7 points vs Q4 2024; other Sofas 17.1%, up 1.8 points vs LY.", BOTH),
        ("Best-sellers 30.1% against 14.3%; other Sofas 17.1%.", ["Sofas|other_products_out_of_stock_pct"]),
    ],
)  # fmt: skip
def test_stock_gaps(answer, gaps):
    assert comparison_gaps(answer, [STOCK]) == gaps


def test_revenue_needs_last_year_s_figure_too():
    assert comparison_gaps("Net revenue was $838,616.01, down 8.6% from Q4 2024.", [REVENUE]) == [
        "Sofas|net_revenue"
    ]
    assert comparison_gaps("Net revenue was $838,616.01 against $917,292.99.", [REVENUE]) == []


def test_no_comparison_no_gap():
    alone = {**STOCK, "comparison": None, "change": None}
    assert comparison_gaps("Best-sellers were out 30.1% of the time.", [alone]) == []


class Tools:
    async def run(self, queries):
        return [ToolOutcome(STOCK, {"tool": "query_sales", "category": "Sofas",
                                    "period": ["2025-10-01", "2025-12-31"],
                                    "comparison_period": ["2024-10-01", "2024-12-31"]})
                for _ in queries]  # fmt: skip


async def ask(drafts):
    plan = planned(query("2025-10-01", "2025-12-31"))
    provider = Drafts(list(drafts), plans=[plan])
    out = await build_graph(provider, Tools(), catalog=CATALOG).compile().ainvoke({"question": G02})
    return out, provider


@pytest.mark.asyncio
async def test_g02_is_written_again_with_both_periods():
    out, provider = await ask(
        [
            "Best-sellers were out 30.1% and other Sofas 17.1% of the time.",
            "Best-sellers were out 30.1% (14.3% in Q4 2024); other Sofas 17.1% (15.3%).",
        ]
    )
    note = COMPARE_BOTH_NOTE.format(pairs="Q4 2025 with Q4 2024")
    assert provider.calls[0][1]["content"].endswith(note)
    assert len(provider.calls) == 2 and "14.3%" in out["answer"]
    assert out["compare_rewritten"] == 1 and out["compare_left"] == 0


@pytest.mark.asyncio
async def test_still_short_the_answer_stays_and_is_counted():
    short = "Best-sellers were out 30.1% and other Sofas 17.1% of the time."
    out, provider = await ask([short, short])
    assert len(provider.calls) == 2 and "30.1%" in out["answer"]
    assert out["compare_rewritten"] == 1 and out["compare_left"] == 1


def test_a09_needs_q1_2024_margin():
    margin = {
        "category": "Dressers & Chests",
        "comparison_period": "Q1 2024",
        "current": {"gross_margin_pct": 31.47},
        "comparison": {"gross_margin_pct": 30.52},
        "change": {"gross_margin_pts": 0.95},
    }
    gap = ["Dressers & Chests|gross_margin_pct"]
    assert (
        comparison_gaps("GM% was 31.5%, up 1.0 percentage point versus Q1 2024.", [margin]) == gap
    )
    assert comparison_gaps("GM% was 31.5% in Q1 2025 against 30.5% in Q1 2024.", [margin]) == []


# Sofas, January 2025 against January 2024 (GR-12 and H25 turn 2 on 972b334):
# 269 is both the units and the orders of January 2025.
SOFAS_JANUARY = {
    "category": "Sofas",
    "comparison_period": "Jan 2024",
    "analysis": "category_summary",
    "current": {"net_revenue": 298263.26, "units": 269, "orders": 269, "gross_margin_pct": 27.9},
    "comparison": {"net_revenue": 265697.36, "units": 260, "orders": 259, "gross_margin_pct": 29.6},
    "change": {
        "net_revenue": 32565.9,
        "net_revenue_pct": 12.3,
        "units": 9,
        "units_pct": 3.5,
        "orders": 10,
        "gross_margin_pts": -1.7,
    },
}


@pytest.mark.parametrize(
    ("answer", "gaps"),
    [
        ("January 2025 units: 269 vs January 2024 units: 260 → change: +9 units ( +3.5 %).", []),
        ("January 2025: 269 units January 2024: 260 units change: +9 units ( +3.5 % )", []),
        ("Orders: 269 vs 259.", []),
        # No metric that 269 can be has its January 2024 figure.
        ("January 2025 units: 269, change +9 units (+3.5%).", ["Sofas|units", "Sofas|orders"]),
        ("Net revenue was $298,263.26 in January 2025, up 12.3%. Units: 269 vs 260.",
         ["Sofas|net_revenue"]),
    ],
)  # fmt: skip
def test_one_number_for_more_than_one_metric(answer, gaps):
    assert comparison_gaps(answer, [SOFAS_JANUARY]) == gaps
