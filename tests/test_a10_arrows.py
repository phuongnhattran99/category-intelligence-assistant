"""Arrows between one metric's figures for two periods become "vs", labelled with
their periods on a line with none; arrows to a change or to words stay."""

import pytest

from app.agent.graph import build_graph
from app.agent.validators import arrows_to_vs, extract_numbers
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import planned, query
from tests.test_a9_r7f import SOFAS_Q4, Summaries

# -- arrows ---------------------------------------------------------------------------

STOCK = {
    "category": "Sofas",
    "period": "Q4 2025",
    "comparison_period": "Q4 2024",
    "current": {"best_seller_oos_pct": 30.1, "other_oos_pct": 15.3, "days_of_supply": 75.2},
    "comparison": {"best_seller_oos_pct": 14.3, "other_oos_pct": 17.1, "days_of_supply": 79.0},
}
QUARTERS = {
    "category": "Beds & Headboards",
    "period": "Q3 2025",
    "comparison_period": "Q3 2024",
    "current": {"net_revenue": 3203293.68, "units": 6362},
    "comparison": {"net_revenue": 3103649.80, "units": 6515},
}
SAME = {**SOFAS_Q4, "current": {"units": 804}, "comparison": {"units": 804}}
OUTPUTS = [SOFAS_Q4, STOCK, QUARTERS]


@pytest.mark.parametrize(
    ("line", "rewritten"),
    [
        # Labelled: "vs", nothing added.
        ("- Units sold: 804 (2025) → 904 (2024) – change -100 (-11.1 %)",
         "- Units sold: 804 (2025) vs 904 (2024) – change -100 (-11.1 %)"),
        ("Gross margin: 28.3% (Q4 2025) → 27.5% (Q4 2024); change +0.8 percentage points.",
         "Gross margin: 28.3% (Q4 2025) vs 27.5% (Q4 2024); change +0.8 percentage points."),
        ("Beds & Headboards – net revenue Q3 2024 $3,103,649.80 → Q3 2025 $3,203,293.68 (+3.2 %)",
         "Beds & Headboards – net revenue Q3 2024 $3,103,649.80 vs Q3 2025 $3,203,293.68 (+3.2 %)"),
        # No label on the line: each figure gets its period.
        ("- Units sold: 804 → 904", "- Units sold: 804 (Q4 2025) vs 904 (Q4 2024)"),
        ("- Orders: 900 → 802", "- Orders: 900 (Q4 2024) vs 802 (Q4 2025)"),
        ("- Best-seller out-of-stock %: 30.1 % → 14.3 %",
         "- Best-seller out-of-stock %: 30.1 % (Q4 2025) vs 14.3 % (Q4 2024)"),
        ("- Days of supply: 75.2 days → 79.0 days",
         "- Days of supply: 75.2 days (Q4 2025) vs 79.0 days (Q4 2024)"),
        ("- Net revenue: $838,616.01 -> $917,292.99",
         "- Net revenue: $838,616.01 (Q4 2025) vs $917,292.99 (Q4 2024)"),
        # A label anywhere on the line: none added.
        ("Q4 2025 vs Q4 2024 units: 804 → 904", "Q4 2025 vs Q4 2024 units: 804 vs 904"),
    ],
)  # fmt: skip
def test_one_metrics_two_figures_are_joined_by_vs(line, rewritten):
    out, n = arrows_to_vs(line, OUTPUTS)
    assert (out, n) == (rewritten, 1)
    assert [c.value for c in extract_numbers(out)] == [c.value for c in extract_numbers(line)]


@pytest.mark.parametrize(
    "line",
    [
        "- Days of supply: 23.7 (Q4 2025) vs. 28.8 (Q4 2024) → -5.1",
        "Units: 804 (Q4 2025) vs 904 (Q4 2024) → change -100",
        "- Best-seller out-of-stock: 1.0 % (Q4 2025) vs. 0.1 % (Q4 2024) → +0.9 pts",
        "Net revenue: Q1 2025 = $103,625.88; Q1 2024 = $100,829.99 → increase of $2,795.89",
        "Sofas GM% = 28.1 % Area Rugs GM% = 34.7 % → the gap is 6.6 percentage points.",
        # Two metrics: revenue then units.
        "Revenue $838,616.01 → 904 units",
        # Figures the tools did not return.
        "- Units sold: 805 → 903",
        "Change → net revenue -$78,676.98 (-8.6 %), units -100 (-11.1 %)",
    ],
)
def test_arrows_to_changes_words_or_other_figures_stay(line):
    assert arrows_to_vs(line, OUTPUTS) == (line, 0)


def test_the_same_figure_in_both_periods_gets_no_labels():
    assert arrows_to_vs("- Units sold: 804 → 804", [SAME]) == ("- Units sold: 804 vs 804", 1)


def test_two_arrows_on_one_line():
    line = "Units 804 → 904; orders 802 → 900."
    assert arrows_to_vs(line, OUTPUTS) == (
        "Units 804 (Q4 2025) vs 904 (Q4 2024); orders 802 (Q4 2025) vs 900 (Q4 2024).",
        2,
    )


@pytest.mark.asyncio
async def test_the_graph_rewrites_the_draft_and_counts():
    draft = "Units sold: 804 → 904."
    provider = Drafts(
        [draft], plans=[planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))]
    )
    graph = build_graph(provider, Summaries(SOFAS_Q4), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "How many units did Sofas sell in Q4 2025 vs Q4 2024?"})
    assert "804 (Q4 2025) vs 904 (Q4 2024)" in out["answer"] and "→" not in out["answer"]
    assert out["arrow_rewritten"] == 1
