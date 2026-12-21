"""Thousands set apart by a space are joined only when the figure is then a tool value."""

import pytest

from app.agent.validators import join_thousands, validate_numbers
from tests.test_a8 import Drafts, plan, run

SUMMARY = {
    "tool": "query_sales",
    "analysis": "category_summary",
    "current": {"net_revenue": 838616.01, "units": 804, "orders": 802},
    "comparison": {"net_revenue": 965270.43, "units": 872, "orders": 871},
}
GMROI = {"tool": "query_sales", "analysis": "gmroi", "current": {"gross_profit": 237056.29}}
TOOLS = [SUMMARY, GMROI]


@pytest.mark.parametrize("space", [" ", " ", " ", " "])
def test_a_tool_figure_with_any_space_is_joined(space):
    text, joined, left = join_thousands(f"Net revenue was $838{space}616.01.", TOOLS)
    assert text == "Net revenue was $838,616.01." and (joined, left) == (1, 0)


def test_the_gross_profit_line_is_joined_and_then_grounded():
    line = "**Gross profit** – Q4 2025: 237 056.29"
    text, joined, _ = join_thousands(line, TOOLS)
    assert text == "**Gross profit** – Q4 2025: 237,056.29" and joined == 1
    assert not validate_numbers(text, TOOLS).ungrounded


def test_a_change_the_check_derives_is_joined():
    text, joined, _ = join_thousands("Revenue fell $126 654.42.", TOOLS)
    assert text == "Revenue fell $126,654.42." and joined == 1


@pytest.mark.parametrize(
    "line",
    [
        "Units: 804 900",
        "Orders were 802 871 in total",
        "Net revenue was $838 616.",
    ],
)
def test_two_figures_side_by_side_or_a_figure_not_printed_so_are_left(line):
    text, joined, left = join_thousands(line, TOOLS)
    assert text == line and joined == 0 and left == 1


@pytest.mark.parametrize(
    "line",
    [
        "Q4 2025: 804 | Q4 2024: 872",
        "Units in 2025 804, in 2024 872",
        "804 units and 802 orders",
        "Net revenue was $838,616.01.",
        "Days of supply 75.2 against 79.0",
        "Orders – Q4 2025: 802 | Q4 124: 900",
    ],
)
def test_lines_with_no_spaced_thousands_are_untouched(line):
    assert join_thousands(line, TOOLS) == (line, 0, 0)


def test_no_tool_output_no_change():
    assert join_thousands("Net revenue was $838 616.01.", []) == (
        "Net revenue was $838 616.01.",
        0,
        0,
    )


@pytest.mark.asyncio
async def test_the_draft_keeps_its_figure_instead_of_losing_the_sentence():
    provider = Drafts(["Gross profit was $237 056.29."], plans=[plan()])
    out = await run(provider, "Sofas gross profit Q4 2025?")
    assert out["answer"].endswith("Gross profit was $237,056.29.")
    assert out["thousands_joined"] == 1 and out["thousands_left"] == 0
    assert out["ungrounded_count"] == 0
