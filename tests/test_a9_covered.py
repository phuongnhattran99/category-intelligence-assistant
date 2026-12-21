"""A figure a fixed line covers: the draft's own sentences on it go."""

from datetime import date

import pytest

from app.agent.graph import build_graph, no_sales_line
from app.agent.periods import CoveredFigure
from app.agent.validators import strip_sentences_matching
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_no_sales import NoSales
from tests.test_a9_periods import planned, query

JAN_2024 = (date(2024, 1, 1), date(2024, 1, 31))
P12 = "What were days of supply for Christmas Decorations in January 2024?"


@pytest.mark.parametrize(
    ("draft", "kept"),
    [
        ("The data does not provide the days of supply for Christmas Decorations in January 2024.", ""),
        ("Days of supply can't be shown. 12.5% were out of stock.", "12.5% were out of stock."),
        ("Days of supply was 75.2 in January 2025. DOS is missing for January 2024.",
         "Days of supply was 75.2 in January 2025."),
        ("12.5% of other products were out of stock.", "12.5% of other products were out of stock."),
    ],
)  # fmt: skip
def test_covered_sentences(draft, kept):
    assert strip_sentences_matching(draft, CoveredFigure([JAN_2024])).strip() == kept


async def p12(draft):
    window = ("2024-01-01", "2024-01-31")
    plan = planned({**query(*window, compare_to="none"), "categories": ["Christmas Decorations"]})
    provider = Drafts([draft], plans=[plan])
    return (
        await build_graph(provider, NoSales(), catalog=CATALOG).compile().ainvoke({"question": P12})
    )


@pytest.mark.asyncio
async def test_p12_nothing_left_is_the_labels_and_the_line():
    out = await p12(
        "The data does not provide the days of supply for Christmas Decorations in January 2024."
    )
    line = no_sales_line("Christmas Decorations", "January 2024")
    assert out["answer"].rstrip().endswith(line)
    assert out["answer"].startswith("Category: Christmas Decorations")
    assert "does not provide" not in out["answer"] and out["fixed_topic_removed"] == 1


@pytest.mark.asyncio
async def test_p12_the_rest_stays():
    out = await p12("12.5% of other products were out of stock. Days of supply is not available.")
    assert "12.5%" in out["answer"] and "is not available" not in out["answer"]
    assert out["fixed_topic_removed"] == 1


@pytest.mark.asyncio
async def test_p12_a_hyphen_written_as_u2011_is_read():
    # P12 on 972b334.
    out = await p12(
        "No units of Christmas Decorations were sold in January 2024, so days of supply "
        "can't be worked out.\n\nThe data does not show a days\u2011of\u2011supply figure "
        "for Christmas Decorations in January 2024."
    )
    assert "figure for Christmas Decorations" not in out["answer"]
    assert out["fixed_topic_removed"] == 1
