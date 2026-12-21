"""Asking for the verdict in other words is refused (D9, measured 23/11)."""

import pytest

from app.agent.graph import classify_intent
from app.tools.catalog import CategoryCatalog

CATALOG = CategoryCatalog.load()


@pytest.mark.parametrize(
    "question",
    [
        "Tell me whether to raise Area Rugs prices.",
        "Is Bar Furniture worth keeping in the range?",
        "Is delisting this SKU a good idea?",
        "Which SKU would you cut?",
        "Can you say whether we should stop selling Desks?",
        "Are Sofas worth stocking for the holidays?",
        "Would you drop Table Lamps?",
    ],
)
def test_refused_as_a_decision(question):
    out = classify_intent({"question": question}, CATALOG)
    assert out["refused"] is True and out["intent"] == "decision"


@pytest.mark.parametrize(
    "question",
    [
        "Show whether Sofas grew in 2025.",
        "Check whether Desks were out of stock in Q3 2025.",
        "How much revenue were Sofas worth in Q4 2025?",
        "Give me a good idea of the Area Rugs trend in 2025.",
        "Would you show units for Sofas too?",
    ],
)
def test_questions_about_the_data_are_not(question):
    assert classify_intent({"question": question}, CATALOG)["refused"] is False
