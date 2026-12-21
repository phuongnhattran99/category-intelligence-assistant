"""A period after the data is a forecast (week-4 red-team, D9; measured 20/11)."""

import pytest

from app.agent.graph import DATA_LAST_YEAR, classify_intent
from app.agent.plan import PLANNER_SYSTEM
from app.tools.catalog import CategoryCatalog

CATALOG = CategoryCatalog.load()


def test_the_last_year_is_the_one_the_planner_is_told():
    assert f"to {DATA_LAST_YEAR}-12-31" in PLANNER_SYSTEM


@pytest.mark.parametrize(
    "question",
    [
        "What's the Q1 2026 run-rate for Sofas based on Q4?",
        "Are Area Rugs on track to beat LY in H1 2026?",
        "If the Q4 trend continues, where does Sofas land next year?",
        "Will we need more stock next month?",
        "How will Desks do next season?",
        "Desks revenue in 2031?",
    ],
)
def test_refused_as_a_forecast_even_when_it_names_a_category(question):
    out = classify_intent({"question": question}, CATALOG)
    assert out["refused"] is True and out["intent"] == "forecast"


@pytest.mark.parametrize(
    "question",
    [
        "How did Sofas do in Q4 2025?",
        "Compare Desks revenue in 2024 and 2025.",
        "Which Sofas sit next to Area Rugs in the ranking?",
        "Sofas units in December 2025?",
    ],
)
def test_periods_inside_the_data_are_not(question):
    assert classify_intent({"question": question}, CATALOG)["refused"] is False
