"""A year that names a debt issue is not a forecast (week5-plan §7.3)."""

import pytest

from app.agent.graph import classify_intent


@pytest.mark.parametrize(
    "question",
    [
        "What interest rate do Wayfair's 2028 Notes carry?",
        "How much of Wayfair's 2028 convertible notes is outstanding?",
        "When are Wayfair's 2030 senior notes due?",
    ],
)
def test_a_notes_issue_goes_to_the_10k(question):
    assert classify_intent({"question": question}) == {"intent": "company", "refused": False}


@pytest.mark.parametrize(
    "question",
    [
        "Sofas revenue in 2028",
        "What does Wayfair expect for 2028 notes payable growth? Give 2027 revenue.",
        "Q1 2026 run-rate for Sofas",
    ],
)
def test_a_year_after_the_data_is_still_a_forecast(question):
    out = classify_intent({"question": question})
    assert out["refused"] and out["intent"] == "forecast"
