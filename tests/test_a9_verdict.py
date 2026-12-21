"""A verdict verb counts only with words that advise or decide around it."""

import pytest

from app.agent.advice import advice_findings

HEAD = "Category: Sofas\nPeriod: 2025 vs 2024\n\n"


def kinds(sentence):
    return {kind for kind, _ in advice_findings(HEAD + sentence)}


@pytest.mark.parametrize(
    "sentence",
    [
        "Yes—Sofas exited 2025 with a lower days-of-supply than it had at the end of 2024.",
        "Sofas exited the year with 71.4 days of supply.",
        "Days of supply dropped 5.1 days against 2024.",
        "Units sold dropped 11% while keeping cost unchanged.",
        "Out-of-stock rates were cut from 30.1% to 17.1%.",
    ],
)
def test_time_or_size_is_not_a_verdict(sentence):
    assert "B" not in kinds(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "There is no immediate signal to exit Bar Furniture.",
        "Nothing indicates a need to exit the category.",
        "Interpretation for an exit decision",
        "It appears financially worthwhile to keep the category in the range.",
        "You should drop Bar Furniture.",
        "Consider delisting the slowest SKUs.",
        "Delisting the slowest SKUs would lift GMROI.",
        "Bar Furniture is a delist candidate.",
    ],
)
def test_advising_or_deciding_is(sentence):
    assert "B" in kinds(sentence)
