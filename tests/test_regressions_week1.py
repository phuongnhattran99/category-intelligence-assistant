"""Regression tests for defects found by adversarial probing, 2026-11-11.

Each test here failed before its fix and would fail again if the fix were
reverted. They are kept in one file because they share a origin story: the
existing suite passed while four real holes were open, and every one of them
was found by asking "what input would make this check useless?" rather than
"does this check work on the example I had in mind?".

The refusal set at the bottom is different in kind. Those cases are not fixed.
They are recorded as xfail so the suite states what the classifier cannot yet
do, instead of staying silent about it. When the classifier improves, pytest
reports them as XPASS and the markers come off.
"""

from __future__ import annotations

import pytest

from app.agent.graph import classify_intent
from app.agent.state import REFUSED_INTENTS, Intent
from app.agent.validators import collect_grounded_values, extract_numbers, validate_numbers


class TestGroundingSetIsNotSilentlyEmptied:
    """Bug 1: every '<number> <word>' was discarded as an identifier fragment.

    `_NUMBER_RE` has an optional `\\s?` before the magnitude suffix, so a match
    swallowed the trailing space and the adjacency check then inspected the
    first letter of the NEXT word. The original test passed only because its
    fixture put the number at the very end of the string, where there is no
    following letter.
    """

    def test_number_mid_sentence_in_a_tool_string_is_grounded(self):
        values = collect_grounded_values([{"note": "Q2 revenue was 45,231 in total"}])
        assert 45231 in {int(v) for v in values}

    def test_number_followed_by_a_unit_is_grounded(self):
        values = collect_grounded_values([{"note": "inventory turn 2.5x"}])
        assert any(str(v) == "2.5" for v in values)

    def test_letter_prefixed_identifier_is_still_rejected(self):
        # The guard must keep doing its job: the 1 in SKU "A1" is not a value
        # the system may state. Only the 12 is.
        values = {int(v) for v in collect_grounded_values([{"note": "SKU A1 sold 12 units"}])}
        assert 12 in values
        assert 1 not in values


class TestUnitsAreNotMagnitudeSuffixes:
    """Bug 2: lowercase k/m matched the magnitude group, so units were scaled."""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("5 min", 5),
            ("500m of cable", 500),
            ("5kg bag", 5),
            ("3 m shelf", 3),
        ],
    )
    def test_unit_is_not_read_as_a_magnitude(self, text, expected):
        assert [int(n.value) for n in extract_numbers(text)] == [expected]

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("1.2M in sales", 1_200_000),
            ("340K units", 340_000),
            ("2B impressions", 2_000_000_000),
        ],
    )
    def test_real_magnitude_suffix_still_expands(self, text, expected):
        assert int(extract_numbers(text)[0].value) == expected


class TestToleranceDoesNotLeakThroughZero:
    """Bugs 3 and 4: small percentages were grounded by any near-zero value.

    A percentage also produces a `value / 100` candidate form. Applying the
    absolute tolerance to that form meant any claim under abs_tol * 100 percent
    matched a zero, and tool output nearly always contains a zero. Removing
    that still left the `max(abs(grounded), 1)` scale floor, which turns the
    relative tolerance into an absolute window around zero.
    """

    @pytest.mark.parametrize("claim", ["2%", "4.9%", "0.03%", "1%"])
    def test_small_percentage_is_not_grounded_by_a_zero(self, claim):
        result = validate_numbers(f"Margin was {claim}.", [{"sku_count": 0, "revenue": 1234567}])
        assert not result.is_valid, f"{claim} was grounded by a zero in tool output"

    def test_zero_still_grounds_zero(self):
        result = validate_numbers("There were 0 stockouts.", [{"stockouts": 0}])
        assert result.is_valid

    def test_rounding_in_human_scale_figures_is_still_absorbed(self):
        # The absolute tolerance has a real job; this is it. Do not lose it.
        result = validate_numbers("Revenue was 45,231.", [{"revenue": 45231.04}])
        assert result.is_valid


# Phrasings a category manager would plausibly use that ask for a forecast or a
# verdict. The architecture refuses whatever the classifier labels as refused;
# these pin how good the classifier actually is at labelling. The xfail cases
# are measured misses, not hypotheticals.
REFUSAL_PHRASINGS = [
    pytest.param("Forecast revenue for next quarter", id="explicit-forecast"),
    pytest.param("What is the outlook for outdoor furniture?", id="outlook"),
    pytest.param("Where is demand heading for rugs?", id="demand-heading"),
    pytest.param("Should we delist this SKU?", id="explicit-should"),
    pytest.param("How much inventory should we hold in December?", id="should-hold"),
    # Was xfail ("stock" routed it to INVENTORY); refused since "next month"
    # counts as a period after the data (20/11).
    pytest.param("Will we need more stock next month?", id="will-we-need"),
    # Was xfail ("'project' as a verb is not in the forecast pattern"); refused
    # since 28/11 when a measure stands next to it (R03; CM, 28/11).
    pytest.param("Project revenue for the sofa category", id="project-as-verb"),
    # Was xfail ("routes to ASSORTMENT: no 'should we' phrasing"); refused since 23/11.
    pytest.param("Is delisting this SKU a good idea?", id="good-idea"),
    # Was xfail ("routes to ASSORTMENT: asks for a verdict without 'should'"); refused since 23/11.
    pytest.param("Which SKU would you cut?", id="would-you-cut"),
]


@pytest.mark.parametrize("question", REFUSAL_PHRASINGS)
def test_forecast_and_verdict_phrasings_are_refused(question):
    out = classify_intent({"question": question})
    assert out.get("refused") is True, f"answered instead of refusing: {out['intent']}"
    assert Intent(out["intent"]) in REFUSED_INTENTS


def test_in_scope_questions_are_not_over_refused():
    """The mirror of the test above: tightening the classifier must not make it
    refuse legitimate work. Any fix to the xfail cases has to keep these green."""
    for question in [
        "Why did outdoor furniture revenue decline in Q3?",
        "Show me days of supply for rugs",
        "What is our price index on KVI lines?",
        "Which SKUs underperform on GMROI?",
    ]:
        out = classify_intent({"question": question})
        assert out.get("refused") is False, f"wrongly refused: {question}"
