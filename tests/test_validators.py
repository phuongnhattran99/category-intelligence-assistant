"""Tests for numeric traceability.

These tests encode the product guarantee, so a failure here means the system is
free to invent figures. Treat them as a contract, not as coverage.
"""

from decimal import Decimal

import pytest

from app.agent.validators import (
    collect_grounded_values,
    extract_numbers,
    strip_ungrounded_sentences,
    validate_numbers,
)


class TestExtraction:
    def test_plain_integer(self):
        assert [n.value for n in extract_numbers("units 45231")] == [Decimal(45231)]

    def test_thousands_separator(self):
        assert [n.value for n in extract_numbers("revenue 1,234,567")] == [Decimal(1234567)]

    def test_currency_and_decimals(self):
        nums = extract_numbers("gross margin $1,234.56")
        assert nums[0].value == Decimal("1234.56")

    def test_percent_flagged(self):
        nums = extract_numbers("down 8.2%")
        assert nums[0].value == Decimal("8.2")
        assert nums[0].is_percent is True

    def test_magnitude_suffix_expanded(self):
        assert extract_numbers("1.2M in sales")[0].value == Decimal("1200000")
        assert extract_numbers("340K units")[0].value == Decimal("340000")

    def test_citation_markers_skipped(self):
        # [1] is structure, not a claim. Only the 8.2 is a measurement.
        nums = extract_numbers("Revenue fell 8.2% [1].")
        assert [n.value for n in nums] == [Decimal("8.2")]

    def test_bare_years_skipped(self):
        assert extract_numbers("In 2026 and FY2025 the category grew") == []

    def test_year_like_measurement_still_caught(self):
        # 2,026 with a separator is a quantity, not a year label.
        assert [n.value for n in extract_numbers("2,026 units")] == [Decimal(2026)]


class TestGroundedCollection:
    def test_walks_nested_payload(self):
        payload = [{"rows": [{"revenue": 1000, "sku": "A1"}, {"revenue": 2500.5}]}]
        assert collect_grounded_values(payload) == {Decimal("1000"), Decimal("2500.5")}

    def test_booleans_are_not_numbers(self):
        assert collect_grounded_values([{"truncated": True, "n": 5}]) == {Decimal(5)}

    def test_numbers_inside_strings_count(self):
        values = collect_grounded_values([{"label": "Q2 revenue was 45,231"}])
        assert Decimal(45231) in values


class TestValidation:
    def test_exact_match_is_grounded(self):
        r = validate_numbers("Revenue was 45231.", [{"revenue": 45231}])
        assert r.is_valid
        assert r.traceability_rate == 1.0

    def test_fabricated_number_is_caught(self):
        r = validate_numbers("Revenue was 99999.", [{"revenue": 45231}])
        assert not r.is_valid
        assert r.ungrounded[0].value == Decimal(99999)

    def test_rounding_within_tolerance(self):
        r = validate_numbers("Margin was 8.2%.", [{"margin_pct": 8.23}])
        assert r.is_valid

    def test_ratio_surfaced_as_percent(self):
        # Tool returns 0.082; prose says 8.2%. Both describe the same fact.
        r = validate_numbers("Margin was 8.2%.", [{"margin": 0.082}])
        assert r.is_valid

    def test_percent_scaling_not_applied_to_plain_numbers(self):
        # Without the percent sign, 820 must not be accepted because 8.2 exists.
        r = validate_numbers("We sold 820 units.", [{"x": 8.2}], allow_derived=False)
        assert not r.is_valid

    def test_derived_percent_change_allowed(self):
        # 1100 vs 1000 is a 10% increase; the model may state it directly.
        r = validate_numbers(
            "Revenue rose 10.0% quarter over quarter.",
            [{"q1": 1000, "q2": 1100}],
        )
        assert r.is_valid

    def test_derived_difference_allowed(self):
        r = validate_numbers("That is a gap of 100.", [{"a": 1000, "b": 1100}])
        assert r.is_valid

    def test_derived_can_be_disabled(self):
        r = validate_numbers("Revenue rose 10.0%.", [{"q1": 1000, "q2": 1100}], allow_derived=False)
        assert not r.is_valid

    def test_numbers_from_the_question_are_not_fabrications(self):
        r = validate_numbers(
            "Here are the top 20 SKUs.",
            [{"rows": []}],
            question="Show me the top 20 SKUs by GMROI",
        )
        assert r.is_valid

    def test_answer_without_numbers_is_vacuously_valid(self):
        r = validate_numbers("No data is available for that category.", [])
        assert r.is_valid
        assert r.checked_count == 0

    def test_mixed_answer_reports_partial_rate(self):
        r = validate_numbers(
            "Revenue was 1000 and margin was 7777.", [{"revenue": 1000}], allow_derived=False
        )
        assert r.traceability_rate == 0.5
        assert r.checked_count == 2


class TestRepair:
    def test_removes_only_the_offending_sentence(self):
        answer = "Revenue was 1000. Margin was 7777. Units held steady."
        r = validate_numbers(answer, [{"revenue": 1000}], allow_derived=False)
        repaired = strip_ungrounded_sentences(answer, r)
        assert "7777" not in repaired
        assert "Revenue was 1000." in repaired
        assert "Units held steady." in repaired

    def test_valid_answer_is_returned_unchanged(self):
        answer = "Revenue was 1000."
        r = validate_numbers(answer, [{"revenue": 1000}])
        assert strip_ungrounded_sentences(answer, r) == answer


@pytest.mark.parametrize(
    "answer,tool_value,expected_valid",
    [
        ("$1,234.56 in margin", 1234.56, True),
        ("1.2M in revenue", 1_200_000, True),
        ("1.2M in revenue", 1_200, False),
        ("down 8%", 8, True),
        ("down 8%", 0.08, True),
    ],
)
def test_formats_round_trip(answer, tool_value, expected_valid):
    r = validate_numbers(answer, [{"v": tool_value}], allow_derived=False)
    assert r.is_valid is expected_valid
