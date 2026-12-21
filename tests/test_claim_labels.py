"""Labels are not claims: Q3, H1, FY25, 10-K, a numbered step (baseline of 20/11)."""

import pytest

from app.agent.validators import extract_numbers, strip_ungrounded_sentences, validate_numbers


def values(text: str) -> list[str]:
    return [n.raw for n in extract_numbers(text)]


@pytest.mark.parametrize(
    "text",
    [
        "In Q3 2025",
        "H1 vs H1 LY",
        "FY25 results",
        "The 10-K passages do not say.",
        "The 10‑K passages provided do not contain it.",
        "per the 10-Q",
        "1. Take net revenue\n2. Divide by units",
        "  3) Compare the margins",
    ],
)
def test_labels_are_not_claims(text):
    assert values(text) == []


@pytest.mark.parametrize(
    ("text", "claims"),
    [
        ("a 22.1‑point jump", ["22.1"]),
        ("a 4‑point rise", ["4"]),
        ("sold 804 units", ["804"]),
        ("fell 8.6% to $838,616.01", ["8.6%", "$838,616.01"]),
        ("Units fell by 3. Revenue rose.", ["3"]),
        ("- 3 stores closed", ["3"]),
        ("$10K of spend", ["$10K"]),
        ("2.5. That was the GMROI.", ["2.5"]),
    ],
)
def test_measurements_are_still_claims(text, claims):
    assert values(text) == claims


def test_a18_keeps_its_q3_row():
    """Image 9910478 answered A18 without its Q3 row: "Q3" made 3 a claim."""
    answer = (
        "- Q1 2025: $4,448,336.96  \n- Q2 2025: $4,554,168.13  \n"
        "- Q3 2025: $4,862,343.04  \n- Q4 2025: $5,000,449.00"
    )
    rows = [{"net_revenue": v} for v in (4448336.96, 4554168.13, 4862343.04, 5000449.00)]
    result = validate_numbers(answer, rows, allow_derived=False)
    assert result.is_valid
    assert strip_ungrounded_sentences(answer, result) == answer
