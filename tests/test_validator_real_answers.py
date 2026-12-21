"""Two validator defects found by the first answer shaped like a real one (17/11).

1. A percentage *fall* was never grounded. Claims are read without a sign, but
   the derived percent changes kept theirs, so "fell 8.6%" (and even "-8.6%")
   matched nothing: -8.58 is not 8.6. The milestone's first answer is a fall.
2. The last-resort repair split sentences on every full stop, including the
   one inside "8.6%". Removing the "sentence" that held the bad figure left
   "6% to $838,616.01 ..." - a new, corrupt figure shipped to the reader.

Figures are the milestone's, from Athena (16/11).
"""

import pytest

from app.agent.graph import build_graph
from app.agent.validators import strip_ungrounded_sentences, validate_numbers
from app.llm.providers.fake import FakeProvider

TOOL_RESULTS = [
    {
        "category": "Sofas",
        "period": "2025-10-01..2025-12-31",
        "net_revenue": 838616.01,
        "units": 804,
    },
    {
        "category": "Sofas",
        "period": "2024-10-01..2024-12-31",
        "net_revenue": 917292.99,
        "units": 904,
    },
]
QUESTION = "How did Sofas net revenue in Q4 2025 compare with Q4 2024?"


def check(text):
    return validate_numbers(text, TOOL_RESULTS, question=QUESTION)


class TestPercentChange:
    @pytest.mark.parametrize(
        "text",
        [
            "Sofas net revenue fell 8.6% to $838,616.01.",
            "Sofas net revenue changed by -8.6%.",
            "Sofas net revenue was down 8.58% year on year.",
        ],
    )
    def test_a_stated_fall_is_grounded(self, text):
        assert check(text).is_valid

    def test_a_rise_is_still_grounded(self):
        # 838,616.01 -> 917,292.99 is +9.38%: unchanged by the fix.
        assert check("Q4 2024 was 9.4% above Q4 2025.").is_valid

    # Not 12.5% or 3%: those are derivable here (units +12.4%; 4 - 1 from "Q4"
    # and "01"), which says more about how permissive derivation is than about
    # this fix.
    @pytest.mark.parametrize("text", ["Sofas net revenue fell 47.3%.", "Units fell 27.7%."])
    def test_a_percentage_from_nowhere_is_still_caught(self, text):
        assert not check(text).is_valid


class TestStripDoesNotCutNumbers:
    def test_removes_the_whole_sentence_around_a_decimal(self):
        answer = (
            "Sofas net revenue fell 47.3% to $838,616.01 in Q4 2025. Units fell from 904 to 804."
        )
        repaired = strip_ungrounded_sentences(answer, check(answer))
        assert repaired == "Units fell from 904 to 804."

    def test_keeps_paragraph_breaks(self):
        answer = "Units were 904.\n\nRevenue was $99,999.50.\n\nUnits are now 804."
        repaired = strip_ungrounded_sentences(answer, check(answer))
        assert repaired == "Units were 904.\n\nUnits are now 804."

    @pytest.mark.parametrize(
        "answer",
        [
            "Revenue fell 47.3% to $838,616.01. Units fell 27.7% to 804.",
            "Revenue was $1.2M in Q4 2025 (e.g. 7.5% of the total). Units were 804.",
            "Sofas fell 8.6%. Rugs rose 41.75%! Units: 904 -> 804.",
        ],
    )
    def test_whatever_is_left_passes_the_gate(self, answer):
        # The property that matters: the repair never adds a figure of its own.
        repaired = strip_ungrounded_sentences(answer, check(answer))
        assert check(repaired).is_valid


@pytest.mark.asyncio
async def test_the_milestone_answer_passes_first_time():
    provider = FakeProvider(
        scripted="Sofas net revenue fell 8.6% to $838,616.01 in Q4 2025, from $917,292.99 in Q4 2024."
    )
    out = (
        await build_graph(provider)
        .compile()
        .ainvoke({"question": QUESTION, "tool_results": TOOL_RESULTS})
    )
    assert out["traceability_rate"] == 1.0
    assert len(provider.calls) == 1
    assert out["answer"].startswith("Sofas net revenue fell 8.6%")


class TestStripByLines:
    """Baseline of 20/11: bullets and tables have no full stops."""

    def test_one_bad_row_drops_one_row(self):
        answer = "- First: $4,448,336.96\n- Second: $4,554,168.13\n- Total: $99,999.50"
        grounded = [{"q1": 4448336.96, "q2": 4554168.13}]
        result = validate_numbers(answer, grounded, allow_derived=False)
        assert strip_ungrounded_sentences(answer, result) == (
            "- First: $4,448,336.96\n- Second: $4,554,168.13"
        )

    def test_a_middle_row_takes_only_its_own_line_break(self):
        answer = "| a | $1.00 |\n| b | $99,999.50 |\n| c | $3.00 |"
        result = validate_numbers(answer, [{"a": 1.0, "c": 3.0}], allow_derived=False)
        assert strip_ungrounded_sentences(answer, result) == "| a | $1.00 |\n| c | $3.00 |"

    def test_vs_does_not_end_a_sentence(self):
        answer = (
            "**Beds - this year vs. last year**\n- This year: $2,951,569.11\n- Last: $99,999.50"
        )
        result = validate_numbers(answer, [{"q1": 2951569.11}], allow_derived=False)
        assert strip_ungrounded_sentences(answer, result) == (
            "**Beds - this year vs. last year**\n- This year: $2,951,569.11"
        )
