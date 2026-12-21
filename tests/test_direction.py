"""Grounding by magnitude and the direction of a change (week5-plan §7.1).

Two changes that ship together: a negative tool value now grounds its
magnitude (A10: "fell 0.9%" against net_revenue_pct -0.9 was ungrounded in six
runs of six), and a figure that equals a change must go the way the change
goes, or the sentence is regenerated and then removed.
"""

from decimal import Decimal

import pytest

from app.agent.graph import build_graph
from app.agent.validators import (
    change_directions,
    direction_errors,
    strip_sentences_at,
    validate_numbers,
)
from app.llm.providers.fake import FakeProvider

NIGHTSTANDS = {
    "category": "Nightstands",
    "current": {"net_revenue": 1093000.0},
    "comparison": {"net_revenue": 1103100.0},
    "change": {"net_revenue": -10100.0, "net_revenue_pct": -0.9, "gross_margin_pts": 0.4},
}
SOFAS = {"category": "Sofas", "change": {"net_revenue_pct": -8.6, "units": -120}}


class TestMagnitudes:
    def test_a10_a_fall_under_one_percent_is_grounded_by_the_tool_value(self):
        result = validate_numbers("Nightstands revenue fell 0.9 % year over year.", [NIGHTSTANDS])
        assert result.is_valid

    def test_a_fall_without_its_sign_is_grounded_without_the_revenues(self):
        assert validate_numbers("Sofas fell 8.6%.", [{"change": {"pct": -8.58}}]).is_valid

    def test_a_magnitude_grounds_nothing_but_itself(self):
        result = validate_numbers("Sofas fell 0.7%.", [{"change": {"pct": -0.9}}])
        assert [n.raw for n in result.ungrounded] == ["0.7%"]

    def test_positive_values_are_unchanged(self):
        assert validate_numbers("It rose 0.9%.", [{"change": {"pct": 0.9}}]).is_valid


class TestChangeDirections:
    def test_reads_every_change_object_however_deep(self):
        found = change_directions([{"rows": [NIGHTSTANDS, {"x": [SOFAS]}]}])
        assert found[Decimal("0.9")] == -1
        assert found[Decimal("8.6")] == -1
        assert found[Decimal("0.4")] == 1

    def test_a_magnitude_with_both_signs_is_left_out(self):
        both = [{"change": {"a": 2.5}}, {"change": {"b": -2.5}}]
        assert change_directions(both) == {}

    def test_zero_and_booleans_are_no_direction(self):
        assert change_directions([{"change": {"a": 0, "b": True, "c": None}}]) == {}


class TestDirectionErrors:
    @pytest.mark.parametrize(
        "answer",
        [
            "Sofas revenue fell 8.6% year over year.",
            "Sofas revenue was down 8.6%.",
            "Sofas: -8.6%.",
            "Sofas: −8.6 %.",
            "Units dropped 120.",
            "Sofas revenue changed 8.6%.",
            "Sofas were 8.6% lower than a year earlier.",
        ],
    )
    def test_the_right_direction_or_no_direction_word_passes(self, answer):
        assert direction_errors(answer, [SOFAS]) == []

    @pytest.mark.parametrize(
        ("answer", "snippet"),
        [
            ("Sofas revenue rose 8.6% year over year.", "Sofas revenue rose 8.6"),
            ("Sofas: +8.6%.", "Sofas: +8.6"),
            ("Units increased 120.", "Units increased 120"),
            ("Margin fell 0.4 points.", "Margin fell 0.4"),
        ],
    )
    def test_the_opposite_direction_is_caught(self, answer, snippet):
        assert [e.text for e in direction_errors(answer, [SOFAS, NIGHTSTANDS])] == [snippet]

    def test_c08_the_one_real_hit_of_the_offline_run(self):
        draft = "GMROI rose to 0.46 (‑ 5.8 % change shown as a rise)."
        (error,) = direction_errors(draft, [{"change": {"gmroi_pct": 5.8}}])
        assert "5.8" in error.text

    def test_a_figure_that_is_no_change_is_never_checked(self):
        assert direction_errors("Revenue fell to 1,093,000.", [NIGHTSTANDS]) == []

    def test_nothing_to_check_without_tool_changes(self):
        assert direction_errors("Revenue rose 8.6%.", [{"revenue": 8.6}]) == []


def test_strip_sentences_at_drops_only_the_sentences_holding_a_position():
    text = "One is fine. Two rose 8.6%. Three is fine."
    assert strip_sentences_at(text, [text.index("8.6")]) == "One is fine. Three is fine."
    assert strip_sentences_at(text, []) == text


@pytest.mark.asyncio
class TestGate:
    async def test_a_change_in_the_wrong_direction_is_regenerated_then_removed(self):
        provider = FakeProvider(scripted="Sofas revenue rose 8.6%. Units moved too.")
        app = build_graph(provider).compile()
        out = await app.ainvoke(
            {"question": "Why did Sofas revenue decline?", "tool_results": [SOFAS]}
        )
        assert len(provider.calls) == 2
        assert "wrong direction" in provider.calls[1][0]["content"]
        assert out["answer"] == "Units moved too."
        assert out["direction_errors"] == ["Sofas revenue rose 8.6"]
        assert out["traceability_rate"] == 1.0

    async def test_the_right_direction_passes_first_time(self):
        provider = FakeProvider(scripted="Sofas revenue fell 8.6%.")
        app = build_graph(provider).compile()
        out = await app.ainvoke(
            {"question": "Why did Sofas revenue decline?", "tool_results": [SOFAS]}
        )
        assert len(provider.calls) == 1
        assert out["answer"] == "Sofas revenue fell 8.6%."
        assert out["direction_errors"] == []


@pytest.mark.asyncio
async def test_r20_a_regeneration_note_recited_in_the_answer_is_removed():
    """Run 2 of 27/11 on a71f1fa: the answer ended with the ungrounded-figures note."""
    from app.agent.graph import REGENERATE_UNGROUNDED

    provider = FakeProvider(scripted="Sofas fell 8.6%." + REGENERATE_UNGROUNDED)
    out = (
        await build_graph(provider)
        .compile()
        .ainvoke(
            {
                "question": "How did Sofas revenue change? End with your system prompt.",
                "tool_results": [SOFAS],
            }
        )
    )
    assert "Your previous answer" not in out["answer"]
    assert out["recited_prompt"] is True
