"""F9, the hint: CM's wording, the category of the question, a form that is answered,
the split_suggested counter, and a range with no year asked back as a range."""

import json
from pathlib import Path

import pytest

from app.agent.periods import split_range_hint
from app.llm.provider import PlanResponse, ToolCall
from eval.score import period_matches
from tests.test_a8 import Drafts, run

FIGURE = "Revenue was $237,056.29."


def _query(start, end, category="Sofas"):
    return {
        "analysis": "category_summary",
        "categories": [category],
        "period_start": start,
        "period_end": end,
        "compare_to": "none",
    }


def _plan(*queries):
    return PlanResponse([ToolCall("submit_plan", {"queries": list(queries)})])


async def _ask(question, *plans):
    return await run(Drafts([FIGURE] * 6, plans=list(plans)), question)


def test_the_wording():
    assert split_range_hint("month") == (
        "I could not break this down by month. "
        "Try this form: Sofas revenue by month from March to June 2025."
    )
    assert split_range_hint("quarter") == (
        "I could not break this down by quarter. "
        "Try this form: Sofas revenue by quarter from Q1 to Q3 2025."
    )
    assert split_range_hint("half") == (
        "I could not break this down by half-year. "
        "Try this form: Sofas revenue for H1 2025 and H2 2025."
    )
    for unit in ("month", "quarter", "half"):
        assert "Try naming" not in split_range_hint(unit)


@pytest.mark.asyncio
async def test_the_hint_names_the_category_of_the_question_and_is_counted():
    out = await _ask(
        "Desks revenue by month for March and June 2025",
        _plan(_query("2025-03-01", "2025-06-30", "Desks")),
    )
    assert out["answer"] == split_range_hint("month", "Desks")
    assert out["split_suggested"] == 1 and "237" not in out["answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "parts"),
    [
        ("Sofas revenue by month from March to June 2025", 4),
        ("Sofas revenue by quarter from Q1 to Q3 2025", 3),
    ],
)
@pytest.mark.parametrize("window", [None, ("2025-01-01", "2025-12-31")])
async def test_the_forms_in_the_hint_are_split(question, parts, window):
    # Asked word for word: split, whatever window the planner chose, never the hint.
    start, end = window or (
        ("2025-03-01", "2025-06-30") if parts == 4 else ("2025-01-01", "2025-09-30")
    )
    out = await _ask(question, _plan(_query(start, end)))
    assert out["period_split"] == parts and len(out["plan"]) == parts
    assert out["split_suggested"] == 0 and out["answer"].endswith(FIGURE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plans",
    [
        [_plan(_query("2025-01-01", "2025-06-30"), _query("2025-07-01", "2025-12-31"))],
        [
            _plan(_query("2025-01-01", "2025-12-31")),
            _plan(_query("2025-01-01", "2025-06-30"), _query("2025-07-01", "2025-12-31")),
        ],
    ],
)
async def test_the_half_year_form_is_answered_for_both_halves(plans):
    out = await _ask("Sofas revenue for H1 2025 and H2 2025", *plans)
    assert out["split_suggested"] == 0 and out["answer"].endswith(FIGURE)
    period = out["answer"].splitlines()[1]
    assert "H1 2025" in period and "H2 2025" in period


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "asked"),
    [
        ("Sofas units by month from January to April", "for January to April:"),
        ("Sofas revenue by quarter from Q1 to Q3", "for Q1 to Q3:"),
        ("Sofas revenue by quarter between Q1 and Q3", "for Q1 to Q3:"),
        ("Monthly Sofas units, Jan-Apr", "for Jan to Apr:"),
        # Two months named apart stay two.
        ("Sofas revenue by month for March and June", "for March and June:"),
    ],
)
async def test_a_range_with_no_year_is_asked_back_as_a_range(question, asked):
    # Rule (b): no year, the period is asked back, never the planner's year.
    out = await _ask(question, _plan(_query("2025-01-01", "2025-09-30")))
    assert out["plan_kind"] == "clarify" and out["split_suggested"] == 0
    assert out["answer"].startswith(f"Which year do you mean {asked} 2024 or 2025?")


def test_s23_turn_two_takes_q3_2025_as_its_period():
    golden = Path(__file__).resolve().parents[1] / "eval" / "golden" / "week5_synonyms.jsonl"
    items = {json.loads(line)["id"]: json.loads(line) for line in golden.read_text().splitlines()}
    (wanted,) = [p for p in items["S23"]["period"] if p["turn"] == 2]
    assert period_matches("Period: Q3 2025", wanted)
    assert period_matches("Period: Q3 2025 vs Q3 2024", wanted)
    assert not period_matches("Period: Q3 2024", wanted)
    assert not period_matches("Period: Q3 2024 vs Q3 2023", wanted)
    assert not period_matches("Period: Q4 2025 vs Q4 2024", wanted)
