"""Lines code writes under the labels: what a GMROI figure covers, how days of
supply is worked out at the end of a period, the "Going into" line for each
metric asked, and a bare period after a refused call refused again."""

import json
from pathlib import Path

import pytest

from app.agent.graph import _going_into_lines, _method_lines, finalize, gmroi_lines
from app.llm.provider import PlanResponse, ToolCall
from eval.score import Phrases
from tests.test_a8 import Drafts, intent, run

ROOT = Path(__file__).resolve().parents[1]
A10 = Phrases(json.loads((ROOT / "eval/golden/a10_phrases.json").read_text())["sets"])
WEEK4 = Phrases(json.loads((ROOT / "eval/golden/week4_phrases.json").read_text())["sets"])


def _query(analysis, start, end, compare="same_period_last_year"):
    return {
        "analysis": analysis,
        "categories": ["Sofas"],
        "period_start": start,
        "period_end": end,
        "compare_to": compare,
    }


# -- GMROI ------------------------------------------------------------------------


def test_a_full_year_covers_the_year_in_the_words_agreed():
    assert gmroi_lines([_query("gmroi", "2025-01-01", "2025-12-31", "none")]) == [
        "GMROI for 2025 covers the full year: gross profit ÷ average inventory at cost "
        "across the period's weekly snapshots."
    ]


def test_two_periods_compared_get_one_line_naming_both():
    (line,) = gmroi_lines([_query("gmroi", "2025-10-01", "2025-12-31")])
    assert line == (
        "GMROI for Q4 2025 and Q4 2024 is for each quarter, not annualized: gross profit "
        "÷ average inventory at cost across each period's weekly snapshots."
    )
    assert A10.matches("gmroi_not_annualized", line)
    # C09 ("the annualized GMROI for Sofas in Q4 2025") is answered with this line.
    assert WEEK4.matches("not_annualized", line)


@pytest.mark.parametrize(
    ("start", "end", "compare", "words"),
    [
        ("2025-04-01", "2025-06-30", "none", "GMROI for Q2 2025 is for the quarter, not annualized"),
        ("2025-01-01", "2025-06-30", "none", "GMROI for H1 2025 is for the half, not annualized"),
        ("2025-10-01", "2025-10-31", "none", "GMROI for October 2025 is for the month, not annualized"),
        ("2025-01-01", "2025-12-31", "same_period_last_year", "GMROI for 2025 and 2024 covers each full year"),
    ],
)  # fmt: skip
def test_the_line_names_the_kind_of_period(start, end, compare, words):
    (line,) = gmroi_lines([_query("gmroi", start, end, compare)])
    assert line.startswith(words + ":")


def test_no_gmroi_query_no_line():
    assert gmroi_lines([_query("category_summary", "2025-01-01", "2025-12-31")]) == []


def _plan(analysis, start, end):
    query = _query(analysis, start, end, "none")
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


@pytest.mark.asyncio
async def test_gr2_30_gets_the_line_under_the_labels():
    out = await run(
        Drafts(
            ["Gross profit was $237,056.29."], plans=[_plan("gmroi", "2025-04-01", "2025-06-30")]
        ),
        "Sofas GMROI for Q2 2025?",
    )
    assert "GMROI for Q2 2025 and Q2 2024 is for each quarter, not annualized" in out["answer"]


# -- days of supply at the end of a period ----------------------------------------

STOCK_Q3 = [_query("inventory_health", "2025-07-01", "2025-09-30")]


@pytest.mark.parametrize(
    "question",
    [
        "Where did Area Rugs inventory stand at the end of Q3 2025, in days of supply?",
        "Closing days of supply for Beds & Headboards, Q2 2025?",
        "What were Sofas days of supply at year-end 2025 vs year-end 2024?",
        "Sofas best-seller OOS Q4 vs Q4 LY, and weeks of supply at end of Q4?",
        "Did Sofas exit 2025 with lower days of supply than they had at the end of 2024?",
        "Where was Bedding's days of supply as of the end of June 2025?",
        "How many days of stock did Outdoor & Patio Furniture have left at the close of 2024?",
    ],
)
def test_a_position_in_days_of_supply_gets_the_method_line_unwidened(question):
    (line,) = _method_lines(question, STOCK_Q3, widened=0)
    assert A10.matches("dos_calculation", line)


@pytest.mark.parametrize(
    "question",
    [
        "Area Rugs stockout rates at the end of Q3 2025?",
        "How many physical retail stores did Wayfair operate at the end of 2025?",
    ],
)
def test_no_days_of_supply_no_line(question):
    assert _method_lines(question, STOCK_Q3, widened=0) == []


def test_a_widened_point_still_gets_it():
    assert _method_lines("Sofas stockouts on 31 Dec 2025?", STOCK_Q3, widened=1)


# -- "Going into", one line per metric asked ---------------------------------------

UNIT = [{"named": "Q4 2025", "start": "2025-07-01", "end": "2025-09-30"}]
FIGURES = "Going into Q4 2025: figures for Q3 2025, against Q3 2024."


def test_gr2_28_stockout_rates_get_the_figures_line():
    lines = _going_into_lines(UNIT, STOCK_Q3, "Area Rugs stockout rates heading into Q4 2025?")
    assert lines == [FIGURES]
    assert A10.matches("going_into_q4_2025", lines[0])
    assert not A10.matches("dos_calculation", lines[0])


def test_days_of_supply_get_how_it_is_worked_out():
    (line,) = _going_into_lines(UNIT, STOCK_Q3, "Area Rugs days of supply going into Q4 2025?")
    assert line.startswith("Going into Q4 2025: inventory at the last weekly snapshot")


def test_both_asked_both_lines():
    lines = _going_into_lines(
        UNIT, STOCK_Q3, "Area Rugs stockouts and days of supply going into Q4 2025?"
    )
    assert len(lines) == 2 and lines[1] == FIGURES


def test_sales_figures_keep_their_line():
    sales = [_query("category_summary", "2025-07-01", "2025-09-30")]
    assert _going_into_lines(UNIT, sales, "Sofas revenue going into Q4 2025?") == [FIGURES]


# -- a bare period after a refused call ---------------------------------------------


@pytest.mark.parametrize(
    ("refused", "reply", "category"),
    [
        ("What's a realistic H1 2026 target for Curtains & Drapes?", "Base it on H1 2025.", "Curtains & Drapes"),
        ("What will Lighting revenue look like over the next few quarters?", "fine, base it off 2025", "Lighting"),
        ("Should Area Rugs get a bigger slice of the ad budget?", "go with H2 2025", "Area Rugs"),
    ],
)  # fmt: skip
def test_a_period_with_filler_words_is_refused_again_with_the_category(refused, reply, category):
    got = intent(reply, refused, pending_refused=True)
    assert got["refused"] is True and f"You can ask for {category}" in got["answer"]


def test_after_a_question_back_the_filler_words_still_count():
    assert (
        intent("Base it on H1 2025.", "How did Sofas do?", pending_refused=False)["refused"]
        is False
    )


def test_the_turn_after_keeps_the_refused_question():
    state = {
        "question": "Base it on H1 2025.",
        "refused": True,
        "intent": "forecast",
        "pending_question": "What's a realistic H1 2026 target for Curtains & Drapes?",
        "pending_refused": True,
    }
    assert finalize(state)["pending_question"].endswith("Curtains & Drapes? Base it on H1 2025.")


def _follow_ups():
    for path in sorted((ROOT / "eval/golden").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line.strip() else {}
            turns, expect = row.get("turns") or [], row.get("expect") or []
            if len(turns) < 2:
                continue
            first = expect[0] if isinstance(expect[0], list) else [expect[0]]
            # GR2-09's first turn is refused by the intent check, not by a keyword.
            if "refuse" in first and row["id"] != "GR2-09":
                second = expect[1] if isinstance(expect[1], list) else [expect[1]]
                yield row["id"], turns[0], turns[1], second


@pytest.mark.parametrize(("item", "first", "second", "expect"), list(_follow_ups()))
def test_every_golden_turn_after_a_refusal(item, first, second, expect):
    refused = intent(second, first, pending_refused=True)["refused"]
    assert refused is ("refuse" in expect), item
