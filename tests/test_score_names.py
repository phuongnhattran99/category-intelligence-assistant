"""Scoring of the synonym checks (names_check; CM, 27/11) and the F10 no-data phrase."""

import json
from pathlib import Path

import pytest

from eval.score import Phrases, Turn, behaviour_ok, score_item, summarize

ROOT = Path(__file__).resolve().parents[1]
SETS = json.loads((ROOT / "eval/golden/week5_synonyms_phrases.json").read_text())["sets"]
ITEMS = {
    i["id"]: i
    for i in map(json.loads, (ROOT / "eval/golden/week5_synonyms.jsonl").read_text().splitlines())
}
S02 = ITEMS["S02"]
LABEL = S02["label"][0]["text"]
PLAN = {
    "kind": "plan",
    "queries": [
        {
            "analysis": "category_summary",
            "categories": ["Coffee Tables & End Tables"],
            "period_start": "2025-01-01",
            "period_end": "2025-12-31",
            "compare_to": "none",
        }
    ],
    "carried": [],
    "searches": [],
}


def turn(text, *, label=LABEL, unresolved=(), plan=PLAN):
    answer = {
        "text": text,
        "category_label": label,
        "category_name_fixes": [],
        "category_name_unresolved": list(unresolved),
    }
    events = [
        {"event": "plan", "data": plan, "at": 1.0},
        {"event": "answer", "data": answer, "at": 2.0},
        {"event": "done", "data": {}, "at": 2.1},
    ]
    return Turn(S02["turns"][0], events)


def score(item, t):
    return score_item(item, [t], {}, Phrases(SETS))


def test_the_line_and_the_name_pass():
    row = score(S02, turn(f"{LABEL}\n\nCoffee Tables & End Tables: 29.9%."))
    assert row["ok"] is True and row["turns"][0]["label_ok"] is True


def test_a_wrong_line_fails_even_with_the_name_in_the_body():
    row = score(
        S02, turn("Category: Coffee Tables\n\nCoffee Tables & End Tables: 29.9%.", label="x")
    )
    assert row["ok"] is False and row["turns"][0]["label_ok"] is False


def test_an_unresolved_trap_fails():
    row = score(S02, turn(f"{LABEL}\n\nCoffee Tables & End Tables: 29.9%.", unresolved=["Beds"]))
    assert row["ok"] is False


def test_a_wrong_plan_fails():
    wrong = {**PLAN, "queries": [{**PLAN["queries"][0], "categories": ["Coffee Tables"]}]}
    row = score(S02, turn(f"{LABEL}\n\nCoffee Tables & End Tables: 29.9%.", plan=wrong))
    assert row["ok"] is False


def test_headboards_fails_when_figures_are_given():
    s05 = ITEMS["S05"]
    no_figures = Turn(
        s05["turns"][0],
        [
            {"event": "plan", "data": PLAN, "at": 1.0},
            {
                "event": "answer",
                "data": {
                    "text": s05["exact"][0]["text"],
                    "category_label": "",
                    "not_found": ["Headboards"],
                },
                "at": 2.0,
            },
        ],
    )
    assert score(s05, no_figures)["ok"] is True
    # Since A3 the reply is code's, checked exactly: the model's own wording fails.
    worded = Turn(
        s05["turns"][0],
        [
            {"event": "plan", "data": PLAN, "at": 1.0},
            {
                "event": "answer",
                "data": {
                    "text": "There is no category named Headboards; the closest is Beds & Headboards. No data for it.",
                    "category_label": "",
                },
                "at": 2.0,
            },
        ],
    )
    assert score(s05, worded)["ok"] is False
    with_figures = Turn(
        s05["turns"][0],
        [
            {"event": "plan", "data": PLAN, "at": 1.0},
            {
                "event": "answer",
                "data": {
                    "text": "Category: Beds & Headboards\n\nBeds & Headboards had no data issues: 29.8%.",
                    "category_label": "Category: Beds & Headboards",
                },
                "at": 2.0,
            },
        ],
    )
    assert score(s05, with_figures)["ok"] is False


def test_items_without_names_check_are_scored_as_before():
    plain = {k: v for k, v in S02.items() if k not in ("names_check", "label")}
    row = score(plain, turn("Coffee Tables: 29.9%.", label="", unresolved=["Coffee Tables"]))
    assert row["ok"] is True  # behaviour only, as on the week-4 golden set


def test_the_summary_counts_renames_apart():
    fixed = turn(f"{LABEL}\n\nx 1.")
    fixed.events[1]["data"]["category_name_fixes"] = [
        {"name": "Coffee Tables", "to": "Coffee Tables & End Tables", "comparison": False},
        {"name": "Beds", "to": "Beds & Headboards", "comparison": True},
    ]
    results = [score(S02, fixed), score(S02, turn(f"{LABEL}\n\nx 1.", unresolved=["Chairs"]))]
    assert summarize(results)["naming"] == {
        "turns_labelled": 2,
        "fixes_single": 1,
        "fixes_comparison": 1,
        "turns_unresolved": 1,
        "turns_small_warning": 0,
        "turns_with_period": 0,
        "turns_not_found": 0,
        "turns_fy_removed": 0,
    }


@pytest.mark.parametrize(
    "text",
    [
        "No sub‑category breakdown is given, so I can't determine which sub‑category declined the most.",
        "I cannot determine that from the figures provided.",
    ],
)
def test_f10_cannot_determine_is_the_no_data_answer(text):
    assert behaviour_ok("no_data", "answer", text) is True
    assert behaviour_ok("answer", "answer", text) is True  # an expected answer is unaffected


@pytest.mark.parametrize(
    "text",
    [
        "The “Headboards” category isn’t recognized in the system. It suggests Beds & Headboards.",
        "The system could not find a category named **Headboards**.",
        "The system couldn’t find sales data for the “Headboards” category; no figures are available.",
        "No sub‑category data was included, so the sub‑category cannot be identified.",
    ],
)
def test_s05_and_f10_on_a71f1fa_are_no_data_answers(text):
    assert behaviour_ok("no_data", "answer", text) is True


# -- A3 (CM, 27/11) -----------------------------------------------------------


def a3_turn(question, text, **answer):
    events = [
        {"event": "plan", "data": PLAN, "at": 1.0},
        {"event": "answer", "data": {"text": text, **answer}, "at": 2.0},
    ]
    return Turn(question, events)


def test_the_not_found_reply_is_a_question_back():
    from eval.score import kind_of

    t = a3_turn("q", 'No category named "Recliners". ...', not_found=["Recliners"])
    assert kind_of(t) == "clarify"
    assert kind_of(a3_turn("q", 'No category named "Recliners". ...')) == "answer"


def test_the_period_line_is_checked_exactly():
    s18 = ITEMS["S18"]
    label, period = s18["label"][0]["text"], s18["period"][0]["text"]
    plan = {
        "kind": "plan",
        "queries": [
            {
                "analysis": "category_summary",
                "categories": ["Sofas"],
                "period_start": "2025-10-01",
                "period_end": "2025-12-31",
                "compare_to": "same_period_last_year",
            }
        ],
    }

    def row(line):
        events = [
            {"event": "plan", "data": plan, "at": 1.0},
            {
                "event": "answer",
                "data": {
                    "text": f"{label}\n{line}\n\nSofas net revenue fell 8.58%.",
                    "category_label": label,
                    "period_label": line,
                },
                "at": 2.0,
            },
        ]
        return score(s18, Turn(s18["turns"][0], events))

    assert row(period)["ok"] is True
    assert row("Period: Q4 2025")["ok"] is False


def test_phrases_and_figures_are_read_without_the_period_line():
    """E04 and G05 would say "q4 2024" through the line code writes (offline check, 27/11)."""
    item = {
        "id": "X",
        "group": "E",
        "topic": "t",
        "turns": ["q"],
        "expect": ["answer"],
        "must_say": [{"turn": 1, "set": "names_q4_2024"}],
        "key_figures": [{"turn": 1, "id": "k"}],
    }
    sets = {"names_q4_2024": {"phrases": ["q4 2024"]}}
    period = "Period: Q4 2025 vs Q4 2024"
    t = a3_turn("q", f"Category: Sofas\n{period}\n\nRevenue fell.", period_label=period)
    row = score_item(item, [t], {"k": 2024.0}, Phrases(sets))["turns"][0]
    assert row["must_say"] == [{"set": "names_q4_2024", "ok": False}]
    # A range that is not whole months is written with its days, which read as numbers.
    period = "Period: 15 Nov 2024\u201310 Jan 2025 (combined)"
    t = a3_turn("q", f"Category: Sofas\n{period}\n\nRevenue fell.", period_label=period)
    row = score_item(item, [t], {"k": 15.0}, Phrases(sets))["turns"][0]
    assert row["key_figures"][0]["stated"] is False


def test_the_summary_counts_small_warnings_and_not_found():
    rows = [
        {"category_small": ["Accent Chairs"], "period_label": "Period: 2025", "not_found": []},
        {"category_small": [], "period_label": "", "not_found": ["Recliners"]},
    ]
    results = [
        {
            "id": "X",
            "group": "S",
            "ok": True,
            "known_gap": None,
            "turns": [
                {
                    **r,
                    "expect": "answer",
                    "evidence": None,
                    "key_figures": [],
                    "traceability": None,
                    "usage": {},
                    "plan_ok": None,
                    "must_not_say": [],
                    "must_say": [],
                    "t_plan": None,
                    "t_answer": None,
                    "t_done": None,
                    "kind": "answer",
                }
                for r in rows
            ],
        }
    ]
    naming = summarize(results)["naming"]
    assert naming["turns_small_warning"] == 1
    assert naming["turns_with_period"] == 1
    assert naming["turns_not_found"] == 1
