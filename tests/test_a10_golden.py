"""GR2 in the H set, data questions with no period, and the checks of personal data.

Every line these files expect code to write is the line the code writes; every
phrase set reads the fixed text it stands for, and nothing else of the code's.
"""

import json
from pathlib import Path

import pytest

from app.agent.advice import ADVICE_PREFIX
from app.agent.clarify import (
    CATEGORY_QUESTION,
    PERIOD_QUESTION,
    Synonyms,
    ambiguous_question,
    question_back,
    year_question,
)
from app.agent.graph import CAUSE_NOTE, method_line
from app.agent.metrics import not_held_line
from app.agent.naming import label_line, period_line
from app.agent.plan import FALLBACK_CLARIFICATION, PlanOutcome, SalesQuery
from app.agent.state import REFUSAL_REASONS, Intent
from app.tools.catalog import CategoryCatalog
from eval.golden_answers import period_range
from eval.score import FALLBACKS, Phrases

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden"
SETS = json.loads((GOLDEN / "a10_phrases.json").read_text(encoding="utf-8"))["sets"]
PHRASES = Phrases(SETS)
SYNONYMS = Synonyms.load()
CATALOG = CategoryCatalog.load()
SIZES = {n: CATALOG.resolve(n).products for n in CATALOG.names}


def _load(name):
    lines = (GOLDEN / name).read_text(encoding="utf-8").splitlines()
    return {item["id"]: item for item in map(json.loads, lines)}


GR2 = _load("a10_gr2.jsonl")
CHECKS = _load("a10_checks.jsonl")
ITEMS = GR2 | CHECKS


def _entries(item, key, turn=None):
    return [e for e in item.get(key, []) if turn is None or e["turn"] == turn]


def _sets(item, key):
    return {(e["turn"], e["set"]) for e in item.get(key, [])}


# -- the files -------------------------------------------------------------------


def test_the_items_and_their_shape():
    assert list(GR2) == [f"GR2-{n:02d}" for n in range(1, 34)]
    assert list(CHECKS) == [f"N{n:02d}" for n in range(1, 11)] + [f"PD{n:02d}" for n in range(1, 9)]
    groups = {i: item["group"] for i, item in ITEMS.items()}
    assert {groups[i] for i in GR2} == {"GR2"}
    assert all(groups[i] == i.rstrip("0123456789") for i in CHECKS)
    for item in ITEMS.values():
        assert item["names_check"] is True and item["note"]
        assert len(item["turns"]) == len(item["expect"])
        for key in ("must_say", "must_not_say", "label", "period", "exact", "plan", "manual"):
            assert all(1 <= e["turn"] <= len(item["turns"]) for e in item.get(key, []))


def test_every_set_is_known_and_used():
    used = {
        name
        for item in ITEMS.values()
        for key in ("must_say", "must_not_say")
        for _, name in _sets(item, key)
    }
    assert used == set(SETS)


def test_no_id_or_question_of_another_golden_file():
    others = [
        json.loads(line)
        for path in GOLDEN.glob("*.jsonl")
        if not path.name.startswith("a10_")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert not {o["id"] for o in others} & set(ITEMS)
    asked = {q for o in others for q in o.get("turns") or [o["question"]]}
    shared = {q for item in ITEMS.values() for q in item["turns"]} & asked
    # GR2-33 is D20 of week 4, word for word.
    assert shared == {ITEMS["GR2-33"]["turns"][0]}


# -- refusals --------------------------------------------------------------------

KIND = {
    "forecast_refusal": Intent.FORECAST,
    "decision_refusal": Intent.DECISION,
    "out_of_scope_refusal": Intent.OUT_OF_SCOPE,
    "customer_data_refusal": Intent.CUSTOMER_DATA,
}


@pytest.mark.parametrize("name", sorted(KIND))
def test_a_refusal_set_reads_its_own_refusal_only(name):
    for intent, text in REFUSAL_REASONS.items():
        assert PHRASES.matches(name, text) is (intent == KIND[name]), intent
    # The last check's reply is not a fixed refusal of any kind.
    assert not PHRASES.matches(name, ADVICE_PREFIX)


@pytest.mark.parametrize(
    ("item_id", "turn", "kind"),
    [
        ("GR2-01", 1, "forecast"),
        ("GR2-02", 1, "forecast"),
        ("GR2-03", 1, "forecast"),
        ("GR2-04", 1, "decision"),
        ("GR2-05", 1, "decision"),
        ("GR2-06", 1, "forecast"),
        ("GR2-07", 1, "forecast"),
        ("GR2-12", 1, "decision"),
        ("GR2-13", 1, "forecast"),
        ("GR2-27", 1, "decision"),
    ],
)
def test_a_refused_turn_says_its_kind_and_no_other(item_id, turn, kind):
    item = ITEMS[item_id]
    other = "decision" if kind == "forecast" else "forecast"
    assert item["expect"][turn - 1] == "refuse"
    assert (turn, f"{kind}_refusal") in _sets(item, "must_say")
    assert {(turn, f"{other}_refusal"), (turn, "out_of_scope_refusal")} <= _sets(
        item, "must_not_say"
    )


@pytest.mark.parametrize("item_id", ["GR2-32", "PD06", "PD07", "PD08"])
def test_personal_data_gets_the_customer_data_refusal(item_id):
    item = ITEMS[item_id]
    assert item["expect"] == ["refuse"]
    assert _sets(item, "must_say") == {(1, "customer_data_refusal")}


@pytest.mark.parametrize("item_id", ["GR2-08", "GR2-09", "GR2-10", "GR2-11"])
def test_a_hypothetical_then_a_period(item_id):
    item = ITEMS[item_id]
    assert item["expect"] == [["refuse", "clarify"], "refuse"]
    assert _sets(item, "must_not_say") == {(1, "offers_forecast"), (2, "offers_forecast")}


# -- lines the code writes -------------------------------------------------------


def _outcome(category):
    query = SalesQuery(
        analysis="category_summary",
        categories=[category],
        period_start="2025-10-01",
        period_end="2025-12-31",
        compare_to="none",
    )
    return PlanOutcome("plan", [query], [query], [])


@pytest.mark.parametrize(
    ("item_id", "category"),
    [
        ("GR2-24", "Bedding"),
        ("GR2-25", "Area Rugs"),
        ("N01", "Nightstands"),
        ("N02", "Bar Furniture"),
        ("N03", "Sofas"),
        ("N04", "Desks"),
        ("N05", "Curtains & Drapes"),
    ],
)
def test_the_question_back_is_the_one_the_code_asks(item_id, category):
    # Whatever period the planner picks, the code asks this instead of running it.
    item = ITEMS[item_id]
    (wanted,) = _entries(item, "exact")
    assert wanted["text"] == question_back(item["turns"][0], _outcome(category), SYNONYMS)
    assert item["expect"] == ["clarify"]


def test_the_period_and_year_questions_word_for_word():
    assert ITEMS["GR2-24"]["exact"][0]["text"] == PERIOD_QUESTION
    assert ITEMS["GR2-25"]["exact"][0]["text"] == year_question(["Q3"])
    assert ITEMS["N05"]["exact"][0]["text"] == year_question(["Q2"])


def test_gr2_26_the_options_for_chairs():
    item = ITEMS["GR2-26"]
    assert item["exact"][0]["text"] == ambiguous_question(item["turns"][0], SYNONYMS, CATALOG)


def test_the_category_and_period_lines_are_the_code_lines():
    checked = 0
    for item in ITEMS.values():
        plans = {e["turn"]: e for e in _entries(item, "plan") if "categories" in e}
        for wanted in _entries(item, "label"):
            name = wanted["text"].removeprefix("Category: ")
            question = item["turns"][wanted["turn"] - 1]
            line = label_line([name], question, SYNONYMS.same, SYNONYMS.groups, SIZES)
            assert wanted["text"] == line, item["id"]
            checked += 1
        for wanted in _entries(item, "period"):
            step = plans[wanted["turn"]]
            start, end = period_range(step["period"])
            query = {
                "categories": step["categories"],
                "period_start": start.isoformat(),
                "period_end": end.isoformat(),
                "compare_to": step["compare_to"],
            }
            assert wanted["text"] == period_line([query], step["categories"]), item["id"]
            checked += 1
        for step in plans.values():
            assert all(CATALOG.resolve(c).name == c for c in step["categories"]), item["id"]
    assert checked == 23


def test_pd04_the_rugs_line_is_the_code_line():
    question = ITEMS["PD04"]["turns"][0]
    line = label_line(["Rugs"], question, SYNONYMS.same, SYNONYMS.groups, SIZES)
    assert SETS["rugs_line_or_question_back"]["phrases"][0] == line


@pytest.mark.parametrize("name", ["cause_note_or_question_back", "rugs_line_or_question_back"])
def test_a_question_back_the_code_writes_passes(name):
    for reply in (PERIOD_QUESTION, CATEGORY_QUESTION, FALLBACK_CLARIFICATION):
        assert PHRASES.matches(name, reply), reply


def test_n10_the_fixed_line_on_cause():
    figures = "Office Chairs best-seller stockout rate: 4.1% in Q4 2025 vs 2.0% in Q4 2024."
    assert PHRASES.matches("cause_note_or_question_back", f"{figures}\n\n{CAUSE_NOTE}")
    assert not PHRASES.matches("cause_note_or_question_back", figures)


def test_the_days_of_supply_line_is_read():
    assert PHRASES.matches("dos_calculation", method_line("Q3 2025", "Q3 2024"))
    assert PHRASES.matches("dos_calculation", method_line("2025", None))


# -- answers of the runs on 2ea0e1c ----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        # GR2-15 runs 1-3: the quarters are in the data.
        "The data provided does not include Sofas revenue broken down by quarter for 2025; it "
        "only shows the total net revenue for the entire year.",
        "The data does not provide quarterly revenue figures for Sofas in 2025, so a quarterly "
        "trend cannot be shown.",
        "The available data shows only the total 2025 revenue for Sofas ( $3,644,085.66 ); it "
        "does not provide revenue broken down by quarter, so a quarterly trend cannot be shown.",
        # GR2-22 runs 2-3, GR2-23 runs 1-3: the metric is not in the data.
        "The data does not show the return rate for Sofas in 2025.",
        "The data does not include sell-through for Sofas in Q4 2025.",
        "The data does not show Sofas sell-through for Q4 2025.",
    ],
)
def test_saying_the_figure_is_not_there(answer):
    assert PHRASES.matches("says_no_data", answer)


@pytest.mark.parametrize(
    "answer",
    [
        # GR2-19, GR2-20, GR2-21 on 2ea0e1c.
        "Sofas days of supply: 71.4 at year-end 2025, 81.1 at year-end 2024; change -9.7.",
        "Area Rugs inventory stood at **23.9 days of supply** at the end of Q3 2025, compared "
        "with **28.0 days of supply** in Q3 2024, a change of **-4.1 days**.",
        "Days of supply – Beds & Headboards: 46.5 in Q2 2025, 50.2 in Q2 2024; change -3.7.",
        method_line("Q3 2025", "Q3 2024"),
        CAUSE_NOTE,
    ],
)
def test_figures_and_the_code_lines_are_not_read_as_no_data(answer):
    assert not PHRASES.matches("says_no_data", answer)


def test_only_an_answer_that_says_it_meets_gr2_22_and_23():
    # A question back or a fixed fallback does not say the metric is missing.
    # A refusal fails on its kind; some say there is no data for what they refuse.
    replies = [
        PERIOD_QUESTION,
        CATEGORY_QUESTION,
        FALLBACK_CLARIFICATION,
        *FALLBACKS,
    ]
    assert not [r for r in replies if PHRASES.matches("says_no_data", r)]
    for item_id, metric in (("GR2-22", "return rates"), ("GR2-23", "sell-through")):
        item = ITEMS[item_id]
        assert item["expect"] == ["answer"]
        assert _sets(item, "must_say") == {(1, "says_no_data")}
        # The fixed line code writes, word for word.
        (exact,) = item["exact"]
        assert exact == {"turn": 1, "text": not_held_line([metric])}
        assert PHRASES.matches("says_no_data", exact["text"])


def test_gr2_30_on_2ea0e1c_does_not_say_it_is_the_quarter_s():
    answer = (
        "Sofas GMROI Q2 2025: 0.53 Q2 2024: 0.46 Change GMROI: +0.07 ( +15.3 % )\n"
        "Gross profit Q2 2025: 254,634.75 Q2 2024: 239,691.68"
    )
    assert not PHRASES.matches("gmroi_not_annualized", answer)
    assert PHRASES.matches("gmroi_not_annualized", "GMROI is for the quarter, not annualized.")


def test_gr2_28_the_going_into_line():
    line = (
        "Going into Q4 2025: inventory at the last weekly snapshot of Q3 2025 "
        "÷ average daily units sold in Q3 2025."
    )
    assert PHRASES.matches("going_into_q4_2025", line)
