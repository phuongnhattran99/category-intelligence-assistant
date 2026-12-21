"""One kind of comparison in a turn; stock and GMROI against the same period last year."""

import json
from pathlib import Path

import pytest

from app.agent.graph import build_graph
from app.agent.periods import unify_comparison
from app.agent.plan import SalesQuery
from eval.score import score_item
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import FULL, Stock, planned, query
from tests.test_eval_score import PHRASES, turn

ROOT = Path(__file__).resolve().parents[1]
LY, PREV, NONE = "same_period_last_year", "previous_period", "none"
Q4, Q3, Q2 = (
    ("2025-10-01", "2025-12-31"),
    ("2025-07-01", "2025-09-30"),
    ("2025-04-01", "2025-06-30"),
)


def q(window, compare, analysis="inventory_health"):
    return SalesQuery.model_validate(query(*window, analysis=analysis, compare_to=compare))


def kinds(question, queries, carried=()):
    out, changed = unify_comparison(question, queries, list(carried))
    return [x.compare_to for x in out], changed


@pytest.mark.parametrize(
    ("question", "queries", "wanted", "changed"),
    [
        # B01 and G02: no comparison named, stock against last year.
        ("Was inventory a factor in Sofas' Q4 2025 performance?", [q(Q4, PREV)], [LY], 1),
        ("Were the Q4 2025 Sofas stockouts concentrated in the best-sellers?", [q(Q4, NONE)], [LY], 1),
        # A sales figure with no comparison named stays as planned.
        ("Accent chairs GM% in 2025?", [q(("2025-01-01", "2025-12-31"), NONE, "category_summary")], [NONE], 0),
        # A comparison named for one figure is used for all.
        ("Sofas revenue vs LY and days of supply in Q4 2025?",
         [q(Q4, LY, "category_summary"), q(Q4, NONE)], [LY, LY], 1),
        # The quarter before, when asked, stays.
        ("How did out-of-stock rates for Office Chairs change from Q2 to Q3 2025?", [q(Q3, PREV)], [PREV], 0),
        ("Sofas days of supply Q4 2025 vs Q3?", [q(Q4, NONE)], [PREV], 1),
        ("Did GMROI for Office Chairs improve in Q2 2025 over Q1 2025?", [q(Q2, PREV, "gmroi")], [PREV], 0),
        # Each named period its own query: untouched.
        ("How did days of supply change between Q2 2025 and Q3 2025?", [q(Q2, NONE), q(Q3, NONE)], [NONE, NONE], 0),
        # Last year outside the data: no comparison.
        ("Days of supply for Christmas Decorations in January 2024?",
         [q(("2024-01-01", "2024-01-31"), NONE)], [NONE], 0),
        # A period that is neither: untouched.
        ("Sofas days of supply Q4 2025 vs Q2 2024?", [q(Q4, NONE)], [NONE], 0),
    ],
)  # fmt: skip
def test_unify(question, queries, wanted, changed):
    assert kinds(question, queries) == (wanted, changed)


def test_a_follow_up_takes_the_comparison_carried_from_the_turn_before():
    carried = [q(Q4, LY, "category_summary")]
    assert kinds("Was inventory a factor?", [q(Q4, NONE), *carried], carried) == ([LY, LY], 1)


@pytest.mark.asyncio
async def test_b01_runs_against_q4_2024_and_says_so():
    provider = Drafts(
        ["Days of supply was 75.2 days."], plans=[planned(query(*Q4, compare_to=PREV))]
    )
    tools = Stock(FULL)
    graph = build_graph(provider, tools, catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "Was inventory a factor in Sofas' Q4 2025 performance?"})
    assert tools.queries[0].compare_to == LY and out["compare_unified"] == 1
    assert out["period_label"] == "Period: Q4 2025 vs Q4 2024"


def _golden(item_id):
    for line in (ROOT / "eval/golden/week4.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["id"] == item_id:
            return item
    raise KeyError(item_id)


def test_q1_2024_margin_is_required_for_a09():
    required = {k["id"] for k in _golden("A09")["key_figures"] if k.get("required")}
    assert required == {"Dressers & Chests|2024Q1|gross_margin_pct"}


@pytest.mark.parametrize(("item_id", "number"), [("B01", 1), ("G02", 1), ("E01", 2)])
def test_q4_2024_stockouts_are_required(item_id, number):
    required = {
        k["id"]
        for k in _golden(item_id)["key_figures"]
        if k.get("required") and k["turn"] == number
    }
    assert required == {"Sofas|2024Q4|best_sellers_oos_pct", "Sofas|2024Q4|other_oos_pct"}


def test_a_required_figure_left_out_fails_the_turn():
    item = {
        "id": "B01", "group": "B", "topic": "inventory_health", "turns": ["q"], "expect": ["answer"],
        "key_figures": [{"turn": 1, "id": "Sofas|2024Q4|other_oos_pct", "required": True},
                        {"turn": 1, "id": "Sofas|2025Q4|other_oos_pct"}],
    }  # fmt: skip
    figures = {"Sofas|2024Q4|other_oos_pct": 15.26, "Sofas|2025Q4|other_oos_pct": 17.08}
    plan = {"kind": "plan", "queries": [query(*Q4)]}
    left_out = score_item(
        item, [turn("Other products were out 17.08% of the time.", plan=plan)], figures, PHRASES
    )
    stated = score_item(
        item, [turn("Other products: 17.08%, against 15.26%.", plan=plan)], figures, PHRASES
    )
    assert left_out["ok"] is False and stated["ok"] is True


def test_rescore_reads_required_from_the_golden():
    from eval.rescore import rescore

    item = {
        "id": "B01", "group": "B", "topic": "inventory_health", "turns": ["q"], "expect": ["answer"],
        "key_figures": [{"turn": 1, "id": "Sofas|2024Q4|other_oos_pct", "required": True}],
    }  # fmt: skip
    figures = {"Sofas|2024Q4|other_oos_pct": 15.26}
    plan = {"kind": "plan", "queries": [query(*Q4)]}
    row = score_item({**item, "key_figures": [{"turn": 1, "id": "Sofas|2024Q4|other_oos_pct"}]},
                     [turn("Other products were out 17.08%.", plan=plan)], figures, PHRASES)  # fmt: skip
    assert row["ok"] is True  # scored before the figure was required
    out = rescore({"meta": {}, "summary": {}, "results": [row]}, {"B01": item}, PHRASES, figures)
    assert out["results"][0]["ok"] is False


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("Then show me last quarter's Sofas revenue.", [NONE]),
        ("What was Sofas revenue last year?", [NONE]),
        ("Sofas revenue Q4 2025 vs last quarter?", [PREV]),
        ("Sofas revenue Q4 2025 compared with last year?", [LY]),
        ("Sofas revenue Q4 2025 vs LY?", [LY]),
        ("Sofas best-seller OOS Q4 vs Q4 LY", [LY]),
        ("Compare it with the previous quarter.", [PREV]),
    ],
)
def test_last_quarter_alone_is_a_period_not_a_comparison(question, wanted):
    assert kinds(question, [q(Q4, NONE, "category_summary")])[0] == wanted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "window", "compare", "period"),
    [
        ("What was Sofas revenue Q4 LY?", ("2024-10-01", "2024-12-31"), NONE, "Period: Q4 2024"),
        ("Sofas revenue Q4 2025 vs LY?", Q4, NONE, "Period: Q4 2025 vs Q4 2024"),
    ],
)
async def test_s38_and_s39(question, window, compare, period):
    plan = planned(query(*window, analysis="category_summary", compare_to=compare))
    provider = Drafts(["Days of supply was 75.2 days."], plans=[plan])
    out = (
        await build_graph(provider, Stock(FULL), catalog=CATALOG)
        .compile()
        .ainvoke({"question": question})
    )
    assert out["period_label"] == period
