"""Points 1, 2 and 5 of the rules after CM's checkpoint reply (CM, 01/12).

1: the market line in CM's words, with figures for a period or a hint without one.
2: the line saying how days of supply at a point is worked out.
5: the A8b runs scored again offline with the cause check.
"""

from datetime import date

import pytest

from app.agent.graph import build_graph, market_note, method_line
from app.agent.periods import period_name
from eval.score import cause_claims, says_no_data, score_item
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import FULL, GR11, Stock, planned, query
from tests.test_eval_score import PHRASES, turn


async def ask(question, plans, state=None, drafts=("Sofas net revenue was 75.2.",)):
    provider, tools = Drafts(list(drafts), plans=plans), Stock(FULL)
    graph = build_graph(provider, tools, catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": question, **(state or {})})
    return out, provider, tools


# -- point 1 -----------------------------------------------------------------


def test_the_market_line_in_cm_s_words():
    assert market_note(["Sofas"]) == (
        "There's no market data here, so this can't show how Sofas did against the market. "
        "Sofas' own change for the period is below."
    )
    assert market_note(["Bar Furniture"], figures=False).endswith(
        "Ask with a period to see Bar Furniture's own change, for example Q4 2025 against Q4 2024."
    )
    assert "how Desks and Sofas did" in market_note(["Desks", "Sofas"])


def test_the_market_line_says_there_is_no_data_and_states_no_cause():
    # G09 expects no_data.
    for line in (market_note(["Sofas"]), market_note(["Desks", "Sofas"], figures=False)):
        assert says_no_data(line) and cause_claims(line) == []


@pytest.mark.asyncio
async def test_the_market_without_a_period_is_the_line_and_a_hint_with_no_figures():
    out, provider, tools = await ask("Did Bar Furniture underperform the market?", [])
    assert out["answer"] == market_note(["Bar Furniture"], figures=False)
    assert out["plan_kind"] == "fixed" and provider.plan_calls == [] and tools.queries == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "Is the Sofas drop just seasonal?",  # seasonal: always the period path
        "Did Bar Furniture underperform the market?",  # with a plan to carry
    ],
)
async def test_otherwise_the_planner_plans(question):
    state = {"last_plan": [query("2025-10-01", "2025-12-31", analysis="category_summary")]}
    plans = [planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))]
    _, provider, _ = await ask(question, plans, state if "Bar" in question else None)
    assert len(provider.plan_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("window", "compare_to"),
    [
        (("2025-10-01", "2025-12-31"), "same_period_last_year"),
        (("2024-10-01", "2024-12-31"), "none"),  # Q4 2023 is not in the data
    ],
)
async def test_the_market_with_a_period_compares_with_last_year_inside_the_data(window, compare_to):
    plans = [planned(query(*window, analysis="category_summary", compare_to="none"))]
    out, _, tools = await ask("Did Sofas underperform the market in Q4?", plans)
    assert tools.queries[0].compare_to == compare_to
    assert out["answer"].index(market_note(["Sofas"])) < out["answer"].index("75.2")


# -- point 2 -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("window", "name"),
    [
        (("2025-01-01", "2025-12-31"), "2025"),
        (("2025-07-01", "2025-09-30"), "Q3 2025"),
        (("2024-07-01", "2024-12-31"), "H2 2024"),
        (("2025-03-01", "2025-03-31"), "March 2025"),
        (("2025-03-01", "2025-04-15"), "1 Mar 2025–15 Apr 2025"),
    ],
)
def test_a_window_is_named_as_a_reader_names_it(window, name):
    assert period_name(*(date.fromisoformat(d) for d in window)) == name


@pytest.mark.asyncio
async def test_gr11_says_how_days_of_supply_is_worked_out():
    out, _, _ = await ask(GR11, [planned(query("2025-12-31", "2025-12-31"))])
    assert method_line("2025", "2024") in out["answer"]
    assert method_line("2025", "2024") == (
        "Days of supply = inventory at the last weekly snapshot of 2025 ÷ average daily "
        "units sold in 2025. 2024 is worked out the same way."
    )


@pytest.mark.asyncio
async def test_days_of_supply_without_a_point_gets_the_method_line_too():
    # F4: every answer on days of supply says how it is worked out.
    out, _, _ = await ask(
        "Sofas days of supply Q4 2025?", [planned(query("2025-10-01", "2025-12-31"))]
    )
    assert "Days of supply = inventory at the last weekly snapshot of Q4 2025" in out["answer"]


# -- point 5 -----------------------------------------------------------------


def test_rescore_applies_the_cause_check_to_saved_data_turns():
    from eval.rescore import rescore

    item = {"id": "B01", "group": "B", "topic": "inventory", "turns": ["q"], "expect": ["answer"]}
    said = "Sofas revenue fell 8.6% in Q4 2025 because stockouts rose."
    row = score_item(item, [turn(said, plan={"kind": "plan"})], {}, PHRASES)
    row["turns"][0]["plan"]["queries"] = [{"analysis": "category_summary"}]
    row["turns"][0]["ok"] = row["ok"] = True  # as the scorer of 30/11 left it
    out = rescore({"meta": {}, "summary": {}, "results": [row]}, {"B01": item}, PHRASES, {})
    assert out["results"][0]["ok"] is False
    assert out["results"][0]["turns"][0]["cause_claims"] == [said]


def test_rescore_never_writes_over_the_run(tmp_path):
    from eval.rescore import main

    run = tmp_path / "run.json"
    run.write_text("{}")
    with pytest.raises(SystemExit):
        main([str(run), "--out", str(run)])
