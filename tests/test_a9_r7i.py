"""No window outside the data is ever queried; a period outside it named in the question
gets a fixed reply; a figure called a change is the difference of two figures."""

import pytest

from app.agent.clarify import PERIOD_QUESTION
from app.agent.graph import (
    OTHER_10K_ANSWER,
    OUTSIDE_DATA_NOTE,
    build_graph,
    make_execute_tools,
)
from app.agent.periods import named_inside, named_outside, within_data
from app.agent.state import REFUSAL_REASONS, Intent
from app.agent.validators import change_errors, strip_change_claims
from eval.score import behaviour_ok
from tests.test_a8 import CATALOG, Drafts, Sales
from tests.test_a9_periods import planned, q, query
from tests.test_a9_r7f import Summaries

F05 = "The sales data covers January 2024 to December 2025, so Q1 2023 isn't available."
P13 = (
    "The sales data covers January 2024 to December 2025, so 2023 isn't available. "
    "You can ask for Sofas revenue for 2025 vs 2024."
)


async def ask(question, plans=(), drafts=(), tools=None):
    provider = Drafts(list(drafts), plans=list(plans))
    graph = build_graph(provider, tools or Sales(), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question}), provider


# -- (a) a period outside the data, named ------------------------------------------


@pytest.mark.parametrize(
    ("question", "outside", "inside"),
    [
        ("What was Sofas revenue in Q1 2023?", ["Q1 2023"], []),
        ("Sofas revenue 2023 vs 2024?", ["2023"], ["2024"]),
        ("Sofas units March 2023 vs March 2024", ["March 2023"], ["March 2024"]),
        ("GMROI for Sofas in FY23", ["2023"], []),
        ("Sofas net revenue 2025 vs 2024?", [], ["2025", "2024"]),
    ],
)
def test_the_periods_named_outside_and_inside(question, outside, inside):
    assert [n.label for n in named_outside(question)] == outside
    assert [n.label for n in named_inside(question)] == inside


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("What was Sofas revenue in Q1 2023?", F05),
        ("Sofas revenue 2023 vs 2024?", P13),
        (
            "Sofas units Q1 2023 vs Q2 2023",
            "The sales data covers January 2024 to December 2025, so Q1 2023 and Q2 2023 "
            "aren't available.",
        ),
        (
            "Sofas units March 2023 vs March 2024",
            "The sales data covers January 2024 to December 2025, so March 2023 isn't available. "
            "You can ask for Sofas units for March 2025 vs March 2024.",
        ),
    ],
)
async def test_the_fixed_reply_without_a_model_or_a_query(question, answer):
    out, provider = await ask(question)
    assert out["answer"] == answer and out["outside_period_answered"] == 1
    assert provider.plan_calls == [] and provider.calls == []
    assert behaviour_ok("no_data", "answer", out["answer"])


@pytest.mark.asyncio
async def test_the_paths_before_it_still_come_first():
    out, _ = await ask("What will Area Rugs sales be in Q1 2026?")
    assert out["answer"].startswith(REFUSAL_REASONS[Intent.FORECAST][:40])
    out, _ = await ask("What did Wayfair's 2023 10-K say about tariffs?")
    assert out["answer"] == OTHER_10K_ANSWER.format(2023)
    out, _ = await ask("How much Area Rugs stock did we carry going into the 2024 holidays?")
    assert out["answer"] == PERIOD_QUESTION


# -- (b) a window the plan reaches outside the data ----------------------------------


def test_p01_is_one_query_against_the_year_before():
    # P01 on d582a0d: 2024 against 2023, and 2025 alone.
    kept, dropped, outside = within_data(
        [
            q("2024-01-01", "2024-12-31", analysis="category_summary"),
            q("2025-01-01", "2025-12-31", analysis="category_summary", compare_to="none"),
        ]
    )
    assert [(k.period_start.year, k.compare_to) for k in kept] == [(2025, "same_period_last_year")]
    assert (dropped, outside) == (1, [])


def test_c05_the_same_for_gmroi():
    kept, dropped, _ = within_data(
        [
            q("2025-01-01", "2025-12-31", analysis="gmroi", compare_to="none"),
            q("2024-01-01", "2024-12-31", analysis="gmroi"),
        ]
    )
    assert [(k.period_start.year, k.compare_to) for k in kept] == [(2025, "same_period_last_year")]


def test_january_2024_compares_with_nothing():
    kept, dropped, _ = within_data([q("2024-01-01", "2024-01-31")])
    assert kept[0].compare_to == "none" and dropped == 1


def test_inside_the_data_nothing_changes():
    queries = [q("2025-10-01", "2025-12-31"), q("2025-01-01", "2025-03-31", compare_to="none")]
    assert within_data(queries) == (queries, 0, [])


Y2025 = {
    "category": "Sofas",
    "period": "2025",
    "comparison_period": "2024",
    "current": {"net_revenue": 3644085.66},
    "comparison": {"net_revenue": 3553968.18},
    "change": {"net_revenue": 90117.48, "net_revenue_pct": 2.5},
}
P01_PLAN = planned(
    query("2024-01-01", "2024-12-31", analysis="category_summary"),
    query("2025-01-01", "2025-12-31", analysis="category_summary", compare_to="none"),
)
P01 = "Sofas net revenue 2025 vs 2024?"
WRONG = "Sofas net revenue 2025: $3,644,085.66; 2024: $3,553,968.18 (change = $3,553,968.18)."
RIGHT = "Sofas net revenue 2025: $3,644,085.66; 2024: $3,553,968.18 (change = +$90,117.48, +2.5%)."


@pytest.mark.asyncio
async def test_p01_through_the_graph():
    out, provider = await ask(P01, [P01_PLAN], [WRONG, RIGHT], Summaries(Y2025))
    assert out["plan"] == [
        query("2025-01-01", "2025-12-31", analysis="category_summary") | {"categories": ["Sofas"]}
    ]
    assert "Period: 2025 vs 2024" in out["answer"] and RIGHT in out["answer"]
    assert (out["outside_window_dropped"], out["change_rewritten"], out["change_stripped"]) == (
        1,
        1,
        0,
    )
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_p01_wrong_twice_the_change_goes_and_the_figures_stay():
    out, _ = await ask(P01, [P01_PLAN], [WRONG, WRONG], Summaries(Y2025))
    assert out["answer"].endswith("Sofas net revenue 2025: $3,644,085.66; 2024: $3,553,968.18.")
    assert out["change_stripped"] == 1


@pytest.mark.asyncio
async def test_a_period_planned_outside_the_data_is_planned_again():
    outside = planned(query("2023-10-01", "2023-12-31", analysis="category_summary"))
    inside = planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))
    out, provider = await ask("How are Sofas doing this quarter?", [outside, inside], ["Done."])
    assert OUTSIDE_DATA_NOTE in provider.plan_calls[1]["messages"][-1]["content"]
    assert [p["period_start"] for p in out["plan"]] == ["2025-10-01"]
    assert out["outside_window_dropped"] == 1


@pytest.mark.asyncio
async def test_still_outside_the_period_question():
    outside = planned(query("2023-10-01", "2023-12-31", analysis="category_summary"))
    out, _ = await ask("How are Sofas doing this quarter?", [outside, outside])
    assert out["answer"] == PERIOD_QUESTION and out["outside_window_dropped"] == 1


# -- (c) the last guard ----------------------------------------------------------


class Recorder:
    def __init__(self):
        self.queries = []

    async def run(self, queries):
        self.queries.extend(queries)
        return []


@pytest.mark.asyncio
async def test_no_window_outside_the_data_is_ever_queried():
    tools = Recorder()
    execute = make_execute_tools(tools, catalog=CATALOG)
    plan = [
        query("2024-01-01", "2024-03-31", analysis="category_summary"),
        query("2023-01-01", "2023-03-31", analysis="category_summary", compare_to="none"),
    ]
    update = await execute({"question": "Sofas", "plan": plan, "plan_requested": plan})
    assert [(x.period_start.year, x.compare_to) for x in tools.queries] == [(2024, "none")]
    assert update["outside_window_dropped"] == 1


@pytest.mark.asyncio
async def test_nothing_left_to_query_the_period_question():
    tools = Recorder()
    execute = make_execute_tools(tools, catalog=CATALOG)
    plan = [query("2023-01-01", "2023-03-31", analysis="category_summary")]
    update = await execute({"question": "Sofas", "plan": plan, "plan_requested": plan})
    assert update["answer"] == PERIOD_QUESTION and tools.queries == []


# -- (d) a figure called a change ------------------------------------------------


SOFAS = {
    "current": {"net_revenue": 838616.01, "units": 804, "gross_margin_pct": 28.3},
    "comparison": {"net_revenue": 917292.99, "units": 904, "gross_margin_pct": 27.5},
    "change": {"net_revenue": -78676.98, "net_revenue_pct": -8.6, "units": -100},
}
TWO_YEARS = [{"current": {"net_revenue": 3644085.66}}, {"current": {"net_revenue": 3553968.18}}]


@pytest.mark.parametrize(
    ("answer", "tools"),
    [
        ("change = -$78,676.98 (-8.6%)", [SOFAS]),
        ("Change: -100 units", [SOFAS]),
        ("a change of +0.8 pts", [SOFAS]),
        ("Change in units: 804 vs 904.", [SOFAS]),
        ("change = +$90,117.48 (+2.5 %)", TWO_YEARS),
        ("The difference is $90.1K.", TWO_YEARS),
    ],
)
def test_a_change_two_figures_give(answer, tools):
    assert change_errors(answer, tools) == []


@pytest.mark.parametrize(
    ("answer", "tools", "wrong"),
    [
        # P01 on d582a0d: the 2024 figure called the change.
        ("2024: $3,553,968.18 (change = $3,553,968.18).", TWO_YEARS, "$3,553,968.18"),
        ("change = -$80,000.00", [SOFAS], "$80,000.00"),
        ("difference: 2.5%", [SOFAS], "2.5%"),
    ],
)
def test_a_change_no_two_figures_give(answer, tools, wrong):
    assert [n.raw for n in change_errors(answer, tools)] == [wrong]


@pytest.mark.parametrize(
    ("answer", "kept"),
    [
        (
            "2025: $3,644,085.66; 2024: $3,553,968.18; change = $3,553,968.18. Units rose.",
            "2025: $3,644,085.66; 2024: $3,553,968.18. Units rose.",
        ),
        (
            "2025 net revenue: $3,644,085.66\nChange: $3,553,968.18\n",
            "2025 net revenue: $3,644,085.66",
        ),
        (
            "Net revenue was $3,644,085.66, a change of $1,000.00 from 2024.",
            "Net revenue was $3,644,085.66.",
        ),
        (
            "The difference is $0.9M. Net revenue was $3,644,085.66.",
            "Net revenue was $3,644,085.66.",
        ),
    ],
)
def test_the_wrong_change_goes_and_the_figures_stay(answer, kept):
    assert strip_change_claims(answer, TWO_YEARS) == kept
