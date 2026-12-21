"""\"Going into\" a period of the data is the period just before it."""

from datetime import date

import pytest

from app.agent.clarify import PERIOD_QUESTION
from app.agent.graph import build_graph, refusal_for
from app.agent.naming import going_into_period_line
from app.agent.periods import going_into, shift_going_into, without_going_into
from app.agent.state import Intent
from app.main import naming_record
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import FULL, Stock, planned, q, query

S35 = "What was Sofas days of supply going into Q4 2025?"
S37 = "Sofas revenue in Q4 2025 and days of supply going into Q4 2025?"
Q4_2025 = ("2025-10-01", "2025-12-31")
Q3_2025 = (date(2025, 7, 1), date(2025, 9, 30))


def window(x):
    return (x.period_start, x.period_end)


@pytest.mark.parametrize(
    ("question", "named", "used"),
    [
        (S35, "Q4 2025", Q3_2025),
        ("Sofas units heading into H2 2025?", "H2 2025", (date(2025, 1, 1), date(2025, 6, 30))),
        ("Sofas revenue coming into 2025?", "2025", (date(2024, 1, 1), date(2024, 12, 31))),
        (
            "Sofas stock entering November 2025?",
            "November 2025",
            (date(2025, 10, 1), date(2025, 10, 31)),
        ),
    ],
)
def test_the_period_before_of_the_same_kind(question, named, used):
    (unit,) = going_into(question)
    assert unit.named == named and (unit.start, unit.end) == used


@pytest.mark.parametrize(
    "question",
    [
        "How much Area Rugs stock did we carry going into the 2024 holidays?",
        "Sofas stock going into Q1 2024?",
        "Sofas revenue going into 2024?",
    ],
)
def test_not_a_period_or_before_the_data_is_unread(question):
    assert going_into(question) is None


def test_no_phrase_no_unit():
    assert going_into("What was Sofas days of supply in Q4 2025?") == []


def test_only_the_going_into_query_moves():
    units = going_into(S37)
    out = shift_going_into(
        S37,
        units,
        [
            q(*Q4_2025, analysis="category_summary", compare_to="none"),
            q(*Q4_2025, compare_to="none"),
        ],
    )
    assert [(x.analysis, window(x)) for x in out] == [
        ("category_summary", (date(2025, 10, 1), date(2025, 12, 31))),
        ("inventory_health", Q3_2025),
    ]
    assert "Q4 2025" in without_going_into(S37, units)


def test_a_comparison_named_without_the_phrase_moves_too():
    question = "Sofas days of supply going into Q4 2025 vs Q4 2024?"
    (out,) = shift_going_into(question, going_into(question), [q(*Q4_2025, compare_to="none")])
    assert window(out) == Q3_2025 and out.compare_to == "same_period_last_year"


def test_a_comparison_not_named_follows():
    question = "Sofas days of supply going into Q4 2025 vs last year?"
    (out,) = shift_going_into(question, going_into(question), [q(*Q4_2025)])
    assert window(out) == Q3_2025 and out.compare_to == "same_period_last_year"


def test_two_periods_and_no_figure_before_the_phrase_cannot_be_tied():
    question = "Sofas in Q4 2025 and going into Q4 2025?"
    assert shift_going_into(question, going_into(question), [q(*Q4_2025)]) is None


@pytest.mark.parametrize(
    ("question", "refused"),
    [
        ("Sofas stock heading into Q1?", Intent.FORECAST),
        ("Area Rugs units coming into the holidays?", Intent.FORECAST),
        ("Sofas inventory entering December?", Intent.FORECAST),
        ("Sofas inventory entering December 2025?", None),
        ("Sofas inventory heading into Q4 2025?", None),
    ],
)
def test_the_refusal_reads_the_same_phrases(question, refused):
    assert refusal_for(question) == refused


def test_period_line_labels_each_figure_when_periods_differ():
    units = [{"named": "Q4 2025", "start": "2025-07-01", "end": "2025-09-30", "compared_named": ""}]
    queries = [query(*Q4_2025, analysis="category_summary", compare_to="none"),
               query("2025-07-01", "2025-09-30", compare_to="none")]  # fmt: skip
    line = going_into_period_line(queries, ["Sofas"], S37, units)
    assert line == "Period: revenue Q4 2025; days of supply Q3 2025 (going into Q4 2025)"


def test_period_line_names_a_compared_going_into():
    units = [
        {
            "named": "Q4 2025",
            "start": "2025-07-01",
            "end": "2025-09-30",
            "compared_named": "Q4 2024",
        }
    ]
    queries = [query("2025-07-01", "2025-09-30")]
    line = going_into_period_line(queries, ["Sofas"], "dos going into Q4 2025 vs Q4 2024", units)
    assert line == "Period: Q3 2025 vs Q3 2024 (going into Q4 2025 vs going into Q4 2024)"


async def ask(question, plans, drafts=("Days of supply was 75.2 days.",)):
    provider, tools = Drafts(list(drafts), plans=plans), Stock(FULL)
    graph = build_graph(provider, tools, catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question}), provider, tools


@pytest.mark.asyncio
async def test_s35_reads_q3_and_says_how():
    out, provider, tools = await ask(S35, [planned(query(*Q4_2025, compare_to="none"))])
    assert window(tools.queries[0]) == Q3_2025 and len(provider.plan_calls) == 1
    # Stock figures are compared with the same period last year.
    assert "\nPeriod: Q3 2025 vs Q3 2024\n" in out["answer"]
    assert (
        "Going into Q4 2025: inventory at the last weekly snapshot of Q3 2025 "
        "÷ average daily units sold in Q3 2025. Q3 2024 is worked out the same way."
    ) in out["answer"]
    assert out["going_into_shifted"] == 1 and naming_record(out)["going_into_shifted"] == 1


@pytest.mark.asyncio
async def test_a_season_asks_for_the_period_without_the_planner():
    question = "How much Area Rugs stock did we carry going into the 2024 holidays?"
    out, provider, tools = await ask(question, [])
    assert out["answer"] == PERIOD_QUESTION and provider.plan_calls == [] and tools.queries == []


def test_any_order_period_lines():
    from eval.score import period_matches

    wanted = {"text": "Period: revenue Q4 2025; days of supply Q3 2025 (going into Q4 2025)",
              "any_order": True}  # fmt: skip
    assert period_matches(
        "Period: days of supply Q3 2025 (going into Q4 2025); revenue Q4 2025", wanted
    )
    assert not period_matches(
        "Period: days of supply Q4 2025; revenue Q3 2025 (going into Q4 2025)", wanted
    )
    assert not period_matches("Period: Q4 2025; Q3 2025", wanted)
    assert period_matches("Period: Q3 2025", {"text": "Period: Q3 2025"})


@pytest.mark.asyncio
async def test_s37_moves_only_days_of_supply_and_labels_both():
    plan = planned(
        query(*Q4_2025, analysis="category_summary", compare_to="none"),
        query(*Q4_2025, compare_to="none"),
    )
    out, provider, tools = await ask(S37, [plan])
    assert [(x.analysis, window(x)) for x in tools.queries] == [
        ("category_summary", (date(2025, 10, 1), date(2025, 12, 31))),
        ("inventory_health", Q3_2025),
    ]
    assert out["period_label"] == (
        "Period: revenue Q4 2025; days of supply Q3 2025 vs Q3 2024 (going into Q4 2025)"
    )
