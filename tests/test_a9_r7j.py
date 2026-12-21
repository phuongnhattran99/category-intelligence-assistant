"""A question about a rise or a fall compares the periods it asks about with the same
period a year before, when the planner left them without a comparison."""

import pytest

from app.agent.graph import build_graph
from app.agent.periods import asks_about_a_change, unify_comparison
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import planned, q, query
from tests.test_a9_r7f import REVENUE, SOFAS_Q4, Summaries

G01 = "Why did Sofas revenue fall in Q4 2025?"


def compares(question, *queries):
    return [x.compare_to for x in unify_comparison(question, list(queries))[0]]


@pytest.mark.parametrize(
    "question",
    [
        G01,
        "Was inventory a factor in Sofas' Q4 2025 performance?",
        "Is the Sofas decline in Q4 2025 across all sofas or concentrated in the best-sellers?",
        "Did Sofas grow in Q4 2025?",
        "Was Sofas revenue up or down in Q4 2025?",
        "What drove Sofas orders in Q4 2025?",
    ],
)
def test_a_question_about_a_change_compares_with_the_year_before(question):
    assert compares(
        question, q("2025-10-01", "2025-12-31", analysis="category_summary", compare_to="none")
    ) == ["same_period_last_year"]


@pytest.mark.parametrize(
    "question",
    [
        "How did Sofas do in Q4 2025?",
        "Sofas net revenue in Q4 2025",
        "Break down Sofas revenue in Q4 2025",
        "Sofas units in Q4 2025, up to the end of the year",
    ],
)
def test_a_question_not_about_a_change_is_left_as_planned(question):
    assert not asks_about_a_change(question)
    assert compares(
        question, q("2025-10-01", "2025-12-31", analysis="category_summary", compare_to="none")
    ) == ["none"]


def test_g05_the_period_it_asks_about_and_not_the_one_the_planner_added():
    question = "Was the Sofas drop in Q4 2025 just seasonal?"
    assert compares(
        question,
        q("2025-10-01", "2025-12-31", analysis="category_summary", compare_to="none"),
        q("2025-07-01", "2025-09-30", analysis="category_summary", compare_to="none"),
    ) == ["same_period_last_year", "none"]


def test_a_follow_up_naming_no_period_compares_every_query():
    assert compares(
        "Which products drove that?",
        q("2025-04-01", "2025-06-30", analysis="category_summary", compare_to="none"),
    ) == ["same_period_last_year"]


def test_a_period_whose_year_before_is_outside_the_data_compares_with_nothing():
    assert compares(
        "Why did Sofas revenue fall in Q1 2024?",
        q("2024-01-01", "2024-03-31", analysis="category_summary", compare_to="none"),
    ) == ["none"]


def test_a_comparison_the_question_names_wins():
    assert compares(
        "Did Sofas revenue fall in Q4 2025 vs Q3 2025?",
        q("2025-10-01", "2025-12-31", analysis="category_summary", compare_to="none"),
    ) == ["previous_period"]


@pytest.mark.asyncio
async def test_g01_planned_without_a_comparison_has_its_main_figure():
    plan = planned(
        query("2025-10-01", "2025-12-31", analysis="category_summary", compare_to="none")
    )
    provider = Drafts(["Units: 804 in Q4 2025 vs 904 in Q4 2024."], plans=[plan])
    out = (
        await build_graph(provider, Summaries(SOFAS_Q4), catalog=CATALOG)
        .compile()
        .ainvoke({"question": G01})
    )
    assert out["plan"][0]["compare_to"] == "same_period_last_year"
    assert REVENUE in out["answer"] and out["compare_unified"] == 1
