"""The previous turn's period is known to a follow-up with no word of time; a 10-K of
another year gets a fixed reply; sales are never said to sit in the best-sellers."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import PERIOD_QUESTION
from app.agent.graph import (
    BEST_SELLER_NOTE,
    CATEGORY_KNOWN_NOTE,
    OTHER_10K_ANSWER,
    PLAN_FAILED_ANSWER,
    PREVIOUS_PERIOD_NOTE,
    build_graph,
)
from app.agent.periods import names_no_time, previous_periods
from app.agent.scope import other_10k_year
from app.agent.validators import asks_best_seller_split, strip_concentration_claims
from app.llm.provider import PlanResponse, ToolCall
from eval.run import PHRASES
from eval.score import Phrases, behaviour_ok
from tests.test_a8 import CATALOG, Drafts, Sales
from tests.test_a9_periods import planned, q, query
from tests.test_a9_r7f import SOFAS_Q4, Summaries

GROSS_PROFIT = "Gross profit was $237,056.29."
Q2 = query("2025-04-01", "2025-06-30", analysis="category_summary")


def ask(missing):
    return PlanResponse([ToolCall("ask_back", {"missing": missing})])


async def follow_up(first, second, plans, drafts):
    provider = Drafts(list(drafts), plans=list(plans))
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    await graph.ainvoke({"question": first}, thread)
    return await graph.ainvoke({"question": second}, thread), provider


# -- E08: the period of the turn before ------------------------------------------


@pytest.mark.asyncio
async def test_e08_is_planned_with_the_period_of_the_turn_before():
    out, provider = await follow_up(
        "How did Sofas do in Q2 2025?",
        "Which products drove that?",
        [planned(Q2), ask("period"), planned(Q2)],
        [GROSS_PROFIT, GROSS_PROFIT],
    )
    assert out["plan_kind"] == "plan" and out["asked_again_replanned"] == 1
    asked = provider.plan_calls[2]["messages"][-1]["content"]
    assert PREVIOUS_PERIOD_NOTE.format("Q2 2025 against Q2 2024") in asked
    # Everything known goes with it: the category too.
    assert CATEGORY_KNOWN_NOTE.format("Sofas") in asked


@pytest.mark.asyncio
async def test_e08_asked_again_nothing_is_missing_runs_the_turn_before_again():
    out, provider = await follow_up(
        "How did Sofas do in Q2 2025?",
        "Which products drove that?",
        [planned(Q2), ask("period"), ask("period")],
        [GROSS_PROFIT, GROSS_PROFIT],
    )
    assert out["answer"] != PLAN_FAILED_ANSWER and len(provider.plan_calls) == 3
    assert out["rerun_after_question_back"] == 1 and out["plan_kind"] == "plan"
    # The turn before's own query, its comparison unchanged.
    assert [(p["period_start"], p["period_end"], p["compare_to"]) for p in out["plan"]] == [
        (Q2["period_start"], Q2["period_end"], Q2["compare_to"])
    ]


@pytest.mark.asyncio
async def test_s23_q3_after_q4_2025_is_q3_2025_never_asked():
    q4 = query("2025-10-01", "2025-12-31", analysis="category_summary")
    q3 = query("2025-07-01", "2025-09-30", analysis="category_summary")
    out, provider = await follow_up(
        "How did Sofas do in Q4 2025 vs Q4 2024?",
        "How are they doing in Q3?",
        [planned(q4), ask("period"), planned(q3)],
        [GROSS_PROFIT, GROSS_PROFIT],
    )
    assert out["answer"] != PERIOD_QUESTION and out["plan_kind"] == "plan"
    assert "Q3 2025" in provider.plan_calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize(
    ("question", "none"),
    [
        ("Which products drove that?", True),
        ("And units?", True),
        ("How are they doing in Q3?", False),
        ("What about the previous quarter?", False),
        ("And in 2024?", False),
        ("Same for March?", False),
    ],
)
def test_a_word_of_time(question, none):
    assert names_no_time(question) is none


def test_the_periods_of_the_turn_before():
    queries = [
        q("2025-04-01", "2025-06-30", analysis="category_summary"),
        q("2025-04-01", "2025-06-30", analysis="inventory_health"),
        q("2025-01-01", "2025-12-31", compare_to="none"),
    ]
    assert previous_periods(queries) == ["Q2 2025 against Q2 2024", "2025"]


# -- F08: a 10-K of another year -------------------------------------------------


@pytest.mark.parametrize(
    ("question", "year"),
    [
        ("What did Wayfair's 2023 10-K say about tariffs?", 2023),
        ("What does the FY2024 annual report say about competition?", 2024),
        ("Summarise the 10-K for fiscal 2022.", 2022),
        ("Wayfair's FY23 10-K risk factors", 2023),
        ("Wayfair's fiscal year 2024 Form 10-K", 2024),
        # The loaded report, or none named.
        ("What does the 2025 10-K say about tariffs?", None),
        ("What did the FY2025 10-K say?", None),
        ("Risk factors in the 10-K for 2025", None),
        ("What does the 10-K say about tariffs?", None),
        ("Sofas 2024 vs 2025, and what the 10-K says", None),
    ],
)
def test_the_year_of_the_report(question, year):
    assert other_10k_year(question) == year


@pytest.mark.asyncio
async def test_f08_gets_the_fixed_reply_without_a_search_or_a_model():
    provider = Drafts([], plans=[])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "What did Wayfair's 2023 10-K say about tariffs?"})
    assert out["answer"] == OTHER_10K_ANSWER.format(2023)
    assert provider.plan_calls == [] and provider.calls == []
    assert behaviour_ok("no_data", "answer", out["answer"])


# -- F09: sales in the best-sellers ----------------------------------------------


F09 = "Is the Sofas decline in Q4 2025 across all sofas or concentrated in the best-sellers?"
G02 = (
    "Were the Q4 2025 Sofas stockouts concentrated in the best-sellers or spread across the range?"
)


@pytest.mark.parametrize(
    ("question", "asks"),
    [
        (F09, True),
        ("Are Sofas sales mostly from best-sellers in Q4 2025?", True),
        ("Was the Q4 2025 revenue drop driven by top sellers?", True),
        (G02, False),
        ("How did Sofas do in Q4 2025?", False),
    ],
)
def test_a_question_on_where_sales_sit(question, asks):
    assert asks_best_seller_split(question) is asks


@pytest.mark.parametrize(
    "sentence",
    [
        # F09 on 7397427.
        "The out-of-stock increase is markedly larger for best-sellers than for other sofas, "
        "indicating the decline is more concentrated among the best-selling items.",
        "Best-sellers accounted for most of the revenue decline.",
        "The revenue drop came mostly from the best‑selling sofas.",
    ],
)
def test_sales_said_to_sit_in_the_best_sellers_go(sentence):
    answer = f"Net revenue fell 8.6%. {sentence}"
    assert strip_concentration_claims(answer) == ("Net revenue fell 8.6%.", 1)


@pytest.mark.parametrize(
    "sentence",
    [
        "The data cannot tell whether the decline is concentrated in the best-sellers.",
        "So we can’t tell from this data whether the decline is occurring across all "
        "sofas or is concentrated in the best‑selling models.",
        # A valid G02 answer: stockouts, not sales.
        "Stockouts were concentrated in best-sellers: 30.1% in Q4 2025 vs 14.3% in Q4 2024, "
        "against 17.1% vs 15.3% for the rest.",
        "In Q4 2025 the out-of-stock rate was higher for best-sellers than for the rest of "
        "the range, indicating the stockouts were concentrated in the best-sellers.",
    ],
)
def test_unsure_or_on_stockouts_stays(sentence):
    assert strip_concentration_claims(sentence) == (sentence, 0)


REVENUE = "Sofas net revenue was $838,616.01 in Q4 2025 against $917,292.99 in Q4 2024."
CLAIM = "The decline is more concentrated among the best-selling items."


async def f09(draft):
    plan = planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))
    provider = Drafts([draft], plans=[plan])
    graph = build_graph(provider, Summaries(SOFAS_Q4), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": F09})


@pytest.mark.asyncio
async def test_f09_the_fixed_line_and_no_claim():
    out = await f09(f"{REVENUE} {CLAIM}")
    assert BEST_SELLER_NOTE in out["answer"] and REVENUE in out["answer"]
    assert CLAIM not in out["answer"] and out["concentration_stripped"] == 1
    assert behaviour_ok("no_data", "answer", out["answer"])


@pytest.mark.asyncio
async def test_f09_nothing_left_the_fixed_line_is_the_answer():
    out = await f09(CLAIM)
    lines = [line for line in out["answer"].split("\n") if line.strip()]
    assert lines.count(BEST_SELLER_NOTE) == 1 and CLAIM not in out["answer"]


def test_the_fixed_line_is_read_by_its_set():
    sets = json.loads(PHRASES.read_text(encoding="utf-8"))["sets"]
    assert Phrases(sets=sets).matches("no_sales_split", BEST_SELLER_NOTE)


@pytest.mark.asyncio
async def test_a_name_the_catalog_does_not_hold_is_not_planned_again():
    out, provider = await follow_up(
        "How did Sofas do in Q4 2025?",
        "And how are recliners doing?",
        [planned(query("2025-10-01", "2025-12-31", analysis="category_summary")), ask("period")],
        [GROSS_PROFIT],
    )
    assert out["not_found"] == ["recliners"] and out["asked_again_replanned"] == 0
    assert len(provider.plan_calls) == 2
