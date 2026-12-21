"""Nothing the code knows is asked back; F10 scored by topic; the scorer reads plain characters."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import CATEGORY_QUESTION, FALLBACK_CLARIFICATION, PERIOD_QUESTION
from app.agent.graph import (
    CATEGORY_KNOWN_NOTE,
    PERIOD_KNOWN_NOTE,
    PLAN_FAILED_ANSWER,
    _ask_only_what_is_missing,
    build_graph,
)
from app.agent.periods import names_a_valid_period
from app.llm.provider import PlanResponse, ToolCall
from eval.run import PHRASES
from eval.score import Phrases, said_together, squash
from tests.test_a8 import CATALOG, Drafts, Sales
from tests.test_a9_periods import planned, query


def ask(missing):
    return PlanResponse([ToolCall("ask_back", {"missing": missing})])


SOFAS_Q4 = planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))
GROSS_PROFIT = "Gross profit was $237,056.29."


async def turn(question, plans, drafts=(GROSS_PROFIT,)):
    provider = Drafts(list(drafts), plans=list(plans))
    out = (
        await build_graph(provider, Sales(), catalog=CATALOG)
        .compile()
        .ainvoke({"question": question})
    )
    return out, provider


# -- the reply about to go out decides -----------------------------------------


@pytest.mark.asyncio
async def test_e08_under_another_code_is_planned_again():
    first = planned(query("2025-04-01", "2025-06-30", analysis="category_summary"))
    provider = Drafts([GROSS_PROFIT, GROSS_PROFIT], plans=[first, ask("ambiguous_category"), first])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "e08"}}
    await graph.ainvoke({"question": "How did Sofas do in Q2 2025?"}, thread)
    out = await graph.ainvoke({"question": "Which products drove that?"}, thread)
    assert out["plan_kind"] == "plan" and out["asked_again_replanned"] == 1
    assert CATEGORY_KNOWN_NOTE.format("Sofas") in provider.plan_calls[2]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_a_period_the_question_names_is_not_asked_for():
    out, provider = await turn("How did Sofas do in Q4 2025?", [ask("period"), SOFAS_Q4])
    assert out["plan_kind"] == "plan" and out["asked_again_replanned"] == 1
    assert PERIOD_KNOWN_NOTE.format("Q4 2025") in provider.plan_calls[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_s36_a_season_keeps_its_question_on_the_period():
    question = "How much Area Rugs stock did we carry going into the 2024 holidays?"
    out, provider = await turn(question, [ask("period")])
    # The code asks before the planner is called; never planned again.
    assert out["answer"] == PERIOD_QUESTION and out["asked_again_replanned"] == 0
    assert len(provider.plan_calls) <= 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "missing", "answer"),
    [
        # Both known: nothing to ask, so the plan-failed reply.
        ("How did Sofas do in Q4 2025?", "category", PLAN_FAILED_ANSWER),
        ("How did Sofas do in Q4 2025?", "period", PLAN_FAILED_ANSWER),
        # Only what is missing is asked.
        ("How are Sofas doing?", "category", PERIOD_QUESTION),
        ("How did we do in Q4 2025?", "period", CATEGORY_QUESTION),
    ],
)
async def test_asked_again_only_what_is_missing(question, missing, answer):
    out, provider = await turn(question, [ask(missing), ask(missing)], drafts=())
    assert out["answer"] == answer and len(provider.plan_calls) == 2


@pytest.mark.parametrize(
    ("reply", "category", "period", "sent"),
    [
        (CATEGORY_QUESTION, True, False, PERIOD_QUESTION),
        (CATEGORY_QUESTION, True, True, PLAN_FAILED_ANSWER),
        (PERIOD_QUESTION, False, True, CATEGORY_QUESTION),
        (FALLBACK_CLARIFICATION, True, True, PLAN_FAILED_ANSWER),
        (FALLBACK_CLARIFICATION, False, False, FALLBACK_CLARIFICATION),
        (CATEGORY_QUESTION, False, True, CATEGORY_QUESTION),
        (PERIOD_QUESTION, True, False, PERIOD_QUESTION),
    ],
)
def test_ask_only_what_is_missing(reply, category, period, sent):
    assert _ask_only_what_is_missing(reply, category, period) == sent


@pytest.mark.parametrize(
    ("question", "valid"),
    [
        ("How did Sofas do in Q4 2025?", True),
        ("Sofas in March 2024", True),
        ("How much Area Rugs stock did we carry going into the 2024 holidays?", False),
        ("Sofas over the 2025 holiday season", False),
        ("How did Sofas do in 2023?", False),
        ("How are Sofas doing?", False),
    ],
)
def test_a_valid_period(question, valid):
    assert names_a_valid_period(question) is valid


# -- F10 by topic, and plain characters for every check of the scorer ------------


NO_BREAKDOWN = json.loads(PHRASES.read_text(encoding="utf-8"))["sets"]["no_breakdown"]


@pytest.mark.parametrize(
    "answer",
    [
        "The data provided does not show sub-category results for Living Room Furniture.",
        # Written on 972b334 and earlier, before the app made hyphens plain.
        "The data does not show any sub‑category figures for Living Room Furniture.",
        "I don’t have sub‑category data for Living Room Furniture.",
        "No sub-category data were returned, so I can't determine which declined the most.",
        "The results are not broken down below Living Room Furniture.",
    ],
)
def test_f10_passes_on_its_topic(answer):
    assert said_together(answer, NO_BREAKDOWN["together"])


@pytest.mark.parametrize(
    "answer",
    [
        "Which category do you mean? Name it as the catalog does, for example Sofas.",
        # The topic and a negation in different sentences.
        "Here is the sub-category view. Units did not change.",
        "Living Room Furniture net revenue fell 4.2 %.",
    ],
)
def test_f10_fails_without_it(answer):
    assert not said_together(answer, NO_BREAKDOWN["together"])


def test_a_topic_set_is_read_through_phrases():
    phrases = Phrases(sets={"no_breakdown": NO_BREAKDOWN})
    assert phrases.matches("no_breakdown", "No sub‑category data were returned.")


def test_the_scorer_reads_plain_characters():
    assert squash("days‑of‑supply figure, can’t") == "days-of-supply figure, can't"
