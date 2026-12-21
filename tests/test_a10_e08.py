"""E08: a follow-up asked back with nothing left to ask runs the turn before's
queries again."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import PLAN_FAILED_ANSWER, PRODUCT_NOTE, build_graph
from tests.test_a8 import CATALOG, Drafts, Sales
from tests.test_a9_periods import planned, query
from tests.test_a9_r7h import ask

DRAFT = "Gross profit was $237,056.29."
NIGHTSTANDS_Q2 = {
    **query("2025-04-01", "2025-06-30", analysis="category_summary", compare_to="none"),
    "categories": ["Nightstands"],
}  # noqa: E501
THREAD = {"configurable": {"thread_id": "t"}}


async def _two(first, second, plans, drafts=(DRAFT, DRAFT), tools=None):
    provider = Drafts(list(drafts), plans=list(plans))
    graph = build_graph(provider, tools or Sales(), catalog=CATALOG).compile(
        checkpointer=InMemorySaver()
    )
    await graph.ainvoke({"question": first}, THREAD)
    return await graph.ainvoke({"question": second}, THREAD), provider


# -- E08 ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e08_runs_the_turn_before_again_with_the_product_line():
    out, provider = await _two(
        "How did Nightstands do in Q2 2025?",
        "Which products drove that?",
        [planned(NIGHTSTANDS_Q2), ask("period"), ask("period")],
    )
    assert out["rerun_after_question_back"] == 1 and out["answer"] != PLAN_FAILED_ANSWER
    # The same query, its comparison unchanged: none.
    (q,) = out["plan"]
    assert (q["categories"], q["period_start"], q["compare_to"]) == (
        ["Nightstands"],
        "2025-04-01",
        "none",
    )
    assert PRODUCT_NOTE in out["answer"]
    assert not any(w in out["answer"].lower() for w in ("best-selling", "top-selling", "sku"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second",
    ["Which products drove Area Rugs in Q2 2025?", "Which products drove that in Q3 2025?"],
)
async def test_a_new_category_or_period_is_not_run_again(second):
    out, _ = await _two(
        "How did Nightstands do in Q2 2025?",
        second,
        [planned(NIGHTSTANDS_Q2), ask("period"), ask("period")],
    )
    assert out["rerun_after_question_back"] == 0


@pytest.mark.asyncio
async def test_after_a_refusal_nothing_is_run_again():
    out, _ = await _two(
        "What will Nightstands revenue be next quarter?",
        "Which products drove that?",
        [ask("period"), ask("period")],
    )
    assert out["rerun_after_question_back"] == 0


@pytest.mark.asyncio
async def test_s24_keeps_its_not_found_reply():
    loveseats = {
        **query("2025-10-01", "2025-12-31", analysis="category_summary"),
        "categories": ["Loveseats"],
    }  # noqa: E501
    out, _ = await _two(
        "How did Sofas do in Q4 2025?",
        "What about loveseats?",
        [
            planned(query("2025-10-01", "2025-12-31", analysis="category_summary")),
            planned(loveseats),
        ],
    )
    assert out["rerun_after_question_back"] == 0 and "loveseats" in out["answer"].lower()
