"""A follow-up the planner could not plan runs the previous turn's queries again."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import Synonyms
from app.agent.graph import PLAN_FAILED_ANSWER, _asks_nothing_new, build_graph, finalize
from app.agent.periods import asks_nothing_new
from app.agent.plan import SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from app.tools.catalog import CategoryCatalog
from tests.test_a8 import Drafts, Sales

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()
GMROI_2025 = {
    "analysis": "gmroi",
    "categories": ["Sofas"],
    "period_start": "2025-01-01",
    "period_end": "2025-12-31",
    "compare_to": "same_period_last_year",
}
QUERIES = [SalesQuery.model_validate(GMROI_2025)]
# Text and no plan, twice: the planner's "invalid".
NO_PLAN = [PlanResponse([], text="GMROI improved."), PlanResponse([], text="It did.")]


class Ran(Sales):
    def __init__(self):
        self.ran = []

    async def run(self, queries):
        self.ran.append([q.model_dump(mode="json") for q in queries])
        return await super().run(queries)


def submit(*queries):
    return PlanResponse([ToolCall("submit_plan", {"queries": list(queries)})])


async def two_turns(second, plans, drafts=("Sofas gross profit was $237,056.29.",) * 2):
    sales = Ran()
    provider = Drafts(list(drafts), plans=[submit(GMROI_2025), *plans])
    graph = build_graph(provider, sales, catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    await graph.ainvoke({"question": "What was GMROI for Sofas in 2025?"}, thread)
    return await graph.ainvoke({"question": second}, thread), sales


@pytest.mark.asyncio
async def test_e05_the_previous_queries_run_again():
    out, sales = await two_turns("Is that better than 2024?", NO_PLAN)
    assert out["previous_plan_rerun"] == 1 and out["plan_kind"] == "plan"
    assert sales.ran == [[GMROI_2025], [GMROI_2025]]
    assert out["answer"].startswith("Category: Sofas") and "237,056.29" in out["answer"]


@pytest.mark.asyncio
async def test_a_new_category_is_not_answered_with_the_old_one():
    out, sales = await two_turns("What about Area Rugs?", NO_PLAN)
    assert out["previous_plan_rerun"] == 0 and out["answer"] == PLAN_FAILED_ANSWER
    assert len(sales.ran) == 1


@pytest.mark.asyncio
async def test_a_question_back_with_nothing_left_to_ask_runs_them_again():
    # Asked back twice, and code knows the category and the period: the
    # plan-failed reply would go out, so the previous queries run again.
    out, sales = await two_turns("Is that better?", [PlanResponse([], text="Which period?")])
    assert out["previous_plan_rerun"] == 0 and out["rerun_after_question_back"] == 1
    assert out["plan_kind"] == "plan" and sales.ran == [[GMROI_2025], [GMROI_2025]]


@pytest.mark.asyncio
async def test_a_question_back_on_a_new_category_stays_one():
    asked = [PlanResponse([], text="Which period?")] * 2
    out, sales = await two_turns("What about Area Rugs?", asked)
    assert out["rerun_after_question_back"] == 0 and out["plan_kind"] == "clarify"
    assert len(sales.ran) == 1


@pytest.mark.parametrize(
    ("state", "kept"),
    [
        ({"plan_kind": "plan", "plan": [GMROI_2025]}, [GMROI_2025]),
        ({"plan_kind": "plan", "plan": []}, []),
        ({"plan_kind": "plan", "plan": [GMROI_2025], "refused": True}, []),
        ({"plan_kind": "clarify", "plan": []}, []),
        ({"plan_kind": "documents", "plan": []}, []),
        ({"plan_kind": "not_found", "plan": [GMROI_2025]}, []),
        ({"plan_kind": "", "refused": True}, []),
    ],
)
def test_only_a_turn_answered_from_queries_is_kept(state, kept):
    assert finalize(state)["last_queries"] == kept


@pytest.mark.parametrize(
    ("question", "new"),
    [
        ("Is that better than 2024?", False),
        ("Is that good?", False),
        ("And 2025 vs 2024?", False),
        # A period outside the queries' periods and those compared.
        ("Is that better than 2023?", True),
        ("And Q4 2025?", True),
        ("How about January 2025?", True),
        ("Is that better than last year?", True),
        ("What about the holidays?", True),
        # A figure the queries do not return.
        ("What about revenue?", True),
        ("And the stock?", True),
    ],
)
def test_what_the_previous_queries_cover(question, new):
    assert asks_nothing_new(question, QUERIES) is not new


@pytest.mark.parametrize(
    ("question", "new"),
    [
        ("Is that better than 2024?", False),
        ("Is that better for Sofas?", False),
        ("What about Area Rugs?", True),
        ("What about couches?", True),
    ],
)
def test_a_category_the_previous_queries_do_not_name(question, new):
    assert _asks_nothing_new(question, QUERIES, CATALOG, SYNONYMS) is not new


def test_nothing_to_run_again():
    assert _asks_nothing_new("Is that better than 2024?", [], CATALOG, SYNONYMS) is False
