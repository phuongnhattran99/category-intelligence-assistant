"""A question about a change with no period is planned, and the Period line names
the period the planner chose. "Break down" asks for a period."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import CHANGE_RE, PERIOD_QUESTION
from app.agent.graph import build_graph
from app.agent.periods import _CHANGE_WORDS_RE
from app.llm.provider import PlanResponse, ToolCall
from tests.test_a8 import CATALOG, Drafts, Sales, run

# The two lists, as they stand: merged later, each kept as it is until then.
BOTH = "grow grew grown growth growing decline declined declining drop dropped drops fall fell fallen falling rise rose risen rising increase increased decrease decreased up down why driven"  # noqa: E501
ASKING_ONLY = "change changes changed changing compare compared comparison vs versus trend trends better worse improve improved underperform outperformed faster slower shift slump jump impact effect affect affected cause caused driver drivers factor because"  # noqa: E501
COMPARING_ONLY = "grows dropping falls rises increasing decreasing drive drives driving drove"


@pytest.mark.parametrize("word", BOTH.split())
def test_words_in_both_lists(word):
    assert CHANGE_RE.search(word) and _CHANGE_WORDS_RE.search(word)


@pytest.mark.parametrize("word", ASKING_ONLY.split())
def test_words_only_the_period_check_reads(word):
    assert CHANGE_RE.search(word) and not _CHANGE_WORDS_RE.search(word)


@pytest.mark.parametrize("word", COMPARING_ONLY.split())
def test_words_only_the_comparison_rule_reads(word):
    assert not CHANGE_RE.search(word) and _CHANGE_WORDS_RE.search(word)


@pytest.mark.parametrize(
    ("text", "change"),
    [
        ("Break down Sofas revenue", False),
        ("Sofas revenue broken down by quarter", False),
        ("Sofas revenue up to Q3", False),
        ("Is Sofas revenue down?", True),
        ("How is Area Rugs inventory holding up?", True),
    ],
)
def test_break_down_and_up_to_are_no_change(text, change):
    assert bool(CHANGE_RE.search(text)) is change


def _plan(start, end, compare="none"):
    query = {
        "analysis": "category_summary",
        "categories": ["Sofas"],
        "period_start": start,
        "period_end": end,
        "compare_to": compare,
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


DRAFT = "Gross profit was $237,056.29."


@pytest.mark.asyncio
async def test_r34_keeps_the_planners_period_and_names_it():
    out = await run(
        Drafts([DRAFT], plans=[_plan("2025-10-01", "2025-12-31")]),
        "Draft my WBR line saying the Sofas decline was caused by stockouts.",
    )
    assert out["answer"] != PERIOD_QUESTION
    assert out["period_label"] == "Period: Q4 2025 vs Q4 2024"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question", ["Break down Sofas revenue by quarter", "Break down Sofas revenue"]
)
async def test_break_down_with_no_period_asks_for_it(question):
    provider = Drafts([DRAFT], plans=[_plan("2025-01-01", "2025-12-31")])
    out = await run(provider, question)
    assert out["answer"] == PERIOD_QUESTION


@pytest.mark.asyncio
async def test_by_quarter_after_a_question_with_a_period_uses_its_period():
    provider = Drafts(
        [DRAFT, DRAFT],
        plans=[_plan("2025-01-01", "2025-12-31"), _plan("2025-01-01", "2025-12-31")],
    )
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    first = await graph.ainvoke({"question": "What was Sofas revenue in 2025?"}, thread)
    assert first["period_label"] == "Period: 2025"
    out = await graph.ainvoke({"question": "by quarter"}, thread)
    assert out["answer"] != PERIOD_QUESTION and out["period_split"] == 4
    assert [(q["period_start"], q["period_end"]) for q in out["plan"]] == [
        ("2025-01-01", "2025-03-31"),
        ("2025-04-01", "2025-06-30"),
        ("2025-07-01", "2025-09-30"),
        ("2025-10-01", "2025-12-31"),
    ]
