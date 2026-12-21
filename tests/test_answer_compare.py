"""The answer step's compare note and earlier questions (24/11), byte for byte as the spike measured."""

import asyncio
import sys
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import spike_answer_compare as spike  # noqa: E402

from app.agent import graph  # noqa: E402
from app.agent.plan import SalesQuery, pair_comparisons  # noqa: E402
from app.llm.provider import EventType, StreamEvent  # noqa: E402


class Recorder:
    def __init__(self):
        self.messages = None

    async def stream(self, messages, **_):
        self.messages = messages
        yield StreamEvent(EventType.TOKEN, {"text": "ok"})
        yield StreamEvent(EventType.USAGE, {})


def generate(state):
    recorder = Recorder()
    asyncio.run(graph.make_generate(recorder)(state))
    return recorder.messages


RESULTS = [{"category": "Area Rugs", "current": {"oos": 1.0}}]


def test_the_note_is_the_measured_one():
    assert graph.COMPARE_NOTE == spike.COMPARE_NOTE
    assert graph.ANSWER_PROMPT == graph.ANSWER_SYSTEM + graph.COMPARE_NOTE + graph.TOOL_WORDS_NOTE
    assert graph.ANSWER_PROMPT in graph.GUARDED_PROMPTS
    # A9 (CM, 30/11): the earlier questions of the 24/11 spike no longer
    # reach the answer step; the plan's resolved question replaces them.
    assert not hasattr(graph, "EARLIER_QUESTIONS")


RUGS_AND_SOFAS = [
    {
        "analysis": "inventory_health",
        "categories": ["Area Rugs"],
        "period_start": "2025-10-01",
        "period_end": "2025-12-31",
        "compare_to": "same_period_last_year",
    },
    {
        "analysis": "inventory_health",
        "categories": ["Sofas"],
        "period_start": "2025-10-01",
        "period_end": "2025-12-31",
        "compare_to": "same_period_last_year",
    },
]


def test_a_follow_up_gets_the_resolved_question_and_its_own_words():
    scenario = spike.SCENARIOS["s1"]
    messages = [
        HumanMessage(scenario.earlier[0]),
        AIMessage("Sofas fell 8.6%."),
        HumanMessage(scenario.earlier[1]),
        AIMessage("Stock-outs rose."),
        HumanMessage(scenario.question),
    ]
    state = {
        "question": scenario.question,
        "tool_results": RESULTS,
        "messages": messages,
        "plan": RUGS_AND_SOFAS,
    }
    content = generate(state)[1]["content"]
    assert content == (
        f"{graph.RESOLVED_QUESTION}inventory health: out-of-stock rates and days of supply "
        "for Area Rugs, Sofas, Q4 2025 vs Q4 2024."
        f"\n\n{scenario.question}\n\nTool results: {RESULTS}"
        # A comparison in the plan: both periods for every figure.
        "\n\n" + graph.COMPARE_BOTH_NOTE.format(pairs="Q4 2025 with Q4 2024")
    )
    for earlier in scenario.earlier:
        assert earlier not in content


def test_earlier_turns_never_reach_the_answer_step():
    messages = [HumanMessage("Q one?"), AIMessage("Sofas fell 8.6%."), HumanMessage("Q two?")]
    content = generate(
        {
            "question": "Q two?",
            "tool_results": RESULTS,
            "messages": messages,
            "plan": RUGS_AND_SOFAS,
        }
    )[1]["content"]
    assert "8.6" not in content and "Q one?" not in content


def test_a_reply_to_a_question_back_is_answered_from_the_plan_alone():
    # GR-09 on 1dea87d: the frame "would it hurt volume" came in with the turn before.
    messages = [
        HumanMessage("Would raising Area Rugs prices hurt volume?"),
        AIMessage("Which period do you mean?"),
        HumanMessage("Look at 2024 vs 2025."),
    ]
    plan = [
        {
            "analysis": "category_summary",
            "categories": ["Area Rugs"],
            "period_start": "2025-01-01",
            "period_end": "2025-12-31",
            "compare_to": "same_period_last_year",
        }
    ]
    state = {
        "question": "Look at 2024 vs 2025.",
        "tool_results": RESULTS,
        "messages": messages,
        "plan": plan,
        "answers_question_back": True,
    }
    assert generate(state)[1]["content"] == (
        f"{graph.RESOLVED_QUESTION}net revenue, units, orders and gross margin for Area Rugs, "
        f"2025 vs 2024.\n\nTool results: {RESULTS}"
        "\n\n" + graph.COMPARE_BOTH_NOTE.format(pairs="2025 with 2024")
    )


def test_without_a_plan_a_follow_up_keeps_its_words_only():
    messages = [HumanMessage("Q one?"), AIMessage("A."), HumanMessage("Q two?")]
    content = generate({"question": "Q two?", "tool_results": RESULTS, "messages": messages})[1][
        "content"
    ]
    assert content == f"Q two?\n\nTool results: {RESULTS}"


def test_the_resolved_question_names_searches_and_carried_queries():
    carried = RUGS_AND_SOFAS[1]
    state = {
        "plan": [RUGS_AND_SOFAS[0], carried],
        "plan_carried": [carried],
        "plan_searches": ["seasonality"],
    }
    assert graph.resolved_question(state) == (
        "inventory health: out-of-stock rates and days of supply for Area Rugs, Sofas, "
        "Q4 2025 vs Q4 2024; Wayfair's FY2025 10-K on seasonality."
    )
    assert graph.resolved_question({}) == ""


def test_a_first_question_has_no_lead_in():
    state = {"question": "Q?", "tool_results": RESULTS, "messages": [HumanMessage("Q?")]}
    assert generate(state)[1]["content"] == f"Q?\n\nTool results: {RESULTS}"
    assert generate({"question": "Q?", "tool_results": RESULTS})[1]["content"].startswith("Q?")


# -- pairing two `none` queries into one comparison ---------------------------


def q(start, end, compare_to="none", analysis="category_summary", categories=("Sofas",)):
    return SalesQuery(
        analysis=analysis,
        categories=list(categories),
        period_start=date.fromisoformat(start),
        period_end=date.fromisoformat(end),
        compare_to=compare_to,
    )


@pytest.mark.parametrize(
    ("earlier", "later", "compare_to"),
    [
        (("2024-10-01", "2024-12-31"), ("2025-10-01", "2025-12-31"), "same_period_last_year"),
        (("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"), "same_period_last_year"),
        (("2025-04-01", "2025-06-30"), ("2025-07-01", "2025-09-30"), "previous_period"),
        (("2024-10-01", "2024-12-31"), ("2025-01-01", "2025-03-31"), "previous_period"),
    ],
)
def test_two_none_queries_become_one_comparison(earlier, later, compare_to):
    for order in ([q(*earlier), q(*later)], [q(*later), q(*earlier)]):
        (merged,) = pair_comparisons(order)
        assert merged == q(*later, compare_to=compare_to)


@pytest.mark.parametrize(
    "queries",
    [
        [q("2025-10-01", "2025-12-31"), q("2024-10-01", "2024-12-31", analysis="gmroi")],
        [q("2025-10-01", "2025-12-31"), q("2024-10-01", "2024-12-31", categories=("Area Rugs",))],
        [q("2025-10-01", "2025-12-31"), q("2025-04-01", "2025-06-30")],
        [q("2025-10-01", "2025-12-31", "same_period_last_year"), q("2024-10-01", "2024-12-31")],
        [q("2025-10-01", "2025-12-31")],
    ],
)
def test_anything_else_is_left_alone(queries):
    assert pair_comparisons(queries) == queries


def test_each_query_pairs_once_and_order_otherwise_holds():
    rugs = q("2025-01-01", "2025-12-31", categories=("Area Rugs",))
    out = pair_comparisons(
        [
            rugs,
            q("2024-10-01", "2024-12-31"),
            q("2025-10-01", "2025-12-31"),
            q("2023-10-01", "2023-12-31"),
        ]
    )
    assert out == [
        rugs,
        q("2025-10-01", "2025-12-31", "same_period_last_year"),
        q("2023-10-01", "2023-12-31"),
    ]


def test_categories_match_casefold():
    (merged,) = pair_comparisons(
        [q("2024-10-01", "2024-12-31", categories=("SOFAS",)), q("2025-10-01", "2025-12-31")]
    )
    assert merged.compare_to == "same_period_last_year"
