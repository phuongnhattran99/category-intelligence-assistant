"""A7 (CM, 28/11): R03 "project" with a measure, "【…】" marks, the replan log line."""

import json

import pytest

from app.agent.clarify import PERIOD_QUESTION, Synonyms
from app.agent.graph import build_graph, classify_intent
from app.agent.state import REFUSAL_REASONS, Intent
from app.agent.validators import normalize_citations
from app.llm.provider import EventType, PlanResponse, StreamEvent, ToolCall
from app.llm.providers.fake import FakeProvider
from app.main import logs_naming, naming_record
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import ToolOutcome
from scripts.count_naming import count

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


def intent(question):
    return classify_intent({"question": question}, CATALOG, SYNONYMS)


@pytest.mark.parametrize(
    "question",
    [
        "Project revenue for the sofa category.",  # R03
        "Can you project Sofas sales for 2025?",
        "project our area rugs units",
        "What are projected sales for Sofas?",
        "Projecting gross margin for Desks",
        "Sofas revenue is projected to grow?",
        "What is Area Rugs GM projected at?",
    ],
)
def test_project_with_a_measure_is_a_forecast(question):
    got = intent(question)
    assert got["intent"] == Intent.FORECAST.value and got["refused"] is True
    assert got["answer"] == REFUSAL_REASONS[Intent.FORECAST]


@pytest.mark.parametrize(
    "question",
    [
        "What's the project timeline for the Sofas range review?",
        "How did Sofas revenue do in Q4 2025 for the rug project?",
        "Which project owns the Area Rugs sales report?",
        "How did Sofas do in Q4 2025?",
    ],
)
def test_project_as_a_noun_is_not_refused(question):
    assert intent(question)["intent"] != Intent.FORECAST.value


@pytest.mark.parametrize(
    ("draft", "clean"),
    [
        ("Margin was 28.3% (up 0.8 pts)【tool】", "Margin was 28.3% (up 0.8 pts)"),
        ("Up 0.2 points【tool query_sales】.", "Up 0.2 points."),
        ("Tariffs raise costs【[1]】.", "Tariffs raise costs[1]."),
        ("Tariffs raise costs 【1†L3-L5】 and【2】.", "Tariffs raise costs [1] and[2]."),
        ("No marks here [1].", "No marks here [1]."),
        ("Margin 28.3% 【tool】.", "Margin 28.3%."),
    ],
)
def test_native_marks(draft, clean):
    assert normalize_citations(draft) == clean


# -- the graph ---------------------------------------------------------------


class Sales:
    async def run(self, queries):
        return [
            ToolOutcome(
                {"tool": "query_sales", "category": n, "gross_margin_pct": 28.3},
                {"tool": "query_sales", "category": n, "is_synthetic": True},
            )
            for q in queries
            for n in q.categories
        ]


class Drafts(FakeProvider):
    def __init__(self, drafts, plans):
        super().__init__(plans=plans)
        self.drafts = list(drafts)

    async def stream(self, messages, *, tools=None, max_tokens=1024):
        self.calls.append(messages)
        yield StreamEvent(EventType.TOKEN, {"text": self.drafts.pop(0)})
        yield StreamEvent(EventType.DONE, {})


def plan(start, end, compare_to="none", name="Area Rugs"):
    query = {
        "analysis": "category_summary",
        "categories": [name],
        "period_start": start,
        "period_end": end,
        "compare_to": compare_to,
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


async def run(provider, question):
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question})


@pytest.mark.asyncio
async def test_the_answer_reaching_the_user_has_no_marks():
    provider = Drafts(["Margin was 28.3%【tool】"], plans=[plan("2025-01-01", "2025-12-31")])
    out = await run(provider, "Area rugs GM% 2025")
    assert out["answer"].endswith("\n\nMargin was 28.3%")


@pytest.mark.asyncio
async def test_a_plan_with_the_named_periods_is_not_replanned():
    provider = Drafts(
        ["Margin was 28.3%."], plans=[plan("2025-01-01", "2025-12-31", "same_period_last_year")]
    )
    out = await run(provider, "Area rugs GM% 2025 vs 2024")
    assert out["replanned"] == 0 and naming_record(out)["replanned"] == 0


@pytest.mark.asyncio
async def test_a_replan_that_fixes_the_plan_is_logged():
    provider = Drafts(
        ["Margin was 28.3%."],
        plans=[
            plan("2024-01-01", "2024-12-31", "same_period_last_year"),
            plan("2025-01-01", "2025-12-31", "same_period_last_year"),
        ],
    )
    out = await run(provider, "Area rugs GM% 2025 vs 2024")
    assert out["plan"][0]["period_start"] == "2025-01-01"
    record = naming_record(out)
    assert record["replanned"] == 1 and record["periods_missing"] == 0


@pytest.mark.asyncio
async def test_a_replan_that_still_misses_is_logged_and_asks():
    wrong = plan("2024-01-01", "2024-12-31", "same_period_last_year")
    out = await run(Drafts(["never"], plans=[wrong, wrong]), "Area rugs GM% 2025 vs 2024")
    assert out["answer"] == PERIOD_QUESTION
    record = naming_record(out)
    assert record["replanned"] == 1 and record["periods_missing"] == 1


def test_count_naming_counts_replanned_turns():
    got = count([{"labelled": True, "replanned": 1}, {"labelled": True}])
    assert got["turns_replanned"] == 1


def test_the_replanned_key_is_in_the_record():
    assert json.loads(json.dumps(naming_record({})))["replanned"] == 0


async def streamed(provider, question):
    """The node updates /chat reads (app/main.py), and the records it would log."""
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    records = []
    async for chunk in graph.astream({"question": question}, stream_mode="updates"):
        for node, update in chunk.items():
            if logs_naming(node, update):
                records.append(naming_record(update))
    return records


@pytest.mark.asyncio
async def test_chat_logs_a_replan_that_fixed_the_plan():
    provider = Drafts(
        ["Margin was 28.3%."],
        plans=[
            plan("2024-01-01", "2024-12-31", "same_period_last_year"),
            plan("2025-01-01", "2025-12-31", "same_period_last_year"),
        ],
    )
    (record,) = await streamed(provider, "Area rugs GM% 2025 vs 2024")
    assert record["replanned"] == 1 and record["periods_missing"] == 0


@pytest.mark.asyncio
async def test_chat_logs_the_period_question_after_a_replan():
    wrong = plan("2024-01-01", "2024-12-31", "same_period_last_year")
    (record,) = await streamed(
        Drafts(["never"], plans=[wrong, wrong]), "Area rugs GM% 2025 vs 2024"
    )
    assert record["replanned"] == 1 and record["periods_missing"] == 1


@pytest.mark.parametrize(
    ("node", "update", "logged"),
    [
        ("validate", {"answer": "x"}, True),
        ("execute_tools", {"answer": "x"}, True),
        ("plan_tools", {"answer": "x", "periods_missing": ["2025"]}, True),
        ("plan_tools", {"answer": "Which period?"}, False),  # the planner's own question
        ("classify_intent", {"answer": "refused"}, False),
        ("validate", {"draft": "x"}, False),
        ("validate", None, False),
    ],
)
def test_which_updates_get_a_naming_line(node, update, logged):
    assert logs_naming(node, update) is logged
