"""Question backs the code writes: a thing not in the catalog first; the company goes to the 10-K."""

import pytest

from app.agent.clarify import PERIOD_QUESTION, Synonyms
from app.agent.graph import asks_company_alone, build_graph
from app.agent.notfound import CLOSING_QUESTION, unknown_subjects
from app.llm.provider import PlanResponse, ToolCall
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import FULL, Stock

SYNONYMS = Synonyms.load()


def ask_back(missing="period"):
    return PlanResponse([ToolCall("ask_back", {"missing": missing})])


async def ask(question, plans):
    provider, tools = Drafts(["never shown"], plans=plans), Stock(FULL)
    graph = build_graph(provider, tools, catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question}), provider, tools


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["period", "category"])
async def test_s15_says_not_found_before_asking(missing):
    out, provider, tools = await ask("How are recliners doing?", [ask_back(missing)])
    answer = out["answer"]
    assert answer.startswith('No category named "Recliners".')
    assert answer.index(CLOSING_QUESTION) < answer.index(PERIOD_QUESTION)
    assert tools.queries == [] and provider.calls == []


@pytest.mark.asyncio
async def test_d12_is_searched_in_the_10k_not_asked_for_a_period():
    question = "Who does Wayfair consider its competitors?"
    out, provider, tools = await ask(question, [ask_back()])
    assert out["answer"] != PERIOD_QUESTION
    assert out["plan_searches"] == [question] and tools.queries == []


@pytest.mark.asyncio
# A 10-K of another year gets its fixed reply instead (test_a9_r7h).
@pytest.mark.parametrize("question", ["How are Sofas doing?", "How are we doing?"])
async def test_a_period_or_a_category_still_gets_the_period_question(question):
    out, _, _ = await ask(question, [ask_back()])
    assert out["answer"] == PERIOD_QUESTION


@pytest.mark.parametrize(
    ("question", "names"),
    [
        ("How are recliners doing?", ["recliners"]),
        ("How did loveseats do in Q4 2025?", ["loveseats"]),
        ("How are dressers doing?", []),
        ("How is Wayfair doing?", []),
        ("How are the markets doing?", []),
        ("How is Target doing?", []),
        ("How is Perigold doing?", []),
        ("How are our promotions doing?", []),
    ],
)
def test_unknown_subjects(question, names):
    assert unknown_subjects(question, CATALOG, SYNONYMS) == names


@pytest.mark.parametrize(
    ("question", "alone"),
    [
        ("Who does Wayfair consider its competitors?", True),
        ("How is Wayfair doing?", True),
        ("How many physical retail stores did Wayfair operate at the end of 2025?", True),
        ("What was cost of goods sold as a percentage of net revenue in 2025?", True),
        ("In which quarter does Wayfair usually see its highest sales volume?", True),
        ("How did cash flow from operating activities change in 2025?", True),
        ("What was cost of goods sold for Sofas in 2025?", False),
        ("What did Wayfair say in its 2023 10-K?", False),
        ("How did Wayfair Sofas do?", False),
        ("Who are our competitors?", False),
    ],
)
def test_asks_company_alone(question, alone):
    assert asks_company_alone(question, CATALOG, SYNONYMS) is alone


@pytest.mark.asyncio
async def test_d03_asked_back_for_a_category_is_searched_in_the_10k():
    question = "How many physical retail stores did Wayfair operate at the end of 2025?"
    out, _, tools = await ask(question, [ask_back("category")])
    assert out["plan_searches"] == [question] and tools.queries == []


@pytest.mark.parametrize(
    ("question", "names"),
    [
        ("Sofas Q4 sales YoY, $ and units?", ["Sofas"]),
        ("In which quarter does Wayfair usually see its highest sales volume?", []),
        ("Were the Q4 2025 Sofas stockouts concentrated in the best-sellers or spread across the range?", ["Sofas"]),
        ("How did Wayfair's furniture sales do in 2025?", ["Furniture"]),
        ("How did the Sale category do in 2025?", ["Sale"]),
        ("Ranges revenue in 2025?", ["Ranges"]),
    ],
)  # fmt: skip
def test_everyday_words_are_not_categories(question, names):
    assert [c.name for c in CATALOG.mentions(question)] == names
