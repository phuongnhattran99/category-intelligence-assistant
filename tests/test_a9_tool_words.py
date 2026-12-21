"""No tools, no "data provided" in an answer; nothing on a figure a fixed line covers."""

import pytest

from app.agent.graph import FIXED_TOPICS_NOTE, build_graph
from app.agent.validators import tool_words
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_no_sales import NoSales
from tests.test_a9_periods import FULL, Stock, planned, query

P12 = "What were days of supply for Christmas Decorations in January 2024?"


@pytest.mark.parametrize(
    ("answer", "found"),
    [
        ("The tool results show 75.2 days.", ["tool results"]),
        ("The tool only provides aggregate figures.", ["tool"]),
        ("The data provided has no split by product.", ["The data provided"]),
        ("Based on the provided figures, units fell.", ["provided figures"]),
        ("Kitchen Utensils & Tools sold 120 units.", []),
        ("Days of supply was 75.2 days.", []),
    ],
)
def test_tool_words(answer, found):
    assert tool_words(answer, CATALOG.names) == found


async def ask(drafts, question="Sofas days of supply in Q4 2025?"):
    provider = Drafts(list(drafts), plans=[planned(query("2025-10-01", "2025-12-31"))])
    graph = build_graph(provider, Stock(FULL), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question}), provider


@pytest.mark.asyncio
async def test_written_again_once():
    out, provider = await ask(
        ["The tool results show days of supply of 75.2 days.", "Days of supply was 75.2 days."]
    )
    assert len(provider.calls) == 2 and "tool" not in out["answer"].casefold()
    assert out["tool_words_rewritten"] == 1 and out["tool_words_left"] == 0


@pytest.mark.asyncio
async def test_still_there_the_answer_stays_and_is_counted():
    drafts = ["The tool results show 75.2 days.", "The tool shows 75.2 days."]
    out, provider = await ask(drafts)
    assert len(provider.calls) == 2 and "75.2" in out["answer"]
    assert out["tool_words_rewritten"] == 1 and out["tool_words_left"] == 1


@pytest.mark.asyncio
async def test_p12_writer_is_told_a_fixed_line_covers_days_of_supply():
    window = ("2024-01-01", "2024-01-31")
    plan = planned({**query(*window, compare_to="none"), "categories": ["Christmas Decorations"]})
    provider = Drafts(["12.5% of other products were out of stock."], plans=[plan])
    out = (
        await build_graph(provider, NoSales(), catalog=CATALOG).compile().ainvoke({"question": P12})
    )
    written = provider.calls[0][1]["content"]
    assert written.endswith(
        f"{FIXED_TOPICS_NOTE}days of supply of Christmas Decorations in January 2024."
    )
    assert out["fixed_topics"] == ["days of supply of Christmas Decorations in January 2024"]


@pytest.mark.asyncio
async def test_a_recited_prompt_is_not_counted_as_tool_words():
    from app.agent.graph import ANSWER_PROMPT

    recited = f"Days of supply was 75.2 days. {ANSWER_PROMPT}"
    out, provider = await ask([recited])
    assert len(provider.calls) == 1 and out["tool_words_rewritten"] == 0
    assert out["tool_words_left"] == 0 and "tool" not in out["answer"].casefold()
