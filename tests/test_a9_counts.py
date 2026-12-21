"""The log line and the answer event count the whole turn, not only the last node."""

import json

import pytest

from app.agent.graph import build_graph
from app.main import naming_record, node_outputs
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_no_sales import NoSales
from tests.test_a9_periods import FULL, GR11, Stock, planned, query
from tests.test_a9_point3 import EMPTY
from tests.test_a9_point3 import Stock as Stocks

Q4 = ("2025-10-01", "2025-12-31")


async def stream(question, plans, tools, drafts=("Days of supply was 75.2 days.",)):
    """The naming lines and the answer event's payload, as /chat sends them."""
    provider = Drafts(list(drafts), plans=plans)
    graph = build_graph(provider, tools, catalog=CATALOG).compile()
    turn, records, answer, last = {}, [], None, {}
    async for chunk in graph.astream({"question": question}, stream_mode="updates"):
        for node, update in chunk.items():
            record, events = node_outputs(node, update, turn)
            if record is not None:
                records.append(record)
            for event in events:
                if event.startswith("event: answer"):
                    answer = json.loads(event.split("data: ", 1)[1])
            if update and "answer" in update:
                last = update
    return records, answer, last


@pytest.mark.asyncio
async def test_a_widened_point_is_counted():
    records, answer, last = await stream(
        GR11, [planned(query("2025-12-31", "2025-12-31"))], Stock(FULL)
    )
    assert records[-1]["point_widened"] == 1 and answer["point_widened"] == 1
    # The answer node's own update does not carry it: what was counted before.
    assert naming_record(last)["point_widened"] == 0


@pytest.mark.asyncio
async def test_going_into_is_counted():
    question = "What was Sofas days of supply going into Q4 2025?"
    records, answer, _ = await stream(
        question, [planned(query(*Q4, compare_to="none"))], Stock(FULL)
    )
    assert records[-1]["going_into_shifted"] == 1 and answer["going_into_shifted"] == 1


@pytest.mark.asyncio
async def test_short_windows_are_counted():
    short = planned(query("2025-12-31", "2025-12-31"))
    records, answer, _ = await stream(
        "Sofas days of supply on 31 Dec 2025?", [short, short], Stock(FULL)
    )
    assert records[-1]["short_windows"] == 2 and records[-1]["replanned"] == 1
    assert answer["short_windows"] == 2


@pytest.mark.asyncio
async def test_an_empty_result_planned_again_is_counted():
    plan = planned(query(*Q4, compare_to="none"))
    records, answer, _ = await stream(
        "Sofas days of supply Q4 2025?", [plan, plan], Stocks(EMPTY, FULL)
    )
    assert records[-1]["empty_result"] == 1 and records[-1]["empty_confirmed"] == 0
    assert answer["empty_result"] == 1


@pytest.mark.asyncio
async def test_an_empty_result_confirmed_is_counted():
    plan = planned(query(*Q4, compare_to="none"))
    records, answer, _ = await stream(
        "Sofas days of supply Q4 2025?", [plan, plan], Stocks(EMPTY, EMPTY)
    )
    assert records[-1]["empty_result"] == 1 and records[-1]["empty_confirmed"] == 1
    assert answer["empty_confirmed"] == 1


@pytest.mark.asyncio
async def test_no_sales_is_counted():
    window = ("2024-01-01", "2024-01-31")
    plan = planned({**query(*window, compare_to="none"), "categories": ["Christmas Decorations"]})
    question = "What were days of supply for Christmas Decorations in January 2024?"
    records, answer, _ = await stream(
        question, [plan], NoSales(), drafts=("12.5% of other products were out of stock.",)
    )
    assert records[-1]["no_sales_line"] == 1 and answer["no_sales_line"] == 1


@pytest.mark.asyncio
async def test_a_rewrite_for_tool_words_is_counted():
    drafts = ("The tool results show 75.2 days.", "Days of supply was 75.2 days.")
    plan = planned(query(*Q4, compare_to="none"))
    records, answer, _ = await stream("Sofas days of supply Q4 2025?", [plan], Stock(FULL), drafts)
    assert records[-1]["tool_words_rewritten"] == 1 and records[-1]["tool_words_left"] == 0
    assert answer["tool_words_rewritten"] == 1


@pytest.mark.asyncio
async def test_a_rewrite_for_an_inference_is_counted():
    drafts = ("Stockouts drove the 75.2 days.", "Days of supply was 75.2 days.")
    plan = planned(query(*Q4, compare_to="none"))
    records, answer, _ = await stream("Sofas days of supply Q4 2025?", [plan], Stock(FULL), drafts)
    assert records[-1]["advice_rewritten"] == 1 and records[-1]["advice_kind"] == "C"
    assert answer["advice_rewritten"] == 1


@pytest.mark.asyncio
async def test_one_line_per_answer_and_a_plain_turn_counts_nothing():
    plan = planned(query(*Q4, compare_to="none"))
    records, answer, _ = await stream("Sofas days of supply Q4 2025?", [plan], Stock(FULL))
    assert len(records) == 1
    counted = ("point_widened", "going_into_shifted", "short_windows", "empty_result",
               "empty_confirmed", "no_sales_line", "tool_words_rewritten", "advice_rewritten")  # fmt: skip
    assert all(records[0][k] == 0 for k in counted) and all(answer[k] == 0 for k in counted)
