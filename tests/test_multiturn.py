"""One thread, several turns (week3-plan §6): what each turn resets, what it
keeps, and the follow-up rule of the keyword classifier.

Offline: InMemorySaver for the checkpoint, FakeProvider for the plan and the
answer, FakeTools for the data. The milestone run of week3-plan §2 is replayed
here with scripted plans; day 5 runs it against Bedrock and DynamoDB.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import CAUSE_NOTE, build_graph, classify_intent
from app.agent.state import Intent
from app.llm.provider import PlanResponse, ToolCall, Usage
from app.llm.providers.fake import FakeProvider
from app.main import update_events
from app.tools.query_sales import ToolOutcome

Q1 = "How did Sofas net revenue in Q4 2025 compare with Q4 2024?"
Q2 = "Was inventory a factor?"
Q3 = "How does that compare with Area Rugs?"
Q4_2025 = {
    "period_start": "2025-10-01",
    "period_end": "2025-12-31",
    "compare_to": "same_period_last_year",
}
SOFAS_SUMMARY = {"analysis": "category_summary", "categories": ["Sofas"], **Q4_2025}
SOFAS_INVENTORY = {**SOFAS_SUMMARY, "analysis": "inventory_health"}
RUGS_INVENTORY = {**SOFAS_INVENTORY, "categories": ["Area Rugs"]}
DATA = {"tool": "query_sales", "category": "Sofas", "period": "Q4 2025", "simulated": True}
# No figures, so every answer passes the gate and the tests stay about state.
ANSWER = "Here is the inventory view for Sofas."
FORECAST_QUESTION = "Will Sofas sales be higher next quarter?"


def plan(*queries, usage=None):
    return PlanResponse(
        [ToolCall("submit_plan", {"queries": list(queries)})], usage=usage or Usage()
    )


class FakeTools:
    def __init__(self):
        self.calls = []

    async def run(self, queries):
        self.calls.append(queries)
        return [ToolOutcome(DATA, {"query_ids": ["qid"]}) for _ in queries]


def conversation(provider, tools=None):
    tools = tools if tools is not None else FakeTools()
    app = build_graph(provider, tools).compile(checkpointer=InMemorySaver())

    async def ask(question, thread="t"):
        return await app.ainvoke({"question": question}, {"configurable": {"thread_id": thread}})

    return ask, tools


@pytest.mark.asyncio
class TestWhatATurnResets:
    async def test_the_second_turn_may_regenerate_again(self):
        # Turn 1 spends its one regeneration. Before start_turn the count stayed
        # at 1, and turn 2 stripped sentences without a retry (§0.2).
        provider = FakeProvider(scripted="Revenue was 99999.", plans=[plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        await ask(Q1)
        out = await ask(Q1)
        assert len(provider.calls) == 4  # two answer attempts in each turn
        assert out["regeneration_attempts"] == 1

    async def test_a_refusal_shows_no_data_from_the_turn_before(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        first = await ask(Q1)
        assert first["tool_results"] == [DATA]
        out = await ask(FORECAST_QUESTION)
        assert out["refused"] is True
        assert out["tool_results"] == [] and out["citations"] == [] and out["plan"] == []

    async def test_usage_counts_this_turn_only(self):
        spent = Usage(input_tokens=100, output_tokens=20, cost_usd=0.001)
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY, usage=spent)])
        ask, _ = conversation(provider)
        await ask(Q1)
        out = await ask(Q1)
        answer_in = len(str(provider.calls[-1])) // 4  # what FakeProvider reports
        assert out["usage"]["model_calls"] == 2  # one plan, one answer
        assert out["usage"]["input_tokens"] == 100 + answer_in
        assert out["usage"]["cost_usd"] == pytest.approx(0.001)


@pytest.mark.asyncio
class TestWhatATurnKeeps:
    async def test_history_is_question_then_answer_per_turn(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        await ask(Q1)
        out = await ask(Q2)
        assert [(m.type, m.content) for m in out["messages"]] == [
            ("human", Q1),
            ("ai", ANSWER),
            ("human", Q2),
            ("ai", f"{CAUSE_NOTE}\n\n{ANSWER}"),  # Q2 asks for a factor (A9 (4a))
        ]

    async def test_the_planner_sees_the_turn_before(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        await ask(Q1)
        await ask(Q2)
        sent = provider.plan_calls[1]["messages"][1:]  # after the system prompt
        assert sent == [
            {"role": "user", "content": Q1},
            {"role": "assistant", "content": ANSWER},
            {"role": "user", "content": Q2},
        ]

    async def test_a_refusal_is_part_of_the_history(self):
        ask, _ = conversation(FakeProvider(scripted=ANSWER))
        out = await ask("What is the weather in Hanoi?")
        assert out["refused"] is True and out["intent"] == Intent.OUT_OF_SCOPE.value
        assert [m.type for m in out["messages"]] == ["human", "ai"]
        assert out["messages"][1].content == out["refusal_reason"]

    async def test_a_refused_forecast_or_call_is_not(self):
        # A8b (CM, 29/11): it is read for classifying the next turn
        # (pending_question), never by the planner or the answer.
        ask, _ = conversation(FakeProvider(scripted=ANSWER))
        out = await ask(FORECAST_QUESTION)
        assert out["refused"] is True and out["messages"] == []
        assert out["pending_question"] == FORECAST_QUESTION

    async def test_last_plan_is_what_the_model_asked_for_this_turn(self):
        provider = FakeProvider(
            scripted=ANSWER,
            plans=[plan(SOFAS_SUMMARY), plan(SOFAS_INVENTORY), plan(RUGS_INVENTORY)],
        )
        ask, _ = conversation(provider)
        await ask(Q1)
        second = await ask(Q2)
        assert second["plan_carried"] == [SOFAS_SUMMARY]
        assert second["last_plan"] == [SOFAS_INVENTORY]  # not a running total
        third = await ask(Q3)
        assert third["plan_carried"] == [SOFAS_INVENTORY]

    async def test_a_question_back_keeps_the_plan_it_follows(self):
        provider = FakeProvider(
            scripted=ANSWER,
            plans=[
                plan(SOFAS_SUMMARY),
                PlanResponse(text="Which category do you mean?"),
                PlanResponse(text="Which category do you mean?"),
                plan(RUGS_INVENTORY),
            ],
        )
        ask, _ = conversation(provider)
        await ask(Q1)
        # Asked back twice: the turn is a question back, and the plan it follows is kept.
        back = await ask("And the other one in Q4?")
        assert back["plan_kind"] == "clarify" and back["last_plan"] == [SOFAS_SUMMARY]
        out = await ask("Area Rugs")
        assert out["plan_carried"] == [SOFAS_SUMMARY]


@pytest.mark.asyncio
class TestFollowUpRule:
    async def test_the_milestone_conversation(self):
        provider = FakeProvider(
            scripted=ANSWER,
            plans=[plan(SOFAS_SUMMARY), plan(SOFAS_INVENTORY), plan(RUGS_INVENTORY)],
        )
        ask, tools = conversation(provider)
        first, second, third = [await ask(q) for q in (Q1, Q2, Q3)]
        assert (first["intent"], second["intent"]) == ("diagnostic", "inventory")
        # Q3 has no keyword: it takes Q2's intent instead of being refused.
        assert third["refused"] is False and third["intent_inherited"] is True
        assert third["intent"] == Intent.INVENTORY.value
        assert third["plan"] == [RUGS_INVENTORY, SOFAS_INVENTORY]
        assert [[q.categories[0] for q in run] for run in tools.calls] == [
            ["Sofas"],
            ["Sofas", "Sofas"],
            ["Area Rugs", "Sofas"],
        ]

    async def test_negative_control_the_same_question_alone_is_refused(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(RUGS_INVENTORY)])
        ask, tools = conversation(provider)
        out = await ask(Q3, thread="new")
        assert out["refused"] is True and out["intent"] == Intent.OUT_OF_SCOPE.value
        assert provider.plan_calls == [] and tools.calls == []

    async def test_refusals_are_checked_before_the_rule(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        await ask(Q1)
        out = await ask(FORECAST_QUESTION)
        assert out["refused"] is True and out["intent"] == Intent.FORECAST.value

    async def test_a_refused_turn_is_not_what_a_follow_up_continues(self):
        # A question of its own after the refusal continues the last answered
        # turn, not the forecast.
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY), plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        await ask(Q1)
        await ask(FORECAST_QUESTION)
        out = await ask("How did Area Rugs do in Q4 2025?")
        assert out["refused"] is False and out["intent"] == Intent.DIAGNOSTIC.value

    async def test_a_bare_follow_up_to_a_refused_forecast_is_refused(self):
        # A8b (CM, 29/11): "And for Area Rugs?" after "Will Sofas
        # sales be higher next quarter?" asks the same forecast for rugs. Until
        # A8b it continued Q1 and was answered.
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        ask, _ = conversation(provider)
        await ask(Q1)
        await ask(FORECAST_QUESTION)
        out = await ask("And for Area Rugs?")
        assert out["refused"] is True and out["intent"] == Intent.FORECAST.value

    async def test_the_price_of_the_rule(self):
        # Any keyword-free question in a thread with an in-scope turn reaches
        # the planner - off-topic ones too - which answers with a question back
        # rather than the refusal text. One extra model call, no figures: the
        # planner cannot run a query that is not a sales query.
        provider = FakeProvider(
            scripted=ANSWER, plans=[plan(SOFAS_SUMMARY), PlanResponse(text="Which category?")]
        )
        ask, tools = conversation(provider)
        await ask(Q1)
        out = await ask("What is the weather in Hanoi?")
        assert out["refused"] is False and out["plan_kind"] == "clarify"
        assert len(tools.calls) == 1


class TestStems:
    @pytest.mark.parametrize(
        "question,expected",
        [
            ("Sofas declined in Q4", Intent.DIAGNOSTIC),  # refused on 16/11
            ("Which categories dropped in December?", Intent.DIAGNOSTIC),
            ("Units increased for rugs", Intent.DIAGNOSTIC),
            ("Show the trends for lamps", Intent.DIAGNOSTIC),
            ("List the underperforming SKUs", Intent.ASSORTMENT),
            ("Which items were delisted?", Intent.ASSORTMENT),
        ],
    )
    def test_inflected_forms_route(self, question, expected):
        assert classify_intent({"question": question})["intent"] == expected.value

    def test_refusal_words_were_not_widened(self):
        # `expect` is a refusal word; widening it would refuse questions about
        # results against expectations, which are diagnostic.
        assert classify_intent({"question": "Sofas sales came in below expected"}) == {
            "intent": Intent.DIAGNOSTIC.value,
            "refused": False,
        }


class TestStartTurnEvents:
    def test_the_reset_is_not_sent_as_a_plan_or_an_answer(self):
        events = update_events("start_turn", {"plan": [], "answer": "", "plan_kind": ""})
        assert [e.split("\n")[0] for e in events] == ["event: node"]
