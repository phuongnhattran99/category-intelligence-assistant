"""Graph behaviour tests.

Runs entirely offline against FakeProvider: no AWS account, no network, no cost.
That is deliberate — the test suite must stay runnable while Bedrock is blocked
and must never bill the project to run CI.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.agent.state import Intent
from app.llm.providers.fake import FakeProvider


def compile_graph(provider, checkpointer=None):
    return build_graph(provider).compile(checkpointer=checkpointer)


@pytest.mark.asyncio
class TestRefusals:
    async def test_forecast_is_refused_before_any_tool_runs(self):
        provider = FakeProvider(scripted="Revenue will be 5000 next quarter.")
        app = compile_graph(provider)

        out = await app.ainvoke({"question": "What will laptop revenue be next quarter?"})

        assert out["refused"] is True
        assert out["intent"] == Intent.FORECAST.value
        # The decisive assertion: the model was never called, so it had no
        # opportunity to produce a forecast the system would have to suppress.
        assert provider.calls == []

    async def test_decision_request_is_refused(self):
        provider = FakeProvider(scripted="Yes, delist it.")
        app = compile_graph(provider)

        out = await app.ainvoke({"question": "Should we delist SKU A1?"})

        assert out["refused"] is True
        assert out["intent"] == Intent.DECISION.value

    async def test_off_topic_is_refused(self):
        app = compile_graph(FakeProvider())
        out = await app.ainvoke({"question": "What is the weather in Hanoi?"})
        assert out["intent"] == Intent.OUT_OF_SCOPE.value

    async def test_forecast_wins_over_diagnostic_wording(self):
        # Mentions revenue (diagnostic) but asks for a projection. Must refuse.
        app = compile_graph(FakeProvider())
        out = await app.ainvoke({"question": "Will revenue grow next quarter?"})
        assert out["intent"] == Intent.FORECAST.value


@pytest.mark.asyncio
class TestRouting:
    @pytest.mark.parametrize(
        "question,expected",
        [
            ("Why did laptop revenue decline this quarter?", Intent.DIAGNOSTIC),
            ("Show the 20 worst SKUs by GMROI", Intent.ASSORTMENT),
            ("What is our price index on KVI items?", Intent.PRICING),
            ("Which SKUs have days of supply over 90?", Intent.INVENTORY),
        ],
    )
    async def test_in_scope_intents_route_through(self, question, expected):
        app = compile_graph(FakeProvider(scripted="No data available."))
        out = await app.ainvoke({"question": question})
        assert out["intent"] == expected.value
        assert out.get("refused") is False


@pytest.mark.asyncio
class TestNumericGate:
    async def test_grounded_answer_passes_first_time(self):
        provider = FakeProvider(scripted="Revenue was 45231 for the period.")
        app = compile_graph(provider)

        out = await app.ainvoke(
            {
                "question": "Why did revenue decline?",
                "tool_results": [{"revenue": 45231}],
            }
        )

        assert out["answer"] == "Revenue was 45231 for the period."
        assert out["traceability_rate"] == 1.0
        assert len(provider.calls) == 1

    async def test_fabricated_number_triggers_one_regeneration(self):
        # Always returns an ungrounded figure, so the graph must retry once and
        # then fall back to removing the sentence rather than looping.
        provider = FakeProvider(scripted="Revenue was 99999 for the period.")
        app = compile_graph(provider)

        out = await app.ainvoke(
            {
                "question": "Why did revenue decline?",
                "tool_results": [{"revenue": 45231}],
            }
        )

        assert len(provider.calls) == 2, "expected exactly one regeneration attempt"
        assert "99999" not in out["answer"]
        assert out["ungrounded_count"] == 1

    async def test_regeneration_prompt_tells_the_model_what_went_wrong(self):
        provider = FakeProvider(scripted="Revenue was 99999.")
        app = compile_graph(provider)

        await app.ainvoke({"question": "Why?", "tool_results": [{"revenue": 1}]})

        second_attempt_system = provider.calls[1][0]["content"]
        assert "not in the tool results" in second_attempt_system


@pytest.mark.asyncio
class TestCheckpointing:
    async def test_state_survives_across_invocations_on_one_thread(self):
        # InMemorySaver here; DynamoDBSaver in deployment. The graph must not
        # care which, which is what this test pins.
        app = compile_graph(FakeProvider(scripted="No data available."), InMemorySaver())
        config = {"configurable": {"thread_id": "t-1"}}

        await app.ainvoke({"question": "Why did revenue decline?"}, config)
        state = await app.aget_state(config)

        assert state.values["intent"] == Intent.DIAGNOSTIC.value

    async def test_separate_threads_do_not_share_state(self):
        app = compile_graph(FakeProvider(scripted="No data available."), InMemorySaver())

        await app.ainvoke(
            {"question": "What is our price index?"}, {"configurable": {"thread_id": "a"}}
        )
        await app.ainvoke(
            {"question": "Which SKUs are out of stock?"}, {"configurable": {"thread_id": "b"}}
        )

        a = await app.aget_state({"configurable": {"thread_id": "a"}})
        b = await app.aget_state({"configurable": {"thread_id": "b"}})

        assert a.values["intent"] == Intent.PRICING.value
        assert b.values["intent"] == Intent.INVENTORY.value
