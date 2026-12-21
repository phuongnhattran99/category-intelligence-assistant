"""BedrockProvider against a stub client: no AWS, no cost.

What is pinned here is what the spikes found about this model on Bedrock, so a
change that undoes one of those findings fails a test rather than a demo:
the stream opens with an empty text delta; reasoning arrives before the answer
and must never reach the reader; botocore must send one request per attempt;
and a retry after the first answer token would repeat text.
"""

import pytest
from botocore.exceptions import ClientError, EventStreamError, ReadTimeoutError

from app.config import Settings
from app.llm.provider import EventType, LLMProvider, Planner, ToolSpec
from app.llm.providers.bedrock import BedrockProvider, make_client, to_converse
from app.llm.providers.openai_compat import OpenAICompatProvider

MESSAGES = [
    {"role": "system", "content": "Answer from the figures given."},
    {"role": "user", "content": "How did Sofas do?"},
]
TOOL = ToolSpec("submit_plan", "Submit the plan.", {"type": "object", "properties": {}})


def client_error(code, operation="ConverseStream"):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, operation)


def stream_error(code):
    return EventStreamError({"Error": {"Code": code, "Message": "x"}}, "ConverseStream")


def delta(**fields):
    return {"contentBlockDelta": {"contentBlockIndex": 0, "delta": fields}}


ANSWER_EVENTS = [
    {"messageStart": {"role": "assistant"}},
    delta(text=""),  # the empty first delta seen in every spike run
    delta(reasoningContent={"text": "The figures show a fall of 8.6%."}),
    delta(text="Sofas net revenue "),
    delta(text="fell 8.6%."),
    {"messageStop": {"stopReason": "end_turn"}},
    {"metadata": {"usage": {"inputTokens": 1000, "outputTokens": 200}}},
]


class FakeStream:
    def __init__(self, events, error=None):
        self._events, self._error = events, error
        self.closed = False

    def __iter__(self):
        yield from self._events
        if self._error:
            raise self._error

    def close(self):
        self.closed = True


class StubClient:
    """Plays a script: each call takes the next outcome, an exception or a result."""

    def __init__(self, stream_outcomes=(), converse_outcomes=()):
        self._stream = list(stream_outcomes)
        self._converse = list(converse_outcomes)
        self.stream_requests, self.converse_requests, self.streams = [], [], []

    def converse_stream(self, **request):
        self.stream_requests.append(request)
        outcome = self._stream.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        self.streams.append(outcome)
        return {"stream": outcome}

    def converse(self, **request):
        self.converse_requests.append(request)
        outcome = self._converse.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def provider(client, **kwargs):
    sleeps = []

    async def no_sleep(seconds):
        sleeps.append(seconds)

    made = BedrockProvider(client, "openai.gpt-oss-120b-1:0", sleep=no_sleep, **kwargs)
    made.sleeps = sleeps
    return made


async def collect(gen):
    return [event async for event in gen]


class TestMessages:
    def test_system_goes_apart_and_same_role_turns_are_joined(self):
        system, turns = to_converse(
            [
                {"role": "system", "content": "a"},
                {"role": "user", "content": "q1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": " "},
                {"role": "assistant", "content": "r"},
            ]
        )
        assert system == [{"text": "a"}]
        assert turns == [
            {"role": "user", "content": [{"text": "q1\n\nq2"}]},
            {"role": "assistant", "content": [{"text": "r"}]},
        ]

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "tool", "content": "x"}],
            [{"role": "assistant", "content": "x"}],
            [{"role": "user", "content": ["x"]}],
            [{"role": "system", "content": "only a system prompt"}],
        ],
    )
    def test_rejects_what_converse_would(self, messages):
        with pytest.raises(ValueError):
            to_converse(messages)


@pytest.mark.asyncio
class TestStream:
    async def test_only_answer_text_reaches_the_reader(self):
        events = await collect(provider(StubClient([FakeStream(ANSWER_EVENTS)])).stream(MESSAGES))
        tokens = [e.data["text"] for e in events if e.type is EventType.TOKEN]
        assert tokens == ["Sofas net revenue ", "fell 8.6%."]
        assert all("figures show" not in t for t in tokens)  # reasoning never leaks
        usage = next(e.data for e in events if e.type is EventType.USAGE)
        assert usage["input_tokens"] == 1000 and usage["output_tokens"] == 200
        assert usage["cost_usd"] == pytest.approx((1000 * 0.15 + 200 * 0.60) / 1e6)
        done = events[-1]
        assert done.type is EventType.DONE
        assert done.data["stop_reason"] == "end_turn"
        assert done.data["reasoning_chars"] > 0

    async def test_request_has_no_tools_and_the_flat_effort_field(self):
        client = StubClient([FakeStream(ANSWER_EVENTS)])
        await collect(provider(client).stream(MESSAGES, max_tokens=512))
        request = client.stream_requests[0]
        assert "toolConfig" not in request
        assert request["system"] == [{"text": "Answer from the figures given."}]
        assert request["inferenceConfig"] == {"maxTokens": 512}
        assert request["additionalModelRequestFields"] == {"reasoning_effort": "low"}

    async def test_default_effort_sends_no_field(self):
        client = StubClient([FakeStream(ANSWER_EVENTS)])
        await collect(provider(client, answer_effort="default").stream(MESSAGES))
        assert "additionalModelRequestFields" not in client.stream_requests[0]

    async def test_refuses_tools(self):
        with pytest.raises(ValueError):
            await collect(provider(StubClient()).stream(MESSAGES, tools=[{"name": "x"}]))

    async def test_retries_a_throttle_before_the_first_token(self):
        client = StubClient([client_error("ThrottlingException"), FakeStream(ANSWER_EVENTS)])
        made = provider(client)
        events = await collect(made.stream(MESSAGES))
        assert len(client.stream_requests) == 2
        assert len(made.sleeps) == 1
        assert [e.type for e in events].count(EventType.TOKEN) == 2
        assert EventType.ERROR not in [e.type for e in events]

    async def test_retries_an_error_inside_the_stream_before_any_text(self):
        reasoning_only = FakeStream(ANSWER_EVENTS[:3], error=stream_error("throttlingException"))
        client = StubClient([reasoning_only, FakeStream(ANSWER_EVENTS)])
        events = await collect(provider(client).stream(MESSAGES))
        assert len(client.stream_requests) == 2
        assert reasoning_only.closed
        assert [e.data["text"] for e in events if e.type is EventType.TOKEN] == [
            "Sofas net revenue ",
            "fell 8.6%.",
        ]

    async def test_never_retries_after_the_first_token(self):
        broken = FakeStream(ANSWER_EVENTS[:4], error=stream_error("throttlingException"))
        client = StubClient([broken, FakeStream(ANSWER_EVENTS)])
        seen = []
        with pytest.raises(EventStreamError):
            async for event in provider(client).stream(MESSAGES):
                seen.append(event)
        assert len(client.stream_requests) == 1
        assert seen[-1].type is EventType.ERROR
        assert seen[-1].data["after_first_token"] is True
        assert [e.data["text"] for e in seen if e.type is EventType.TOKEN] == ["Sofas net revenue "]

    async def test_does_not_retry_a_bad_request(self):
        client = StubClient([client_error("ValidationException")])
        with pytest.raises(ClientError):
            await collect(provider(client).stream(MESSAGES))
        assert len(client.stream_requests) == 1

    async def test_retries_a_read_timeout_before_the_first_token(self):
        client = StubClient([ReadTimeoutError(endpoint_url="x"), FakeStream(ANSWER_EVENTS)])
        await collect(provider(client).stream(MESSAGES))
        assert len(client.stream_requests) == 2

    async def test_gives_up_after_max_attempts(self):
        client = StubClient([client_error("ThrottlingException")] * 3)
        made = provider(client, max_attempts=3)
        seen = []
        with pytest.raises(ClientError):
            async for event in made.stream(MESSAGES):
                seen.append(event)
        assert len(client.stream_requests) == 3
        assert seen[-1].data["attempts"] == 3

    async def test_stopping_early_closes_the_stream(self):
        stream = FakeStream(ANSWER_EVENTS)
        gen = provider(StubClient([stream])).stream(MESSAGES)
        async for event in gen:
            if event.type is EventType.TOKEN:
                break
        await gen.aclose()
        assert stream.closed


PLAN_RESPONSE = {
    "output": {
        "message": {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "Need Sofas Q4."}}},
                {
                    "toolUse": {
                        "toolUseId": "t1",
                        "name": "submit_plan",
                        "input": {"queries": []},
                    }
                },
            ],
        }
    },
    "stopReason": "tool_use",
    "usage": {"inputTokens": 600, "outputTokens": 160},
}


@pytest.mark.asyncio
class TestPlan:
    async def test_maps_the_tool_and_parses_the_call(self):
        client = StubClient(converse_outcomes=[PLAN_RESPONSE])
        result = await provider(client).plan(MESSAGES, tools=[TOOL], max_tokens=2048)
        request = client.converse_requests[0]
        assert request["toolConfig"] == {
            "tools": [
                {
                    "toolSpec": {
                        "name": "submit_plan",
                        "description": "Submit the plan.",
                        "inputSchema": {"json": TOOL.parameters},
                    }
                }
            ]
        }
        assert request["additionalModelRequestFields"] == {"reasoning_effort": "low"}
        assert request["inferenceConfig"] == {"maxTokens": 2048}
        assert client.stream_requests == []  # the plan never streams (D1)
        assert [(c.name, c.arguments, c.call_id) for c in result.tool_calls] == [
            ("submit_plan", {"queries": []}, "t1")
        ]
        assert result.text == ""
        assert result.stop_reason == "tool_use"
        assert result.usage.cost_usd == pytest.approx((600 * 0.15 + 160 * 0.60) / 1e6)

    async def test_plan_and_answer_efforts_are_separate(self):
        client = StubClient([FakeStream(ANSWER_EVENTS)], [PLAN_RESPONSE])
        made = provider(client, plan_effort="medium", answer_effort="default")
        await made.plan(MESSAGES, tools=[TOOL])
        await collect(made.stream(MESSAGES))
        assert client.converse_requests[0]["additionalModelRequestFields"] == {
            "reasoning_effort": "medium"
        }
        assert "additionalModelRequestFields" not in client.stream_requests[0]

    async def test_text_without_a_tool_call(self):
        text_only = {
            "output": {"message": {"content": [{"text": "Which category do you mean?"}]}},
            "stopReason": "end_turn",
            "usage": {},
        }
        result = await provider(StubClient(converse_outcomes=[text_only])).plan(
            MESSAGES, tools=[TOOL]
        )
        assert result.tool_calls == []
        assert result.text == "Which category do you mean?"

    async def test_retries_a_throttle(self):
        client = StubClient(
            converse_outcomes=[
                client_error("ThrottlingException", "Converse"),
                PLAN_RESPONSE,
            ]
        )
        await provider(client).plan(MESSAGES, tools=[TOOL])
        assert len(client.converse_requests) == 2

    async def test_needs_a_tool(self):
        with pytest.raises(ValueError):
            await provider(StubClient()).plan(MESSAGES, tools=[])


class TestWiring:
    def test_client_sends_one_request_per_attempt(self):
        # `max_attempts: 1` would send two (found 16/11).
        client = make_client("us-west-2", read_timeout=30.0)
        assert client.meta.config.retries == {
            "mode": "standard",
            "total_max_attempts": 1,
        }
        assert client.meta.config.connect_timeout == 3
        assert client.meta.config.read_timeout == 30.0
        assert client.meta.region_name == "us-west-2"

    def test_settings_reach_the_provider(self):
        settings = Settings(
            _env_file=None,
            llm_provider="bedrock",
            plan_reasoning_effort="medium",
            answer_reasoning_effort="default",
            llm_max_attempts=2,
        )
        made = BedrockProvider.from_settings(settings)
        assert (made.plan_effort, made.answer_effort, made.max_attempts) == (
            "medium",
            "default",
            2,
        )
        assert (made.price_in_per_1m, made.price_out_per_1m) == (0.15, 0.60)

    def test_build_provider_wires_bedrock(self):
        from app.main import build_provider

        made = build_provider(Settings(_env_file=None, llm_provider="bedrock"))
        assert isinstance(made, BedrockProvider)
        assert isinstance(made, LLMProvider) and isinstance(made, Planner)

    def test_a_provider_without_plan_is_not_a_planner(self):
        assert not isinstance(OpenAICompatProvider(), Planner)

    @pytest.mark.asyncio
    async def test_forgetting_plan_fails_loudly(self):
        class Forgetful(Planner):
            pass

        with pytest.raises(NotImplementedError):
            await Forgetful().plan([], tools=[TOOL])


@pytest.mark.asyncio
class TestHealth:
    async def test_no_credentials_is_not_ready(self):
        assert await provider(StubClient(), has_credentials=lambda: False).health() is False

    async def test_a_failing_check_is_not_ready(self):
        def boom():
            raise RuntimeError("no profile")

        assert await provider(StubClient(), has_credentials=boom).health() is False

    async def test_credentials_present_is_ready(self):
        assert await provider(StubClient(), has_credentials=lambda: True).health() is True
