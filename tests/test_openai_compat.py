"""Tests for the OpenAI-compatible provider.

The SSE parser is tested without a server. Every awkward case here was
observed in the wild: the usage chunk with an empty choices list, keep-alive
blanks, a malformed chunk mid-stream, and servers that never send usage at all.
A parser that crashes on any of them loses an answer the model already paid to
produce.
"""

import pytest

from app.llm.provider import EventType
from app.llm.providers.openai_compat import OpenAICompatProvider, lm_studio, ollama


async def aiter(lines: list[str]):
    for line in lines:
        yield line


def chunk(content: str) -> str:
    return 'data: {"choices":[{"delta":{"content":"' + content + '"},"index":0}]}'


@pytest.fixture
def provider():
    return OpenAICompatProvider(
        base_url="http://localhost:1234/v1",
        model="test-model",
        price_in_per_1m=1.0,
        price_out_per_1m=2.0,
    )


async def collect(provider, lines):
    return [e async for e in provider._parse_sse(aiter(lines))]


class TestParsing:
    async def test_tokens_in_order(self, provider):
        events = await collect(provider, [chunk("Hello"), chunk(" world"), "data: [DONE]"])
        text = "".join(e.data["text"] for e in events if e.type is EventType.TOKEN)
        assert text == "Hello world"

    async def test_done_event_always_last(self, provider):
        events = await collect(provider, [chunk("x"), "data: [DONE]"])
        assert events[-1].type is EventType.DONE

    async def test_blank_and_keepalive_lines_ignored(self, provider):
        events = await collect(provider, ["", "   ", ": keep-alive", chunk("x"), "data: [DONE]"])
        tokens = [e for e in events if e.type is EventType.TOKEN]
        assert len(tokens) == 1

    async def test_malformed_chunk_does_not_abort_the_stream(self, provider):
        events = await collect(
            provider, [chunk("a"), "data: {not json", chunk("b"), "data: [DONE]"]
        )
        text = "".join(e.data["text"] for e in events if e.type is EventType.TOKEN)
        assert text == "ab"

    async def test_usage_chunk_with_empty_choices(self, provider):
        # This shape crashes any parser that indexes choices[0] first.
        lines = [
            chunk("hi"),
            'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}',
            "data: [DONE]",
        ]
        events = await collect(provider, lines)
        usage = [e for e in events if e.type is EventType.USAGE]
        assert len(usage) == 1
        assert usage[0].data["input_tokens"] == 10
        assert usage[0].data["output_tokens"] == 5

    async def test_cost_is_computed_from_configured_prices(self, provider):
        lines = [
            'data: {"choices":[],"usage":{"prompt_tokens":1000000,"completion_tokens":1000000}}',
            "data: [DONE]",
        ]
        events = await collect(provider, lines)
        usage = next(e for e in events if e.type is EventType.USAGE)
        assert usage.data["cost_usd"] == pytest.approx(3.0)  # 1.0 in + 2.0 out

    async def test_usage_event_emitted_even_when_server_omits_it(self, provider):
        # Ollama does not always send usage. Downstream must never have to ask.
        events = await collect(provider, [chunk("hi"), "data: [DONE]"])
        usage = [e for e in events if e.type is EventType.USAGE]
        assert len(usage) == 1
        assert usage[0].data["input_tokens"] == 0

    async def test_tool_call_delta_surfaces(self, provider):
        lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            '"function":{"name":"query_sales","arguments":"{\\"sku\\":"}}]}}]}',
            "data: [DONE]",
        ]
        events = await collect(provider, lines)
        starts = [e for e in events if e.type is EventType.TOOL_START]
        assert starts[0].data["name"] == "query_sales"

    async def test_stream_with_no_content_still_terminates(self, provider):
        events = await collect(provider, ["data: [DONE]"])
        assert [e.type for e in events] == [EventType.USAGE, EventType.DONE]


class TestFactories:
    def test_lm_studio_defaults_to_port_1234(self):
        assert lm_studio().base_url == "http://localhost:1234/v1"

    def test_ollama_defaults_to_port_11434(self):
        assert ollama().base_url == "http://localhost:11434/v1"

    def test_trailing_slash_is_normalised(self):
        p = OpenAICompatProvider(base_url="http://localhost:1234/v1/")
        assert p.base_url == "http://localhost:1234/v1"


class TestHealth:
    async def test_unreachable_server_is_not_ready(self):
        # Nothing listening on this port: health must return False, not raise,
        # or /ready turns a down model server into a 500.
        p = OpenAICompatProvider(base_url="http://localhost:9/v1")
        assert await p.health() is False
