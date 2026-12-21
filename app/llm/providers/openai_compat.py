"""Provider for any OpenAI-compatible chat completions endpoint.

Covers LM Studio (port 1234), Ollama (port 11434), vLLM, and — because Bedrock
exposes an OpenAI-compatible endpoint — Bedrock itself. One implementation,
several backends, selected by base_url.

This exists so development continues while the Bedrock token quota is zero. It
is not throwaway: the same class is how the project satisfies the job
description's "integrate LLM providers ... with streaming, retries and cost
controls" without being tied to a single vendor.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.llm.provider import EventType, LLMProvider, StreamEvent, Usage

logger = logging.getLogger(__name__)

# Errors worth retrying: a transient network fault or an upstream 429/5xx.
# A 400 means the request itself is wrong, and retrying it just wastes time.
RETRYABLE = (httpx.TransportError, httpx.HTTPStatusError)


class OpenAICompatProvider(LLMProvider):
    name = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        model: str = "local-model",
        api_key: str = "not-needed",
        *,
        timeout_s: float = 120.0,
        price_in_per_1m: float = 0.0,
        price_out_per_1m: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        # Zero for a local model. Set these for a paid endpoint and the usage
        # event carries real cost, which is what the eval harness reports.
        self.price_in_per_1m = price_in_per_1m
        self.price_out_per_1m = price_out_per_1m

    def _cost(self, usage: dict) -> float:
        prompt = usage.get("prompt_tokens", 0)
        completion = usage.get("completion_tokens", 0)
        return (prompt * self.price_in_per_1m + completion * self.price_out_per_1m) / 1_000_000

    async def stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamEvent]:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            # Ask the server to report token counts in the final chunk. LM
            # Studio and vLLM honour this; servers that ignore it simply omit
            # usage, which the parser tolerates.
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with (
            httpx.AsyncClient(timeout=self.timeout_s) as client,
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            ) as response,
        ):
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="replace")[:500]
                yield StreamEvent(
                    EventType.ERROR,
                    {"status": response.status_code, "body": body},
                )
                response.raise_for_status()

            async for event in self._parse_sse(response.aiter_lines()):
                yield event

    async def _parse_sse(self, lines: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
        """Turn an OpenAI-style SSE stream into provider events.

        Kept separate from the HTTP call so the parsing — where the awkward
        cases live — is testable without a server.
        """
        usage_seen = False

        async for line in lines:
            line = line.strip()
            if not line or not line.startswith("data: "):
                continue

            data = line.removeprefix("data: ")
            if data == "[DONE]":
                break

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                # A malformed chunk should not kill the stream; the answer so
                # far is still usable and the next chunk may be fine.
                logger.warning("skipping malformed SSE chunk")
                continue

            # The usage chunk arrives last and has an empty choices list, so it
            # must be handled before indexing into choices.
            if chunk.get("usage"):
                u = chunk["usage"]
                usage_seen = True
                yield StreamEvent(
                    EventType.USAGE,
                    Usage(
                        input_tokens=u.get("prompt_tokens", 0),
                        output_tokens=u.get("completion_tokens", 0),
                        cost_usd=self._cost(u),
                    ).__dict__,
                )
                continue

            choices = chunk.get("choices") or []
            if not choices:
                continue

            delta = choices[0].get("delta") or {}

            if delta.get("content"):
                yield StreamEvent(EventType.TOKEN, {"text": delta["content"]})

            for call in delta.get("tool_calls") or []:
                yield StreamEvent(
                    EventType.TOOL_START,
                    {
                        "index": call.get("index"),
                        "name": (call.get("function") or {}).get("name"),
                        "arguments": (call.get("function") or {}).get("arguments", ""),
                    },
                )

        if not usage_seen:
            # Downstream always expects a usage event, even an empty one, so
            # the trace view and cost metric never have to special-case it.
            yield StreamEvent(EventType.USAGE, Usage().__dict__)

        yield StreamEvent(EventType.DONE, {})

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(RETRYABLE),
        reraise=True,
    )
    async def _get_models(self) -> httpx.Response:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            return response

    async def health(self) -> bool:
        """Reachability check used by /ready.

        Hits /models rather than running an inference: it is instant, costs
        nothing on a paid endpoint, and still proves the server is up and the
        credentials work.
        """
        try:
            await self._get_models()
        except Exception as exc:  # noqa: BLE001 - any failure means not ready
            logger.warning(f"{self.name} health check failed: {exc}")
            return False
        return True


def lm_studio(model: str = "local-model") -> OpenAICompatProvider:
    """LM Studio defaults. Start the server from its Developer tab first."""
    return OpenAICompatProvider(base_url="http://localhost:1234/v1", model=model)


def ollama(model: str = "qwen3:8b") -> OpenAICompatProvider:
    """Ollama's OpenAI-compatible endpoint, which is not its native API."""
    return OpenAICompatProvider(base_url="http://localhost:11434/v1", model=model)
