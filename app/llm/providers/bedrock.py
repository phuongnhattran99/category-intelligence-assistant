"""Amazon Bedrock provider for gpt-oss-120b, through the Converse API.

Two calls with two shapes (D1, week3-plan.md §4):

- `plan()` chooses tools in one non-streaming Converse call. Spikes v4 and v5
  measured exactly this call; nothing here changes what the model sees beyond
  mapping the messages to Converse.
- `stream()` writes the answer with ConverseStream and no tools at all. The
  reasoning the model streams before its answer is never passed on: it is
  unchecked text, and it can hold figures the validator has not seen.

boto3 is synchronous, so each blocking step runs in a worker thread and the
event loop keeps serving other requests.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ReadTimeoutError
from botocore.exceptions import ConnectionError as BotoConnectionError

from app.llm.provider import (
    EventType,
    LLMProvider,
    Planner,
    PlanResponse,
    StreamEvent,
    ToolCall,
    ToolSpec,
    Usage,
)

logger = logging.getLogger(__name__)

# Worth another attempt. The initial call reports these in PascalCase; errors
# raised from inside an event stream arrive in camelCase.
_RETRYABLE_CODES = frozenset(
    code.lower()
    for code in (
        "ThrottlingException",
        "ServiceUnavailableException",
        "ModelNotReadyException",
    )
)
_RETRYABLE_TRANSPORT = (BotoConnectionError, ReadTimeoutError)
_END = object()


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code", "").lower() in _RETRYABLE_CODES
    return isinstance(exc, _RETRYABLE_TRANSPORT)


def describe(exc: BaseException) -> str:
    if isinstance(exc, ClientError):
        error = exc.response.get("Error", {})
        return f"{error.get('Code', type(exc).__name__)}: {error.get('Message', '')[:200]}"
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def make_client(region: str, *, read_timeout: float = 30.0, session: Any = None):
    """A bedrock-runtime client that sends exactly one request per call.

    `total_max_attempts: 1`, not `max_attempts: 1`: the latter means one
    *retry* and sends two requests (decisions log, 16/11). Retrying is this
    module's job, because only it knows whether an answer token has gone out.
    """
    config = Config(
        connect_timeout=3,
        read_timeout=read_timeout,
        retries={"mode": "standard", "total_max_attempts": 1},
    )
    session = session or boto3.session.Session()
    return session.client("bedrock-runtime", region_name=region, config=config)


def to_converse(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split OpenAI-style messages into Converse `system` blocks and turns.

    Converse takes the system prompt on its own and wants turns that start
    with the user and alternate, so consecutive turns of one role are joined
    rather than sent as a request the service rejects. Blank text is dropped:
    an empty content block is a validation error there.
    """
    system: list[dict] = []
    turns: list[dict] = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"message content must be text, got {type(content).__name__}")
        if not content.strip():
            continue
        if role == "system":
            system.append({"text": content})
        elif role in ("user", "assistant"):
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"][0]["text"] += "\n\n" + content
            else:
                turns.append({"role": role, "content": [{"text": content}]})
        else:
            raise ValueError(f"unsupported message role {role!r}")
    if not turns or turns[0]["role"] != "user":
        raise ValueError("the conversation must start with a user message")
    return system, turns


def to_tool_config(tools: list[ToolSpec]) -> dict:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": {"json": tool.parameters},
                }
            }
            for tool in tools
        ]
    }


def _close(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception:  # noqa: BLE001 - closing a finished or broken stream must not mask the real error
        logger.debug("closing the Bedrock event stream failed", exc_info=True)


class BedrockProvider(LLMProvider, Planner):
    name = "bedrock"

    def __init__(
        self,
        client: Any,
        model_id: str,
        *,
        plan_effort: str = "low",
        answer_effort: str = "low",
        price_in_per_1m: float = 0.15,
        price_out_per_1m: float = 0.60,
        max_attempts: int = 3,
        backoff_base_s: float = 0.5,
        backoff_cap_s: float = 4.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        has_credentials: Callable[[], bool] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts counts the first attempt and must be at least 1")
        self._client = client
        self.model_id = model_id
        self.plan_effort = plan_effort
        self.answer_effort = answer_effort
        self.price_in_per_1m = price_in_per_1m
        self.price_out_per_1m = price_out_per_1m
        self.max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._backoff_cap_s = backoff_cap_s
        self._sleep = sleep
        self._has_credentials = has_credentials or (lambda: True)

    @classmethod
    def from_settings(cls, settings) -> BedrockProvider:
        session = boto3.session.Session()
        client = make_client(
            settings.bedrock_region,
            read_timeout=settings.bedrock_read_timeout_seconds,
            session=session,
        )
        return cls(
            client,
            settings.llm_model_id,
            plan_effort=settings.plan_reasoning_effort,
            answer_effort=settings.answer_reasoning_effort,
            price_in_per_1m=settings.llm_price_in_per_1m,
            price_out_per_1m=settings.llm_price_out_per_1m,
            max_attempts=settings.llm_max_attempts,
            has_credentials=lambda: session.get_credentials() is not None,
        )

    # -- shared --------------------------------------------------------------

    def _usage(self, input_tokens: int, output_tokens: int) -> Usage:
        cost = (input_tokens * self.price_in_per_1m + output_tokens * self.price_out_per_1m) / 1e6
        return Usage(input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost)

    def _request(self, messages: list[dict], max_tokens: int, effort: str) -> dict:
        system, turns = to_converse(messages)
        request: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": turns,
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if system:
            request["system"] = system
        if effort != "default":
            # The flat spelling; `reasoning.effort` is not used (week3-plan §3.1).
            request["additionalModelRequestFields"] = {"reasoning_effort": effort}
        return request

    def _backoff(self, attempt: int) -> float:
        # Full jitter, so callers throttled together do not come back together.
        return random.uniform(0, min(self._backoff_cap_s, self._backoff_base_s * 2**attempt))

    # -- answer --------------------------------------------------------------

    async def stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamEvent]:
        """Stream the answer text. Retries only until the first token is out.

        After a token has been sent, a retry would repeat text the reader has
        already seen, so a failure then ends the stream with an error event.
        """
        if tools:
            raise ValueError("stream() writes text only; choose tools with plan() (D1)")
        request = self._request(messages, max_tokens, self.answer_effort)

        for attempt in range(1, self.max_attempts + 1):
            emitted = False
            try:
                async with aclosing(self._stream_once(request)) as events:
                    async for event in events:
                        if event.type is EventType.TOKEN:
                            emitted = True
                        yield event
                return
            except (ClientError, BotoCoreError) as exc:
                if not emitted and attempt < self.max_attempts and is_retryable(exc):
                    delay = self._backoff(attempt)
                    logger.warning(
                        f"bedrock stream attempt {attempt} failed ({describe(exc)}); "
                        f"retrying in {delay:.2f}s"
                    )
                    await self._sleep(delay)
                    continue
                yield StreamEvent(
                    EventType.ERROR,
                    {
                        "message": describe(exc),
                        "retryable": is_retryable(exc),
                        "after_first_token": emitted,
                        "attempts": attempt,
                    },
                )
                raise

    async def _stream_once(self, request: dict) -> AsyncIterator[StreamEvent]:
        response = await asyncio.to_thread(self._client.converse_stream, **request)
        stream = response["stream"]
        events = iter(stream)
        usage, stop_reason, reasoning_chars = Usage(), None, 0
        try:
            while True:
                event = await asyncio.to_thread(next, events, _END)
                if event is _END:
                    break
                if "contentBlockDelta" in event:
                    delta = event["contentBlockDelta"].get("delta", {})
                    if delta.get("text"):
                        # The stream opens with an empty text delta (spike, 16/11).
                        yield StreamEvent(EventType.TOKEN, {"text": delta["text"]})
                    elif "reasoningContent" in delta:
                        reasoning_chars += len(delta["reasoningContent"].get("text", ""))
                elif "messageStop" in event:
                    stop_reason = event["messageStop"].get("stopReason")
                elif "metadata" in event:
                    counts = event["metadata"].get("usage", {})
                    usage = self._usage(counts.get("inputTokens", 0), counts.get("outputTokens", 0))
        finally:
            _close(stream)
        yield StreamEvent(EventType.USAGE, usage.__dict__)
        yield StreamEvent(
            EventType.DONE,
            {"stop_reason": stop_reason, "reasoning_chars": reasoning_chars},
        )

    # -- plan ----------------------------------------------------------------

    async def plan(
        self,
        messages: list[dict],
        *,
        tools: list[ToolSpec],
        max_tokens: int = 2048,
    ) -> PlanResponse:
        if not tools:
            raise ValueError("plan() needs at least one tool")
        request = self._request(messages, max_tokens, self.plan_effort)
        request["toolConfig"] = to_tool_config(tools)

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = await asyncio.to_thread(self._client.converse, **request)
                break
            except (ClientError, BotoCoreError) as exc:
                if attempt < self.max_attempts and is_retryable(exc):
                    delay = self._backoff(attempt)
                    logger.warning(
                        f"bedrock plan attempt {attempt} failed ({describe(exc)}); "
                        f"retrying in {delay:.2f}s"
                    )
                    await self._sleep(delay)
                    continue
                raise
        return self._parse_plan(response)

    def _parse_plan(self, response: dict) -> PlanResponse:
        calls: list[ToolCall] = []
        texts: list[str] = []
        for block in response.get("output", {}).get("message", {}).get("content", []):
            if "toolUse" in block:
                use = block["toolUse"]
                calls.append(ToolCall(use.get("name", ""), use.get("input"), use.get("toolUseId")))
            elif "text" in block:
                texts.append(block["text"])
            # reasoningContent is dropped: it is not part of the plan.
        counts = response.get("usage", {})
        return PlanResponse(
            tool_calls=calls,
            text="".join(texts).strip(),
            usage=self._usage(counts.get("inputTokens", 0), counts.get("outputTokens", 0)),
            stop_reason=response.get("stopReason"),
        )

    # -- readiness -----------------------------------------------------------

    async def health(self) -> bool:
        """Whether this instance has AWS credentials to call Bedrock with.

        Not whether the model answers. Bedrock has no free call that proves
        that, and an inference on every /ready would cost money; the first real
        request, and the private function of D2(b), are the test of access.
        """
        try:
            return bool(await asyncio.to_thread(self._has_credentials))
        except Exception:  # noqa: BLE001 - any failure means not ready
            logger.warning("bedrock credential check failed", exc_info=True)
            return False
