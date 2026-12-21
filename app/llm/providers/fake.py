"""Deterministic provider for offline development and tests.

Not a stub to be thrown away. While the Bedrock account is blocked this is the
only way to build and test the graph, and afterwards it stays as the provider
the test suite runs against, so tests never cost money or depend on a network.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from app.llm.provider import (
    EventType,
    LLMProvider,
    Planner,
    PlanResponse,
    StreamEvent,
    ToolSpec,
    Usage,
)


class FakeProvider(LLMProvider, Planner):
    """Replays a scripted answer token by token.

    `scripted` lets a test pin the exact answer the graph will see, which is how
    the numeric validator gets tested against a deliberately fabricated figure.
    `plans` does the same for the planning call: each call returns the next
    one, and the last repeats.
    """

    name = "fake"

    def __init__(
        self,
        scripted: str | None = None,
        *,
        delay_s: float = 0.0,
        fail_with: Exception | None = None,
        plans: list[PlanResponse] | None = None,
    ) -> None:
        self._scripted = scripted
        self._delay_s = delay_s
        self._fail_with = fail_with
        self._plans = list(plans or [])
        self.calls: list[list[dict]] = []
        # Kept apart from `calls`: tests assert `calls == []` to prove that a
        # refused question never reached the model's answer step.
        self.plan_calls: list[dict] = []

    async def stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(messages)

        if self._fail_with is not None:
            yield StreamEvent(EventType.ERROR, {"message": str(self._fail_with)})
            raise self._fail_with

        text = self._scripted if self._scripted is not None else self._echo(messages)

        for word in text.split(" "):
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            yield StreamEvent(EventType.TOKEN, {"text": word + " "})

        usage = Usage(input_tokens=len(str(messages)) // 4, output_tokens=len(text) // 4)
        yield StreamEvent(EventType.USAGE, usage.__dict__)
        yield StreamEvent(EventType.DONE, {})

    async def plan(
        self,
        messages: list[dict],
        *,
        tools: list[ToolSpec],
        max_tokens: int = 2048,
    ) -> PlanResponse:
        self.plan_calls.append({"messages": messages, "tools": tools, "max_tokens": max_tokens})
        if self._fail_with is not None:
            raise self._fail_with
        if not self._plans:
            return PlanResponse(text="[fake] no plan scripted")
        return self._plans.pop(0) if len(self._plans) > 1 else self._plans[0]

    async def health(self) -> bool:
        return True

    @staticmethod
    def _echo(messages: list[dict]) -> str:
        last = messages[-1]["content"] if messages else ""
        return f"[fake] received: {last}"
