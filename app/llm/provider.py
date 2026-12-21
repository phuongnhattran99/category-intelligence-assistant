"""LLM provider abstraction.

The project must survive three realities: the Bedrock account may be blocked,
the job description names Azure OpenAI and OpenAI, and development has to carry
on offline. A single protocol with swappable implementations handles all three,
selected by configuration rather than by editing call sites.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class EventType(StrEnum):
    TOKEN = "token"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    CITATION = "citation"
    USAGE = "usage"
    ERROR = "error"
    DONE = "done"


@dataclass
class StreamEvent:
    """One unit of progress, streamed to the client as it happens.

    Intermediate events are first-class, not debug output: the demo's trace view
    is built from them, and that view is what makes the engineering visible.
    """

    type: EventType
    data: dict


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@runtime_checkable
class LLMProvider(Protocol):
    """Every provider streams; none of them buffer a whole answer."""

    name: str

    async def stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamEvent]: ...

    async def health(self) -> bool:
        """Cheap reachability check, used by /ready and by the Bedrock probe."""
        ...


@dataclass(frozen=True)
class ToolSpec:
    """A tool the planner may call, in no provider's format.

    `parameters` is a JSON Schema object. Each provider maps it to its own wire
    format, so the schema the model sees is defined once, next to the code that
    validates the model's answer.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any  # whatever the model sent; validated by the caller, not here
    call_id: str | None = None


@dataclass
class PlanResponse:
    """One non-streaming planning call.

    No tool call means the model answered in text instead, usually to ask which
    category or period the user means.
    """

    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None


@runtime_checkable
class Planner(Protocol):
    """A provider that can choose tools in one non-streaming call (D1).

    Separate from LLMProvider on purpose: a class that inherits a Protocol also
    inherits its method bodies, so adding `plan` to LLMProvider would have given
    every existing provider a `plan` that silently returns None. Here the body
    raises instead, and providers that cannot plan simply do not implement it.
    """

    async def plan(
        self,
        messages: list[dict],
        *,
        tools: list[ToolSpec],
        max_tokens: int = 2048,
    ) -> PlanResponse:
        raise NotImplementedError(f"{type(self).__name__} does not implement plan()")
