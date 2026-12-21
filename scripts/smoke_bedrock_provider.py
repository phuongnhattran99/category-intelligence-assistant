"""Smoke test: the real BedrockProvider against Bedrock, about six calls, under a cent.

Runs the code the agent will run, not the spike's copy of it: make_plan() with
the measured contract for the four planning questions, then one answer through
the graph (generate -> numeric gate) with stream(). A mistake in message
mapping, schema generation or event parsing shows up here, before the
milestone. Plans are scored with the scorer of spike v6.3
(scripts/spike_planner_v6.py), so a pass means what it meant there.

    uv run python scripts/smoke_bedrock_provider.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.graph import EMPTY_ANSWER_FALLBACK, build_graph  # noqa: E402
from app.agent.plan import SalesQuery, make_plan, safe_clarification  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.provider import EventType  # noqa: E402
from app.llm.providers.bedrock import BedrockProvider  # noqa: E402

# Q4 figures from Athena (16/11): the milestone's first answer.
TOOL_RESULTS = [
    {
        "category": "Sofas",
        "period": "2025-10-01..2025-12-31",
        "net_revenue": 838616.01,
        "units": 804,
    },
    {
        "category": "Sofas",
        "period": "2024-10-01..2024-12-31",
        "net_revenue": 917292.99,
        "units": 904,
    },
]


def load_spike():
    sys.path.insert(0, str(ROOT / "scripts"))
    path = ROOT / "scripts" / "spike_planner_v6.py"
    spec = importlib.util.spec_from_file_location("spike_planner_v6", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["spike_planner_v6"] = module
    spec.loader.exec_module(module)
    return module


class Recording:
    """Passes the stream through and keeps each event with its arrival time."""

    def __init__(self, inner: BedrockProvider) -> None:
        self.inner, self.name = inner, inner.name
        self.streams: list[list[tuple[float, object]]] = []

    async def stream(self, messages, **kwargs):
        started, events = time.perf_counter(), []
        self.streams.append(events)
        async for event in self.inner.stream(messages, **kwargs):
            events.append((time.perf_counter() - started, event))
            yield event

    async def health(self) -> bool:
        return await self.inner.health()


async def main() -> int:
    spike = load_spike()
    settings = get_settings()
    provider = BedrockProvider.from_settings(settings)
    print(
        f"{settings.llm_model_id}  {settings.bedrock_region}  "
        f"plan effort {provider.plan_effort}  answer effort {provider.answer_effort}"
    )
    failures, cost = 0, 0.0

    print("\nplan (make_plan, contract B + show):")
    for key in ("q1", "q2", "q3", "nc"):
        question = spike.QUESTIONS[key]
        history = [
            {"role": m["role"], "content": m["content"][0]["text"]} for m in question.messages
        ]
        carried = [SalesQuery.model_validate(q) for q in spike.PREVIOUS_PLAN.get(key, [])]
        started = time.perf_counter()
        outcome = await make_plan(
            provider,
            history,
            last_plan=carried or None,
            max_tokens=settings.plan_max_output_tokens,
        )
        wall = time.perf_counter() - started
        cost += outcome.usage.cost_usd
        if outcome.kind == "plan":
            passed = spike.score(
                spike.Plan([q.model_dump(mode="json") for q in outcome.queries], outcome.searches),
                question,
            ).passed
            shown = json.dumps([q.model_dump(mode="json") for q in outcome.planned])
        elif outcome.kind == "clarify":
            passed = spike.score(None, question).passed
            shown = repr(safe_clarification(outcome.text, history[-1]["content"])[:140])
        else:
            passed, shown = False, str(outcome.errors)
        failures += not passed
        print(
            f"  {'ok  ' if passed else 'FAIL'} {key} {outcome.kind:7s} calls={outcome.calls} "
            f"{wall:.2f}s  carried={len(outcome.carried)}  model planned: {shown[:220]}"
        )

    print("\nanswer (graph: generate -> numeric gate, stream()):")
    recording = Recording(provider)
    started = time.perf_counter()
    out = (
        await build_graph(recording)
        .compile()
        .ainvoke({"question": spike.v5.Q1, "tool_results": TOOL_RESULTS})
    )
    wall = time.perf_counter() - started
    for i, events in enumerate(recording.streams, 1):
        first = next((t for t, e in events if e.type is EventType.TOKEN), None)
        usage = next((e.data for _, e in events if e.type is EventType.USAGE), {})
        done = next((e.data for _, e in events if e.type is EventType.DONE), {})
        cost += usage.get("cost_usd", 0.0)
        print(
            f"  stream {i}: first token {first if first is None else round(first, 2)}s, "
            f"tokens in/out {usage.get('input_tokens')}/{usage.get('output_tokens')}, "
            f"stop {done.get('stop_reason')}, reasoning chars {done.get('reasoning_chars')}"
        )
    print(
        f"  regenerations {out.get('regeneration_attempts', 0)} "
        f"({out.get('regeneration_reason', '-')}), traceability {out.get('traceability_rate')}, "
        f"ungrounded {out.get('ungrounded_count')}, wall {wall:.2f}s"
    )
    print(f"  answer: {out.get('answer')!r}")
    # A regeneration is reported, not failed: the gate exists for exactly that.
    answer_ok = (
        bool(out.get("is_complete"))
        and out.get("ungrounded_count") == 0
        and out.get("answer") != EMPTY_ANSWER_FALLBACK
    )
    failures += not answer_ok

    print(f"\ncost ${cost:.5f}  {'PASS' if failures == 0 else f'{failures} check(s) failed'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
