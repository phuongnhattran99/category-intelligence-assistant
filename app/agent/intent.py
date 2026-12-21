"""The intent check run beside the planner: two prompts, one model, three words.

A question with no concrete period that the keyword check let through can
still ask for a forecast or a verdict in words no list holds ("Gut check: are
Sofas heading for a soft Q1?"). On the first turn of a thread, such a question
is sent to two prompts at once, side by side with the planner, and refused
only when both refuse. Measured offline before it was wired (scripts/
spike_intent.py): no data question refused on the tuning split or on a
held-out split, and every forecast or verdict the keyword check missed caught
on the held-out split.

What is frozen with that measurement, and checked by tests: the two prompt
files (their sha256), the model, temperature 0, reasoning effort low, 512
output tokens, 8 seconds for the pair, no retry. Changing any of them needs a
new measurement on a held-out split.

  - A reply is a label only when it is exactly one of the three words.
  - Both refuse: the turn is refused, with a4's kind (forecast or judgment).
    The two kinds differing is counted.
  - One refuses: the question goes on, and the split is counted.
  - Either call fails, times out or replies with anything else: the pair has
    failed, and the turn gets the period question.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_NAMES = ("a3", "a4")
PROMPTS = {
    name: (PROMPT_DIR / f"intent_{name}.txt").read_text(encoding="utf-8") for name in PROMPT_NAMES
}
PROMPT_SHA256 = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in PROMPTS.items()}

MODEL = "openai.gpt-oss-120b-1:0"
MAX_TOKENS = 512
TEMPERATURE = 0.0
REASONING = "low"
TIMEOUT_S = 8.0
LABELS = ("continue", "forecast", "judgment")
REFUSED = ("forecast", "judgment")
KIND_FROM = "a4"


def parse(text: str) -> str:
    """A label only when the reply is exactly one of the three words; anything else is an error."""
    word = text.strip()
    return word if word in LABELS else "error"


def request(name: str, question: str) -> dict[str, Any]:
    return {
        "modelId": MODEL,
        "system": [{"text": PROMPTS[name]}],
        "messages": [{"role": "user", "content": [{"text": question}]}],
        "inferenceConfig": {"maxTokens": MAX_TOKENS, "temperature": TEMPERATURE},
        "additionalModelRequestFields": {"reasoning_effort": REASONING},
    }


def decide(labels: dict[str, str]) -> tuple[str, bool, bool]:
    """(decision, split, kinds differ): continue, forecast, judgment or error."""
    if "error" in labels.values() or set(labels) != set(PROMPT_NAMES):
        return "error", False, False
    refused = [name for name, label in labels.items() if label in REFUSED]
    if len(refused) == len(labels):
        return labels[KIND_FROM], False, len(set(labels.values())) > 1
    return "continue", bool(refused), False


@dataclass
class Verdict:
    decision: str
    split: bool = False
    kinds_differ: bool = False
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    wall_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    def usage(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
        }


class IntentCheck:
    """The pair of calls, through a bedrock-runtime client that never retries."""

    def __init__(
        self,
        client: Any,
        *,
        price_in_per_1m: float = 0.15,
        price_out_per_1m: float = 0.60,
        timeout_s: float = TIMEOUT_S,
    ) -> None:
        self._client = client
        self.price_in_per_1m = price_in_per_1m
        self.price_out_per_1m = price_out_per_1m
        self.timeout_s = timeout_s

    @classmethod
    def from_settings(cls, settings) -> IntentCheck:
        # One request per call: make_client sets total_max_attempts 1, so
        # botocore's own retries never send a second.
        from app.llm.providers.bedrock import make_client

        return cls(
            make_client(settings.bedrock_region, read_timeout=TIMEOUT_S),
            price_in_per_1m=settings.llm_price_in_per_1m,
            price_out_per_1m=settings.llm_price_out_per_1m,
        )

    def _call(self, name: str, question: str) -> tuple[str, int, int, str]:
        try:
            response = self._client.converse(**request(name, question))
        except Exception as exc:  # noqa: BLE001 - any failure is an error of the pair
            return "error", 0, 0, f"{type(exc).__name__}: {exc}"[:200]
        usage = response.get("usage", {})
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(b["text"] for b in blocks if "text" in b)
        label = parse(text)
        return (
            label,
            int(usage.get("inputTokens", 0)),
            int(usage.get("outputTokens", 0)),
            "" if label != "error" else f"not a label: {text[:80]!r}",
        )

    async def check(self, question: str) -> Verdict:
        started = time.perf_counter()
        calls = [asyncio.to_thread(self._call, name, question) for name in PROMPT_NAMES]
        try:
            results = await asyncio.wait_for(asyncio.gather(*calls), self.timeout_s)
        except TimeoutError:
            # The calls still run in their threads and are paid for; what they
            # cost is not known here.
            return Verdict(
                "error",
                calls=len(PROMPT_NAMES),
                wall_s=round(time.perf_counter() - started, 3),
                errors=[f"the pair took over {self.timeout_s} s"],
            )
        labels = {name: r[0] for name, r in zip(PROMPT_NAMES, results, strict=True)}
        decision, split, differ = decide(labels)
        tokens_in = sum(r[1] for r in results)
        tokens_out = sum(r[2] for r in results)
        return Verdict(
            decision,
            split,
            differ,
            calls=len(PROMPT_NAMES),
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=(tokens_in * self.price_in_per_1m + tokens_out * self.price_out_per_1m) / 1e6,
            wall_s=round(time.perf_counter() - started, 3),
            errors=[r[3] for r in results if r[3]],
        )
