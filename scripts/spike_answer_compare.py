"""Week-4 spike: the answer step compares categories when a follow-up asks it to.

Golden item E01, the week-3 milestone: turn 3 asks "How does that compare
with Area Rugs?". The plan carries the Sofas inventory query from turn 2, so
the Sofas figures are in the tool results, yet the answer lists Area Rugs
alone (all three runs of step E, image 6c958c2). The answer step sees only
the latest question and the results: it cannot know what "that" is.

One variable changes, the answer step's input (week4-plan.md §10.2):

  current  the app today (app.agent.graph.make_generate, called as is)
  compare  the same system prompt plus COMPARE_NOTE, and the earlier
           questions of the conversation (not the earlier answers, which hold
           figures this turn's results do not ground) before the question

Three scenarios, with real tool results fetched once from Athena through the
app's SalesTools (the queries the golden set expects):

  s1  E01 turn 3, "How does that compare with Area Rugs?": inventory_health
      Q4 2025 against Q4 2024 for Area Rugs and, carried, Sofas
  s2  E03 turn 2, "What about Office Chairs?": category_summary Q3 2025
      against Q3 2024 for Office Chairs and, carried, Desks
  s3  E02 turn 2, "And in 2024?": category_summary for Area Rugs, 2024 and,
      carried, 2025, compare_to none

Scoring the first draft, before the gate can repair anything:

  - every scenario: no figure the numeric validator cannot ground
    (app.agent.validators.validate_numbers, as the gate calls it);
  - s1: at least one figure only the Sofas results hold and one only the
    Area Rugs results hold;
  - s2: at least one figure only the Office Chairs results hold;
  - s3: at least one figure only the 2024 results hold.

Rule, agreed before the first run (24/11):

  - The app takes "compare" when it passes every scenario in at least 9 of 10
    attempts, with no API error.
  - Otherwise the app keeps "current"; E01 stays a known gap. Read the failing
    samples; do not patch the prompt from one sample; any change runs the
    whole spike again.
  - A ThrottlingException makes the run invalid: no decision; run again.
  - "current" is reported beside it and is expected to fail s1; if it does
    not, s1 does not measure the change.
  - If "compare" is taken, the app change is measured again by the eval, three
    runs, and the gate decides.

60 answer calls and six Athena queries (reused when cached); a few cents.

    uv run python scripts/spike_answer_compare.py --dry-run
    uv run python scripts/spike_answer_compare.py --json data/spikes/answer-compare.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import botocore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.graph import ANSWER_SYSTEM, make_generate  # noqa: E402
from app.agent.plan import SalesQuery  # noqa: E402
from app.agent.validators import validate_numbers  # noqa: E402
from app.llm.provider import EventType  # noqa: E402

VERSION = "answer-compare-v1"
CURRENT, COMPARE = "current", "compare"
CELLS = (CURRENT, COMPARE)

COMPARE_NOTE = (
    " When the results hold more than one category and the question asks how "
    "they compare, put each figure of one category beside the same figure of "
    "the other."
)
EARLIER = "Earlier questions in this conversation, for what the latest question refers to: "


def compare_messages(question: str, earlier: list[str], tool_results: list[Any]) -> list[dict]:
    """The "compare" cell's input to the answer step."""
    content = f"{question}\n\nTool results: {tool_results}"
    if earlier:
        content = f"{EARLIER}{json.dumps(earlier)}\n\n{content}"
    return [
        {"role": "system", "content": ANSWER_SYSTEM + COMPARE_NOTE},
        {"role": "user", "content": content},
    ]


# --- scenarios --------------------------------------------------------------

Q4_25 = {"period_start": date(2025, 10, 1), "period_end": date(2025, 12, 31)}
Q3_25 = {"period_start": date(2025, 7, 1), "period_end": date(2025, 9, 30)}
Y24 = {"period_start": date(2024, 1, 1), "period_end": date(2024, 12, 31)}
Y25 = {"period_start": date(2025, 1, 1), "period_end": date(2025, 12, 31)}
SPLY = "same_period_last_year"


@dataclass(frozen=True)
class Scenario:
    key: str
    question: str
    earlier: tuple[str, ...]
    # Queries in the order the tool results are given; the first group is
    # the one asked about now, the second the carried one.
    queries: tuple[SalesQuery, ...]
    # Indexes of the outcomes whose figures must appear (each needs one figure
    # that no other outcome holds).
    must_cite: tuple[int, ...]


def _q(analysis: str, category: str, compare_to: str, period: dict) -> SalesQuery:
    return SalesQuery(analysis=analysis, categories=[category], compare_to=compare_to, **period)


SCENARIOS = {
    "s1": Scenario(
        "s1",
        "How does that compare with Area Rugs?",
        (
            "How did Sofas revenue change in Q4 2025 compared with Q4 2024?",
            "Was inventory a factor?",
        ),
        (
            _q("inventory_health", "Area Rugs", SPLY, Q4_25),
            _q("inventory_health", "Sofas", SPLY, Q4_25),
        ),
        (0, 1),
    ),
    "s2": Scenario(
        "s2",
        "What about Office Chairs?",
        ("How did Desks do in Q3 2025 versus Q3 2024?",),
        (
            _q("category_summary", "Office Chairs", SPLY, Q3_25),
            _q("category_summary", "Desks", SPLY, Q3_25),
        ),
        (0,),
    ),
    "s3": Scenario(
        "s3",
        "And in 2024?",
        ("What was Area Rugs gross margin in 2025?",),
        (
            _q("category_summary", "Area Rugs", "none", Y24),
            _q("category_summary", "Area Rugs", "none", Y25),
        ),
        (0,),
    ),
}


def score(draft: str, results: list[dict], scenario: Scenario) -> list[str]:
    """Problems with one draft; empty when it passes."""
    problems = []
    if not draft.strip():
        return ["empty"]
    bad = validate_numbers(draft, results).ungrounded
    if bad:
        problems.append(f"ungrounded {[n.raw for n in bad]}")
    for index in scenario.must_cite:
        own = {
            (n.start, n.end)
            for n in validate_numbers(draft, [results[index]], allow_derived=False).grounded
        }
        others = [r for i, r in enumerate(results) if i != index]
        shared = {
            (n.start, n.end) for n in validate_numbers(draft, others, allow_derived=False).grounded
        }
        if not own - shared:
            name = results[index].get("category", index)
            problems.append(f"no figure only the {name} results hold (#{index})")
    return problems


# --- running ----------------------------------------------------------------


@dataclass
class Sample:
    cell: str
    scenario: str
    ok: bool = False
    error: str | None = None
    draft: str = ""
    problems: list[str] = field(default_factory=list)
    passed: bool = False


async def draft_for(provider, cell: str, scenario: Scenario, results: list[dict]) -> str:
    if cell == CURRENT:
        generate = make_generate(provider)
        update = await generate({"question": scenario.question, "tool_results": results})
        return update["draft_answer"]
    chunks: list[str] = []
    messages = compare_messages(scenario.question, list(scenario.earlier), results)
    async for event in provider.stream(messages):
        if event.type is EventType.TOKEN:
            chunks.append(event.data["text"])
    return "".join(chunks).strip()


async def run_one(provider, cell: str, scenario: Scenario, results: list[dict]) -> Sample:
    sample = Sample(cell, scenario.key)
    try:
        sample.draft = await draft_for(provider, cell, scenario, results)
    except Exception as exc:  # noqa: BLE001 - every failure is a sample, never a crash
        sample.error = f"{type(exc).__name__}: {str(exc)[:200]}"
        if hasattr(exc, "response"):
            sample.error = f"{exc.response.get('Error', {}).get('Code')}: {str(exc)[:200]}"
        return sample
    sample.ok = True
    sample.problems = score(sample.draft, results, scenario)
    sample.passed = not sample.problems
    return sample


def throttled(samples: list[Sample]) -> bool:
    return any(s.error and s.error.startswith("ThrottlingException") for s in samples)


def decide(samples: list[Sample], runs: int) -> str | None:
    if throttled(samples):
        return None
    group = [s for s in samples if s.cell == COMPARE]
    for key in SCENARIOS:
        mine = [s for s in group if s.scenario == key]
        if any(s.error for s in mine) or sum(s.passed for s in mine) < 0.9 * runs:
            return CURRENT
    return COMPARE if group else CURRENT


def report(samples: list[Sample], runs: int) -> str:
    lines = ["cell      " + "  ".join(f"{k:>3s}" for k in SCENARIOS) + "  errors"]
    for cell in CELLS:
        group = [s for s in samples if s.cell == cell]
        counts = [sum(s.passed for s in group if s.scenario == k) for k in SCENARIOS]
        lines.append(
            f"{cell:8s}  "
            + "  ".join(f"{c:3d}" for c in counts)
            + f"  {sum(bool(s.error) for s in group):6d}"
        )
    chosen = decide(samples, runs)
    if chosen is None:
        lines.append("INVALID: throttled - no decision; run everything again")
    elif chosen == COMPARE:
        lines.append('DECISION: the app takes "compare"; the eval, three runs, decides next')
    else:
        lines.append("DECISION: the app keeps the current answer step; E01 stays a known gap")
    return "\n".join(lines)


def raw_samples(samples: list[Sample]) -> str:
    out = ["", "Raw samples (read before the table):"]
    for cell in CELLS:
        for key in SCENARIOS:
            group = [s for s in samples if s.cell == cell and s.scenario == key and s.ok]
            for s in [s for s in group if s.passed][:1] + [s for s in group if not s.passed][:2]:
                why = "" if s.passed else f"  {s.problems}"
                text = " ".join(s.draft.split())[:400]
                out.append(f"  {'ok  ' if s.passed else 'FAIL'} {cell}/{key}: {text!r}{why}")
    return "\n".join(out)


# --- tools ------------------------------------------------------------------


async def fetch_results(tools) -> dict[str, list[dict]]:
    """The tool results of each scenario, in query order, from the app's SalesTools."""
    out = {}
    for key, scenario in SCENARIOS.items():
        outcomes = await tools.run(list(scenario.queries))
        for o in outcomes:
            if "error" in o.data:
                raise SystemExit(f"{key}: query_sales failed: {o.data}")
        out[key] = [o.data for o in outcomes]
    return out


# --- dry run ----------------------------------------------------------------


@dataclass
class _Event:
    type: EventType
    data: dict


class StubProvider:
    """Writes the first figure of each result set, so --dry-run passes every scenario."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def stream(self, messages, **_: Any):
        self.calls.append(messages)
        results = STUB_RESULTS[_scenario_of(messages)]
        parts = [f"{r['category']} had {_first_number(r)}." for r in results]
        for part in parts:
            yield _Event(EventType.TOKEN, {"text": part + " "})
        yield _Event(EventType.USAGE, {})


def _scenario_of(messages: list[dict]) -> str:
    text = messages[-1]["content"]
    for key, scenario in SCENARIOS.items():
        if scenario.question in text:
            return key
    raise KeyError(text[:80])


def _first_number(data: dict) -> str:
    current = data["current"]
    return str(next(v for v in current.values() if isinstance(v, (int, float))))


def _stub(category: str, a: float, b: float, *, compare: bool = True) -> dict:
    return {
        "category": category,
        "current": {"figure": a},
        "comparison": {"figure": b} if compare else None,
    }


STUB_RESULTS = {
    "s1": [_stub("Area Rugs", 1.04, 0.13), _stub("Sofas", 30.07, 14.34)],
    "s2": [_stub("Office Chairs", 51234.5, 48000.25), _stub("Desks", 91234.75, 88000.5)],
    "s3": [
        _stub("Area Rugs", 37.93, 0, compare=False),
        _stub("Area Rugs", 34.71, 0, compare=False),
    ],
}


# --- main -------------------------------------------------------------------


async def run(args, provider, results) -> list[Sample]:
    samples: list[Sample] = []
    total = args.runs * len(SCENARIOS) * len(CELLS)
    for n in range(args.runs):
        for key, scenario in SCENARIOS.items():
            for cell in CELLS:
                samples.append(await run_one(provider, cell, scenario, results[key]))
        errors = sum(bool(s.error) for s in samples)
        print(
            f"  run {n + 1}/{args.runs}: {len(samples)}/{total} calls, {errors} errors", flush=True
        )
    return samples


def main(argv: list[str] | None = None, provider=None, tools=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=int, default=10, help="attempts per cell and scenario")
    parser.add_argument("--json", type=Path, help="write every sample here")
    parser.add_argument("--dry-run", action="store_true", help="stub model and data, no AWS calls")
    args = parser.parse_args(argv)

    if args.dry_run:
        provider = provider or StubProvider()
        results = STUB_RESULTS
    else:
        from app.config import get_settings
        from app.llm.providers.bedrock import BedrockProvider
        from app.tools.query_sales import SalesTools

        settings = get_settings()
        provider = provider or BedrockProvider.from_settings(settings)
        # One attempt: a throttle shows up as an error, not as a retried sample.
        provider.max_attempts = 1
        results = asyncio.run(fetch_results(tools or SalesTools.from_settings(settings)))

    print(
        f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC  {VERSION}  botocore {botocore.__version__}  "
        f"Python {platform.python_version()}  {args.runs * len(SCENARIOS) * len(CELLS)} calls"
        f"{'  (dry run)' if args.dry_run else ''}",
        flush=True,
    )
    samples = asyncio.run(run(args, provider, results))
    print(raw_samples(samples))
    print()
    print(report(samples, args.runs))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "version": VERSION,
                    "ran_at": datetime.now(UTC).isoformat(),
                    "dry_run": args.dry_run,
                    "system": {CURRENT: ANSWER_SYSTEM, COMPARE: ANSWER_SYSTEM + COMPARE_NOTE},
                    "tool_results": results,
                    "samples": [asdict(s) for s in samples],
                    "decision": decide(samples, args.runs),
                },
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
