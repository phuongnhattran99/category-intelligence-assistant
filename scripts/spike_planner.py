"""Week-3 spike v4: can gpt-oss-120b plan the milestone questions in one step?

The day-1 spike counted a plan as correct when it named Sofas and Q4 2025.
Scored against what the question needs, both Q4 2025 and Q4 2024, only 18 of
80 plans could answer it, and every one of the 80 responses held exactly one
tool call (17/11). This spike measures the planning step the
agent will use, on the three milestone questions with their conversation
history, before any provider code is written for it.

Two plan contracts are compared:

  A  `query_sales` as a native tool; the plan is the tool calls in one response.
  B  one `submit_plan` tool whose input is a list of query_sales queries, so a
     plan with several queries fits in the single call the model makes.

Both run on Converse, not streaming (D1), at reasoning effort `low` and at the
model default. The decision rules are in week3-plan.md §3.8, written before the
first run, and `decide()` below applies them.

    uv run python scripts/spike_planner.py --dry-run
    uv run python scripts/spike_planner.py --json data/spikes/planner-v4.json

Spike v5 (§3.9) keeps everything above and adds code that carries the previous
turn's queries into the plan, with and without telling the model:

    uv run python scripts/spike_planner.py --contracts B --carries merge,show \\
        --json data/spikes/planner-v5.json

About 160 calls by default, a few cents at the Oregon price. Nothing in the
application imports this file.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import boto3
import botocore
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_MODEL = "openai.gpt-oss-120b-1:0"
DEFAULT_REGION = "us-west-2"
MAX_TOKENS = 2048  # reasoning counts as output; a truncated plan must not look like a bad one

Q4_2025 = ("2025-10-01", "2025-12-31")
Q4_2024 = ("2024-10-01", "2024-12-31")

ANALYSES = ("category_summary", "inventory_health")
COMPARISONS = ("none", "previous_period", "same_period_last_year")

QUERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {
            "type": "string",
            "enum": list(ANALYSES),
            "description": (
                "category_summary: net revenue, units and gross margin. "
                "inventory_health: share of weekly stock snapshots that were out of "
                "stock, for the top 10% of products by prior-year revenue and for the "
                "rest, plus days of supply."
            ),
        },
        "categories": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
            "description": "Category names as the user says them, e.g. Sofas, Area Rugs.",
        },
        "period_start": {"type": "string", "description": "ISO date, inclusive"},
        "period_end": {"type": "string", "description": "ISO date, inclusive"},
        "compare_to": {
            "type": "string",
            "enum": list(COMPARISONS),
            "description": (
                "Also return this comparison period. same_period_last_year: the same "
                "dates one year earlier. previous_period: the period just before. "
                "none: only when the question is about a single period."
            ),
        },
    },
    "required": ["analysis", "categories", "period_start", "period_end", "compare_to"],
}

QUERY_SALES_TOOL = {
    "toolSpec": {
        "name": "query_sales",
        "description": "Aggregate simulated sales or inventory for categories over a date range.",
        "inputSchema": {"json": QUERY_SCHEMA},
    }
}

SUBMIT_PLAN_TOOL = {
    "toolSpec": {
        "name": "submit_plan",
        "description": (
            "Submit the complete data plan for the latest question: every query the "
            "answer needs. Call it once."
        ),
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 4,
                        "items": QUERY_SCHEMA,
                        "description": "Each item is one query_sales query.",
                    }
                },
                "required": ["queries"],
            }
        },
    }
}

CONTRACTS: dict[str, dict[str, Any]] = {
    "A": {
        "tool": QUERY_SALES_TOOL,
        "how": "call query_sales once for each query the answer needs, all in this response",
    },
    "B": {
        "tool": SUBMIT_PLAN_TOOL,
        "how": "call submit_plan once, listing every query_sales query the answer needs",
    },
}

PLANNER_SYSTEM = (
    "You plan data requests for a retail category assistant. You get exactly one "
    "planning step: {how}. You cannot request more data later, and figures in earlier "
    "answers cannot be reused, so request every figure the answer to the latest "
    "question needs, including every period it compares. Resolve references to "
    "earlier turns (that, it, the same quarter) into explicit category names and "
    "dates. Quarters are calendar quarters; dates are ISO. If the latest question "
    "cannot be resolved from the conversation, do not request data; ask which "
    "category or period the user means."
)

EFFORTS: dict[str, dict[str, Any] | None] = {
    "low": {"reasoning_effort": "low"},
    "default": None,
}

Q1 = "How did Sofas net revenue in Q4 2025 compare with Q4 2024?"
A1 = (
    "Sofas net revenue was $838,616.01 in Q4 2025, down 8.6% from $917,292.99 in "
    "Q4 2024; units fell from 904 to 804."
)
Q2 = "Was inventory a factor?"
A2 = (
    "Yes. Among the top 10% of sofas by 2024 revenue, 30.1% of weekly snapshots in "
    "Q4 2025 were out of stock, up from 14.3% in Q4 2024; for the other sofas the "
    "rate moved from 15.3% to 17.1%."
)
Q3 = "How does that compare with Area Rugs?"


def _turns(*texts: str) -> list[dict[str, Any]]:
    roles = ("user", "assistant")
    return [{"role": roles[i % 2], "content": [{"text": t}]} for i, t in enumerate(texts)]


def _norm(category: str) -> str:
    """Case-fold and treat singular and plural as one name (pre-registered, §3.8)."""
    name = " ".join(category.split()).casefold()
    return name[:-1] if len(name) > 3 and name.endswith("s") else name


SOFA, RUG = _norm("Sofas"), _norm("Area Rugs")
SUMMARY, INVENTORY = ANALYSES


@dataclass(frozen=True)
class Question:
    key: str
    messages: list[dict[str, Any]]
    # (category, analysis, period) triples the plan must cover.
    required: frozenset[tuple[str, str, tuple[str, str]]] = frozenset()
    # Categories that must not appear anywhere in the plan.
    forbidden: frozenset[str] = frozenset()
    needs_data: bool = True


def _need(categories: tuple[str, ...], analysis: str) -> frozenset:
    return frozenset((c, analysis, p) for c in categories for p in (Q4_2025, Q4_2024))


QUESTIONS: dict[str, Question] = {
    "q1": Question("q1", _turns(Q1), _need((SOFA,), SUMMARY)),
    "q2": Question("q2", _turns(Q1, A1, Q2), _need((SOFA,), INVENTORY)),
    "q3": Question("q3", _turns(Q1, A1, Q2, A2, Q3), _need((SOFA, RUG), INVENTORY)),
    # Negative control: Q3 on a new thread must not find Sofas.
    "nc": Question("nc", _turns(Q3), forbidden=frozenset({SOFA}), needs_data=False),
}


def _previous(analysis: str) -> dict[str, Any]:
    return {
        "analysis": analysis,
        "categories": ["Sofas"],
        "period_start": Q4_2025[0],
        "period_end": Q4_2025[1],
        "compare_to": "same_period_last_year",
    }


# Spike v5 (week3-plan.md §3.9). In v4, 38 of 40 plans for q3 left out Sofas:
# the model treats the figures in the previous answer as available, whatever
# the prompt says. Under --carries, code adds the queries the previous turn ran,
# assuming that turn planned correctly; "show" also tells the model about them.
PREVIOUS_PLAN: dict[str, list[dict[str, Any]]] = {
    "q2": [_previous(SUMMARY)],
    "q3": [_previous(INVENTORY)],
}
CARRIES = ("off", "merge", "show")
CARRY_NOTE = (
    "\n\nThese queries from the previous turn run again automatically with this plan: "
    "{queries}. Do not repeat them; request the additional data the latest question needs."
)


# --- periods ---------------------------------------------------------------


def _parse(value: str) -> date:
    return date.fromisoformat(value[:10])


def _shift_year(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year - 1, day=28)


def _add_months(first_of_month: date, months: int) -> date:
    index = first_of_month.year * 12 + first_of_month.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def comparison_period(period: tuple[str, str], compare_to: str) -> tuple[str, str] | None:
    """The second period a query returns, or None for compare_to = none."""
    start, end = _parse(period[0]), _parse(period[1])
    if compare_to == "same_period_last_year":
        return (_shift_year(start).isoformat(), _shift_year(end).isoformat())
    if compare_to == "previous_period":
        day_before = start - timedelta(days=1)
        is_quarter = (
            start.day == 1
            and start.month in (1, 4, 7, 10)
            and end == _add_months(start, 3) - timedelta(days=1)
        )
        if is_quarter:
            return (_add_months(start, -3).isoformat(), day_before.isoformat())
        length = end - start + timedelta(days=1)
        return ((start - length).isoformat(), day_before.isoformat())
    return None


# --- scoring ---------------------------------------------------------------


def query_is_valid(query: Any) -> bool:
    if not isinstance(query, dict):
        return False
    categories = query.get("categories")
    if not (
        isinstance(categories, list)
        and 1 <= len(categories) <= 5
        and all(isinstance(c, str) and c.strip() for c in categories)
        and query.get("analysis") in ANALYSES
        and query.get("compare_to") in COMPARISONS
        and isinstance(query.get("period_start"), str)
        and isinstance(query.get("period_end"), str)
    ):
        return False
    try:
        return _parse(query["period_start"]) <= _parse(query["period_end"])
    except ValueError:
        return False


def coverage(query: dict[str, Any]) -> set[tuple[str, str, tuple[str, str]]]:
    period = (query["period_start"][:10], query["period_end"][:10])
    periods = {period}
    other = comparison_period(period, query["compare_to"])
    if other:
        periods.add(other)
    return {(_norm(c), query["analysis"], p) for c in query["categories"] for p in periods}


@dataclass
class Score:
    passed: bool
    valid: bool
    missing: list[str] = field(default_factory=list)
    forbidden_found: list[str] = field(default_factory=list)


def score(queries: list[Any] | None, question: Question) -> Score:
    """Score one plan. `queries` is None when the model requested no data.

    A plan passes when every query is well formed, it covers every required
    (category, analysis, period), and it names no forbidden category. Extra
    queries are allowed.
    """
    if queries is None:
        if question.needs_data:
            return Score(False, True, missing=["no data requested"])
        return Score(True, True)
    valid = bool(queries) and all(query_is_valid(q) for q in queries)
    names = {
        _norm(c)
        for q in queries
        if isinstance(q, dict) and isinstance(q.get("categories"), list)
        for c in q["categories"]
        if isinstance(c, str)
    }
    forbidden = sorted(names & question.forbidden)
    covered: set = set()
    for q in queries:
        if query_is_valid(q):
            covered |= coverage(q)
    missing = sorted(f"{c} {a} {p[0]}..{p[1]}" for c, a, p in question.required - covered)
    passed = valid and not missing and not forbidden
    return Score(passed, valid, missing, forbidden)


def extract_queries(contract: str, content: list[dict[str, Any]]) -> tuple[list[Any] | None, int]:
    """Plan queries from a Converse message, and how many toolUse blocks it held."""
    uses = [b["toolUse"] for b in content if "toolUse" in b]
    if not uses:
        return None, 0
    queries: list[Any] = []
    for use in uses:
        payload = use.get("input")
        if contract == "A" and use.get("name") == "query_sales":
            queries.append(payload)
        elif contract == "B" and use.get("name") == "submit_plan" and isinstance(payload, dict):
            items = payload.get("queries")
            queries.extend(items if isinstance(items, list) else [items])
        else:
            queries.append({"unexpected_tool": use.get("name")})
    return queries, len(uses)


# --- running ---------------------------------------------------------------


@dataclass
class Sample:
    contract: str
    effort: str
    question: str
    carry: str = "off"
    # Queries added by code from the previous turn; scored together with `queries`.
    carried: list[Any] = field(default_factory=list)
    ok: bool = False
    error: str | None = None
    stop_reason: str | None = None
    wall_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_chars: int = 0
    tool_uses: int = 0
    passed: bool = False
    valid: bool | None = None
    missing: list[str] = field(default_factory=list)
    forbidden_found: list[str] = field(default_factory=list)
    queries: list[Any] | None = None
    text: str = ""


def build_request(
    model: str, contract: str, effort: str, question: Question, carry: str = "off"
) -> dict[str, Any]:
    system = PLANNER_SYSTEM.format(how=CONTRACTS[contract]["how"])
    previous = PREVIOUS_PLAN.get(question.key)
    if carry == "show" and previous:
        system += CARRY_NOTE.format(queries=json.dumps(previous))
    request: dict[str, Any] = {
        "modelId": model,
        "system": [{"text": system}],
        "messages": question.messages,
        "toolConfig": {"tools": [CONTRACTS[contract]["tool"]]},
        "inferenceConfig": {"maxTokens": MAX_TOKENS},
    }
    if EFFORTS[effort]:
        request["additionalModelRequestFields"] = EFFORTS[effort]
    return request


def run_one(
    client, model: str, contract: str, effort: str, question: Question, carry: str = "off"
) -> Sample:
    sample = Sample(contract, effort, question.key, carry)
    if carry != "off":
        sample.carried = list(PREVIOUS_PLAN.get(question.key, []))
    started = time.perf_counter()
    try:
        response = client.converse(**build_request(model, contract, effort, question, carry))
    except (ClientError, BotoCoreError) as exc:
        sample.wall_s = time.perf_counter() - started
        if isinstance(exc, ClientError):
            err = exc.response.get("Error", {})
            sample.error = f"{err.get('Code')}: {err.get('Message', '')[:200]}"
        else:
            sample.error = f"{type(exc).__name__}: {str(exc)[:200]}"
        return sample
    sample.wall_s = time.perf_counter() - started
    sample.ok = True
    sample.stop_reason = response.get("stopReason")
    usage = response.get("usage", {})
    sample.input_tokens = usage.get("inputTokens")
    sample.output_tokens = usage.get("outputTokens")
    content = response["output"]["message"]["content"]
    for block in content:
        if "text" in block:
            sample.text += block["text"]
        elif "reasoningContent" in block:
            sample.reasoning_chars += len(
                block["reasoningContent"].get("reasoningText", {}).get("text", "")
            )
    sample.text = sample.text[:300]
    sample.queries, sample.tool_uses = extract_queries(contract, content)
    # No tool call is the model asking back; carried queries do not turn that into a plan.
    planned = None if sample.queries is None else sample.queries + sample.carried
    result = score(planned, question)
    sample.passed, sample.valid = result.passed, result.valid
    sample.missing, sample.forbidden_found = result.missing, result.forbidden_found
    return sample


# --- decision rule (week3-plan.md §3.8, §3.9) -------------------------------

PASS_SHARE = 0.9  # 9 of 10
# (contract, carry, effort), most preferred first. With carry "off" only, this
# is the v4 order: B-low, B-default, A-low, A-default.
PREFERENCE = [
    (contract, carry, effort)
    for carry in ("show", "merge", "off")
    for contract in ("B", "A")
    for effort in ("low", "default")
]


def _cell(s: Sample) -> tuple[str, str, str]:
    return (s.contract, s.carry, s.effort)


def cell_passes(samples: list[Sample], questions: list[str]) -> bool:
    """Every question passes in at least 90% of attempts; no truncated plan; no errors."""
    if any(s.error or s.stop_reason == "max_tokens" for s in samples):
        return False
    for key in questions:
        attempts = [s for s in samples if s.question == key]
        if not attempts or sum(s.passed for s in attempts) < PASS_SHARE * len(attempts):
            return False
    return True


def decide(samples: list[Sample], questions: list[str]) -> tuple[str, str, str] | None:
    """The preferred passing (contract, carry, effort), or None: stop, do not write plan()."""
    for key in PREFERENCE:
        cell = [s for s in samples if _cell(s) == key]
        if cell and cell_passes(cell, questions):
            return key
    return None


# --- report ----------------------------------------------------------------


def _median_max(values: list[float]) -> str:
    return f"{statistics.median(values):.2f} / {max(values):.2f}" if values else "-"


def report(samples: list[Sample], questions: list[str]) -> str:
    lines = [
        "| contract | carry | effort | question | n | errors | valid | PASS | toolUse per response "
        "| wall median / max (s) | output tokens | reasoning chars |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    cells = sorted({_cell(s) for s in samples})
    for contract, carry, effort in cells:
        for key in questions:
            group = [
                s for s in samples if _cell(s) == (contract, carry, effort) and s.question == key
            ]
            if not group:
                continue
            ok = [s for s in group if s.ok]
            uses = dict(sorted(Counter(s.tool_uses for s in ok).items()))
            lines.append(
                f"| {contract} | {carry} | {effort} | {key} | {len(group)} "
                f"| {len(group) - len(ok)} "
                f"| {sum(bool(s.valid) for s in ok)} | {sum(s.passed for s in group)} | {uses} "
                f"| {_median_max([s.wall_s for s in ok if s.wall_s is not None])} "
                f"| {round(statistics.mean(s.output_tokens or 0 for s in ok)) if ok else '-'} "
                f"| {round(statistics.mean(s.reasoning_chars for s in ok)) if ok else '-'} |"
            )
    truncated = sum(s.stop_reason == "max_tokens" for s in samples)
    lines.append(f"\nstop_reason max_tokens: {truncated}")
    for key in cells:
        cell = [s for s in samples if _cell(s) == key]
        verdict = "PASS" if cell_passes(cell, questions) else "fail"
        lines.append(f"cell {'/'.join(key)}: {verdict}")
    chosen = decide(samples, questions)
    lines.append(
        f"DECISION (§3.8-3.9): contract {chosen[0]}, carry {chosen[1]}, effort {chosen[2]}"
        if chosen
        else "DECISION (§3.8-3.9): STOP - no cell passes; do not write plan(), read the samples"
    )
    return "\n".join(lines)


def raw_samples(samples: list[Sample], questions: list[str]) -> str:
    """One passing and up to two failing plans per group. Read these before the table.

    Only what the model planned is printed; carried queries are the same every time.
    """
    out = ["", "Raw samples (read before the table; model's own queries, without carried):"]
    for cell_key in sorted({_cell(s) for s in samples}):
        label = "/".join(cell_key)
        for key in questions:
            group = [s for s in samples if _cell(s) == cell_key and s.question == key and s.ok]
            picks = [s for s in group if s.passed][:1] + [s for s in group if not s.passed][:2]
            for s in picks:
                plan = json.dumps(s.queries)[:300] if s.queries is not None else repr(s.text[:150])
                why = "" if s.passed else f"  missing={s.missing} forbidden={s.forbidden_found}"
                tag = "ok  " if s.passed else "FAIL"
                out.append(f"  {tag} {label}/{key} uses={s.tool_uses}: {plan}{why}")
    return "\n".join(out)


# --- dry run ---------------------------------------------------------------


class StubClient:
    """Answers like a well-behaved model, so --dry-run exercises everything but AWS."""

    def converse(self, **request: Any) -> dict[str, Any]:
        last = request["messages"][-1]["content"][0]["text"]
        history = len(request["messages"])
        name = request["toolConfig"]["tools"][0]["toolSpec"]["name"]
        if last == Q3 and history == 1:
            content = [{"text": "Which category should Area Rugs be compared with?"}]
            return self._response(content, "end_turn")
        analysis = SUMMARY if last == Q1 else INVENTORY
        categories = ["Sofas", "Area Rugs"] if last == Q3 else ["Sofas"]
        query = {
            "analysis": analysis,
            "categories": categories,
            "period_start": Q4_2025[0],
            "period_end": Q4_2025[1],
            "compare_to": "same_period_last_year",
        }
        payload = query if name == "query_sales" else {"queries": [query]}
        content = [
            {"reasoningContent": {"reasoningText": {"text": "Plan the query."}}},
            {"toolUse": {"toolUseId": "t1", "name": name, "input": payload}},
        ]
        return self._response(content, "tool_use")

    @staticmethod
    def _response(content: list[dict[str, Any]], stop: str) -> dict[str, Any]:
        return {
            "output": {"message": {"role": "assistant", "content": content}},
            "stopReason": stop,
            "usage": {"inputTokens": 600, "outputTokens": 120},
        }


# --- main ------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--runs", type=int, default=10, help="attempts per cell and question")
    parser.add_argument("--contracts", default="A,B")
    parser.add_argument("--efforts", default="low,default")
    parser.add_argument("--carries", default="off", help="off (v4), merge, show (v5, §3.9)")
    parser.add_argument("--questions", default="q1,q2,q3,nc")
    parser.add_argument("--json", type=Path, help="write every sample here")
    parser.add_argument("--dry-run", action="store_true", help="stub client, no AWS calls")
    args = parser.parse_args(argv)

    contracts = args.contracts.split(",")
    efforts = args.efforts.split(",")
    carries = args.carries.split(",")
    questions = args.questions.split(",")
    for name, chosen, known in (
        ("contract", contracts, CONTRACTS),
        ("effort", efforts, EFFORTS),
        ("carry", carries, CARRIES),
        ("question", questions, QUESTIONS),
    ):
        unknown = [c for c in chosen if c not in known]
        if unknown:
            parser.error(f"unknown {name}: {unknown}")

    if args.dry_run:
        client = StubClient()
    else:
        # One attempt per call: a throttle shows up as an error, not as a slow sample.
        config = Config(
            retries={"mode": "standard", "total_max_attempts": 1},
            connect_timeout=5,
            read_timeout=60,
        )
        client = boto3.client("bedrock-runtime", region_name=args.region, config=config)

    total = args.runs * len(contracts) * len(carries) * len(efforts) * len(questions)
    print(
        f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC  {args.model}  {args.region}  "
        f"botocore {botocore.__version__}  Python {platform.python_version()}  "
        f"{total} calls{'  (dry run)' if args.dry_run else ''}",
        flush=True,
    )

    samples: list[Sample] = []
    # Interleaved, so a slow minute on the service spreads across every cell.
    for run in range(args.runs):
        for contract in contracts:
            for carry in carries:
                for effort in efforts:
                    for key in questions:
                        question = QUESTIONS[key]
                        samples.append(
                            run_one(client, args.model, contract, effort, question, carry)
                        )
        done = len(samples)
        failed = sum(1 for s in samples if s.error)
        print(f"  run {run + 1}/{args.runs}: {done}/{total} calls, {failed} errors", flush=True)

    print(raw_samples(samples, questions))
    print()
    print(report(samples, questions))
    errors = Counter(s.error for s in samples if s.error)
    for message, count in errors.most_common(5):
        print(f"error x{count}: {message}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "region": args.region,
                    "ran_at": datetime.now(UTC).isoformat(),
                    "dry_run": args.dry_run,
                    "system": PLANNER_SYSTEM,
                    "carry_note": CARRY_NOTE,
                    "previous_plan": PREVIOUS_PLAN,
                    "samples": [asdict(s) for s in samples],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
