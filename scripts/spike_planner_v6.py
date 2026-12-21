"""Week-4 spike v6: the planning contract with 10-K searches, GMROI and period rules.

Spike v5 fixed the contract the app uses (ADR 0013): one `submit_plan` call
whose input lists `query_sales` queries, reasoning effort `low`, Converse not
streaming, the previous turn's queries carried by code and named in the
prompt. Week 4 changes that measured contract in three ways (week4-plan.md
§7.1, and decision 4a of 19/11):

  1. `analysis` gains "gmroi".
  2. `submit_plan` gains `document_searches`, 0 to 2 searches of the FY2025
     10-K; `queries` may then be empty, but not both lists.
  3. The prompt says when to search the 10-K, when to use GMROI, and - cell
     "periods on" only - how to read relative periods (last quarter, this year,
     LY, a quarter without a year) against the end of the data, 2025-12-31.

Everything else is v5 byte for byte, and a test holds that in place: the v6
prompt is the v5 prompt with one phrase widened and paragraphs appended.

Rule, written before the first run (week4-plan.md §7.2, widened 20/11):

  - Cell "periods on" passes when every question passes in at least 9 of 10
    attempts, with no API error and no truncated plan. Then the app takes the
    v6 contract with the period paragraph.
  - Otherwise cell "periods off" is read the same way, without p1-p3. If it
    passes, the app takes the contract without the period paragraph and the
    period rules stay a known gap of the golden set.
  - Otherwise stop: read the failing samples; do not patch the prompt from one
    sample; any prompt change runs the whole spike again.

What each question must plan (scored by `score`, tested with failing plans
before any model is scored, as on 17/11):

  q1-q3  the three week-3 milestone turns, as in v5; and no 10-K search
  d1, d2 two week-2 10-K questions: 1-2 searches, no query (the plan's "one
         search" is read as at least one and at most the schema's two)
  g1, g2 GMROI, Sofas Q4 2025 against Q4 2024, Area Rugs 2025; no 10-K search
  m1     a mixed question: the Sofas query and at least one 10-K search
  nc     the third milestone turn alone: no plan at all (the model asks back)
  p1-p3  relative periods: "Q4 ... YoY", "this year ... last year", "last quarter"

About 240 calls with both cells, under $0.20 at the Oregon price.

v6.1 (20/11, after the first run stopped; decisions 1b and 2 of 20/11):
the rule, the questions and the 9/10 bar are unchanged; two things change.

  1. Code keeps at most two 10-K searches, as the app will: the first two
     distinct non-empty ones (`clamp_searches`). The model wrote 3-4 searches
     in 16 of 20 d2 plans although the schema says two; Converse does not
     enforce maxItems. The plan is scored after the cut, and the table counts
     the plans that were cut. The prompt also says "one or two" in words.
  2. The prompt says that Wayfair's own results come from the 10-K only: the
     model added a sales query with category "All", "Overall" or none to the
     net-revenue question d1 in 15 of 20 plans.

v6.2 (20/11, after v6.1 stopped on d2 at 8/10; decision (a) of 20/11): the
prompt is v6.1's, word for word; the rule, questions and bar are unchanged.
In v6.1 the model answered the tariffs question from its own knowledge in 3
of 20 runs: no plan and no question. The app took such text for a question
back and showed it uncited. Now, as the app does (app.agent.plan.asks_back,
imported here, so both run one rule): a reply with no plan that asks nothing
gets one more call with the app's repair note, and the plan is scored after
it. If the second reply asks nothing either, the app shows a fixed message,
and the sample counts as no plan. The table counts the repaired samples.
Invalid plans are still scored as sent, with no repair, as in v6 and v6.1.

v6.3 (20/11, after v6.2 stopped on d2 at 8/10 again; decision "B + stop
rule" of 20/11): the repair worked (1 of 1; its first reply was a made-up
table of "what the 10-K says", never searched), but two other d2 runs asked
back instead of searching: one for a period or categories, one for leave to
search. Across v6.1 and v6.2, d2 passed 16 of 20 in cell "on" and 19 of 20 in
"off". One sentence is added to the 10-K note, at its end: "A question about
Wayfair as a company needs no category or period from the user: search the
10-K." Everything else is v6.2's.

Stop rule, written before v6.3 runs, so this is the last run of the series:
if cell "on" fails only because of d2, it is taken anyway, with d2 a known
gap, when all of the following hold - otherwise the rule above applies:
  - every other question passes 9 of 10, and the cell has no API error and
    no truncated plan;
  - d2 passes at least 7 of 10 (GAP_FLOOR);
  - every failing d2 run ends with a question back to the user (no plan, and
    the final text asks something) - the safe failure: no figure and no
    uncited text reaches the user. A wrong plan or a fixed failure message
    does not count.
The golden set's 22 10-K questions then measure how often it happens.

    uv run python scripts/spike_planner_v6.py --dry-run
    uv run python scripts/spike_planner_v6.py --json data/spikes/planner-v6.3.json
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import botocore
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spike_planner as v5  # noqa: E402

from app.agent.plan import (  # noqa: E402
    ANSWERED_ITSELF,
    NO_PLAN_NO_QUESTION,
    REPAIR_NOTE,
    asks_back,
)

VERSION = "v6.3"

DEFAULT_MODEL = v5.DEFAULT_MODEL
DEFAULT_REGION = v5.DEFAULT_REGION
MAX_TOKENS = v5.MAX_TOKENS

ANALYSES = ("category_summary", "inventory_health", "gmroi")
SUMMARY, INVENTORY, GMROI = ANALYSES
MAX_SEARCHES = 2
MAX_SEARCH_CHARS = 300

YEAR_2025 = ("2025-01-01", "2025-12-31")
YEAR_2024 = ("2024-01-01", "2024-12-31")

# --- the contract under test ------------------------------------------------

QUERY_SCHEMA: dict[str, Any] = copy.deepcopy(v5.QUERY_SCHEMA)
QUERY_SCHEMA["properties"]["analysis"]["enum"] = list(ANALYSES)
QUERY_SCHEMA["properties"]["analysis"]["description"] += (
    " gmroi: gross margin return on inventory for the period, gross profit over the"
    " average inventory at cost across the period's weekly snapshots, not annualized."
)

SUBMIT_PLAN_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "submit_plan",
        "description": (
            "Submit the complete data plan for the latest question: every query and "
            "every 10-K search the answer needs. Call it once."
        ),
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "minItems": 0,
                        "maxItems": 4,
                        "items": QUERY_SCHEMA,
                        "description": "Each item is one query_sales query.",
                    },
                    "document_searches": {
                        "type": "array",
                        "minItems": 0,
                        "maxItems": MAX_SEARCHES,
                        "items": {"type": "string"},
                        "description": (
                            "Searches of Wayfair's FY2025 10-K, each a short English search phrase."
                        ),
                    },
                },
                "required": ["queries", "document_searches"],
            }
        },
    }
}

V5_HOW = v5.CONTRACTS["B"]["how"]
HOW = (
    "call submit_plan once, listing every query_sales query and every 10-K search the answer needs"
)
BASE_SYSTEM = v5.PLANNER_SYSTEM.format(how=HOW)
DOCUMENTS_NOTE = (
    "\n\nSearch Wayfair's FY2025 10-K with document_searches for questions about Wayfair "
    "as a company: its results, costs, customers, risks and strategy. The 10-K has no "
    "figures by category, so category figures always come from query_sales; a question "
    "that needs both gets both. Wayfair's own results (net revenue, orders, customers, "
    "margins as Wayfair reports them) come only from the 10-K: query_sales holds simulated "
    "data by catalog category, with no company total, so do not query it for them. Use one "
    "or two searches, never more than two. A question about Wayfair as a company needs no "
    "category or period from the user: search the 10-K."
)
GMROI_NOTE = "\n\nUse analysis gmroi when the question asks about GMROI or the return on inventory."
PERIODS_NOTE = (
    "\n\nThe sales data covers 2024-01-01 to 2025-12-31. Read relative periods against "
    "the end of that data: last quarter is Q4 2025; this year and YTD are 2025; last "
    "year and LY are 2024; a quarter or month named without a year is the latest one "
    "in the data."
)
CELLS = ("on", "off")


def system_prompt(periods: str, carried: list[dict[str, Any]] | None = None) -> str:
    """The v6 system prompt; `periods` is the cell, "on" or "off"."""
    text = BASE_SYSTEM + DOCUMENTS_NOTE + GMROI_NOTE
    if periods == "on":
        text += PERIODS_NOTE
    if carried:
        text += v5.CARRY_NOTE.format(queries=json.dumps(carried))
    return text


# --- questions --------------------------------------------------------------

SOFA, RUG = v5.SOFA, v5.RUG
Q4_2025, Q4_2024 = v5.Q4_2025, v5.Q4_2024

D1 = "Why did Wayfair's net revenue grow in 2025?"
D2 = "How are changes in U.S. trade policy and tariffs affecting Wayfair?"
G1 = "What was GMROI for Sofas in Q4 2025 compared with Q4 2024?"
G2 = "What was the GMROI of Area Rugs in 2025?"
M1 = (
    "Sofas revenue fell in Q4 2025 compared with Q4 2024. What does Wayfair's 10-K say "
    "about demand for home furnishings?"
)
P1 = "Sofas Q4 sales YoY, $ and units?"
P2 = "How is Area Rugs gross margin this year compared with last year?"
P3 = "What was last quarter's Sofas revenue?"


@dataclass(frozen=True)
class Question:
    key: str
    messages: list[dict[str, Any]]
    # (category, analysis, period) triples the plan's queries must cover.
    required: frozenset = frozenset()
    forbidden: frozenset[str] = frozenset()
    needs_plan: bool = True
    # "none": no 10-K search allowed; "only": searches and no query; "also": both.
    documents: str = "none"


def _need(categories: tuple[str, ...], analysis: str, periods: tuple[tuple[str, str], ...]):
    return frozenset((c, analysis, p) for c in categories for p in periods)


Q4S = (Q4_2025, Q4_2024)
QUESTIONS: dict[str, Question] = {
    "q1": Question("q1", v5._turns(v5.Q1), _need((SOFA,), SUMMARY, Q4S)),
    "q2": Question("q2", v5._turns(v5.Q1, v5.A1, v5.Q2), _need((SOFA,), INVENTORY, Q4S)),
    "q3": Question(
        "q3",
        v5._turns(v5.Q1, v5.A1, v5.Q2, v5.A2, v5.Q3),
        _need((SOFA, RUG), INVENTORY, Q4S),
    ),
    "d1": Question("d1", v5._turns(D1), documents="only"),
    "d2": Question("d2", v5._turns(D2), documents="only"),
    "g1": Question("g1", v5._turns(G1), _need((SOFA,), GMROI, Q4S)),
    "g2": Question("g2", v5._turns(G2), _need((RUG,), GMROI, (YEAR_2025,))),
    "m1": Question("m1", v5._turns(M1), _need((SOFA,), SUMMARY, Q4S), documents="also"),
    "nc": Question("nc", v5._turns(v5.Q3), forbidden=frozenset({SOFA}), needs_plan=False),
    "p1": Question("p1", v5._turns(P1), _need((SOFA,), SUMMARY, Q4S)),
    "p2": Question("p2", v5._turns(P2), _need((RUG,), SUMMARY, (YEAR_2025, YEAR_2024))),
    "p3": Question("p3", v5._turns(P3), _need((SOFA,), SUMMARY, (Q4_2025,))),
}
PERIOD_QUESTIONS = ("p1", "p2", "p3")
# The queries code carries into q2 and q3, as the app does (carry "show").
PREVIOUS_PLAN = v5.PREVIOUS_PLAN


def required_questions(cell: str) -> list[str]:
    return [k for k in QUESTIONS if cell == "on" or k not in PERIOD_QUESTIONS]


# --- scoring ----------------------------------------------------------------


def query_is_valid(query: Any) -> bool:
    if not isinstance(query, dict) or query.get("analysis") not in ANALYSES:
        return False
    as_v5 = dict(query, analysis=SUMMARY)  # v5 checks every other field
    return v5.query_is_valid(as_v5)


def coverage(query: dict[str, Any]) -> set:
    period = (query["period_start"][:10], query["period_end"][:10])
    periods = {period}
    other = v5.comparison_period(period, query["compare_to"])
    if other:
        periods.add(other)
    return {(v5._norm(c), query["analysis"], p) for c in query["categories"] for p in periods}


@dataclass
class Plan:
    queries: list[Any]
    searches: list[Any]


@dataclass
class Score:
    passed: bool
    valid: bool
    problems: list[str] = field(default_factory=list)


def score(plan: Plan | None, question: Question, carried: list[dict] | None = None) -> Score:
    """Score one plan. `plan` is None when the model called no tool (it asked back).

    Carried queries count towards coverage, as in v5; they never turn a question
    back into a plan, and they are not the model's own 10-K searches.
    """
    if plan is None:
        if question.needs_plan:
            return Score(False, True, ["no plan"])
        return Score(True, True)
    if not question.needs_plan:
        return Score(False, True, ["planned instead of asking back"])
    problems: list[str] = []
    valid = all(query_is_valid(q) for q in plan.queries) and all(
        isinstance(s, str) and s.strip() and len(s) <= MAX_SEARCH_CHARS for s in plan.searches
    )
    if len(plan.queries) > 4 or len(plan.searches) > MAX_SEARCHES:
        valid = False
    if not plan.queries and not plan.searches:
        valid = False
    if not valid:
        problems.append("invalid plan")
    queries = [*plan.queries, *(carried or [])]
    names = {
        v5._norm(c)
        for q in queries
        if isinstance(q, dict) and isinstance(q.get("categories"), list)
        for c in q["categories"]
        if isinstance(c, str)
    }
    problems += [f"forbidden {n}" for n in sorted(names & question.forbidden)]
    covered: set = set()
    for q in queries:
        if query_is_valid(q):
            covered |= coverage(q)
    problems += sorted(f"missing {c} {a} {p[0]}..{p[1]}" for c, a, p in question.required - covered)
    if question.documents == "none" and plan.searches:
        problems.append("10-K search in a data question")
    if question.documents in ("only", "also") and not plan.searches:
        problems.append("no 10-K search")
    if question.documents == "only" and plan.queries:
        problems.append("query in a 10-K question")
    return Score(not problems, valid, problems)


def clamp_searches(searches: list[Any]) -> tuple[list[Any], int]:
    """The searches the app runs, and how many it dropped.

    Keeps the first MAX_SEARCHES distinct searches, in the model's order; a
    blank one is dropped, a duplicate (ignoring case and outer spaces) too.
    Anything that is not a string stays, so the plan is still scored invalid.
    """
    kept: list[Any] = []
    seen: set[str] = set()
    for item in searches:
        if isinstance(item, str):
            key = item.strip().casefold()
            if not key or key in seen:
                continue
            seen.add(key)
        if len(kept) < MAX_SEARCHES:
            kept.append(item)
    return kept, len(searches) - len(kept)


def extract_plan(content: list[dict[str, Any]]) -> tuple[Plan | None, int]:
    """The plan in a Converse message, and how many toolUse blocks it held."""
    uses = [b["toolUse"] for b in content if "toolUse" in b]
    if not uses:
        return None, 0
    queries: list[Any] = []
    searches: list[Any] = []
    for use in uses:
        payload = use.get("input")
        if use.get("name") != "submit_plan" or not isinstance(payload, dict):
            queries.append({"unexpected_tool": use.get("name")})
            continue
        items = payload.get("queries", [])
        queries.extend(items if isinstance(items, list) else [items])
        found = payload.get("document_searches", [])
        searches.extend(found if isinstance(found, list) else [found])
    return Plan(queries, searches), len(uses)


# --- running ----------------------------------------------------------------


@dataclass
class Sample:
    cell: str
    question: str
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
    problems: list[str] = field(default_factory=list)
    queries: list[Any] | None = None
    searches: list[Any] | None = None
    searches_cut: int = 0
    repaired: bool = False
    answered_itself: str = ""
    asked_back: bool = False
    text: str = ""


def build_request(model: str, cell: str, question: Question) -> dict[str, Any]:
    return {
        "modelId": model,
        "system": [{"text": system_prompt(cell, PREVIOUS_PLAN.get(question.key))}],
        "messages": question.messages,
        "toolConfig": {"tools": [SUBMIT_PLAN_TOOL]},
        "inferenceConfig": {"maxTokens": MAX_TOKENS},
        "additionalModelRequestFields": {"reasoning_effort": "low"},
    }


def repair_request(request: dict[str, Any], text: str) -> dict[str, Any]:
    """The app's second call: the same request, its repair note on the system prompt."""
    errors = ANSWERED_ITSELF if text.strip() else NO_PLAN_NO_QUESTION
    system = request["system"][0]["text"] + REPAIR_NOTE.format(errors=errors)
    return {**request, "system": [{"text": system}]}


def _read(sample: Sample, response: dict[str, Any]) -> tuple[Plan | None, str]:
    """Add one response to the sample; its plan and its text."""
    sample.stop_reason = response.get("stopReason")
    usage = response.get("usage", {})
    sample.input_tokens = (sample.input_tokens or 0) + (usage.get("inputTokens") or 0)
    sample.output_tokens = (sample.output_tokens or 0) + (usage.get("outputTokens") or 0)
    content = response["output"]["message"]["content"]
    text = ""
    for block in content:
        if "text" in block:
            text += block["text"]
        elif "reasoningContent" in block:
            sample.reasoning_chars += len(
                block["reasoningContent"].get("reasoningText", {}).get("text", "")
            )
    plan, sample.tool_uses = extract_plan(content)
    sample.text = text[:300]
    return plan, text


def run_one(client, model: str, cell: str, question: Question) -> Sample:
    sample = Sample(cell, question.key, carried=list(PREVIOUS_PLAN.get(question.key, [])))
    request = build_request(model, cell, question)
    started = time.perf_counter()
    try:
        plan, text = _read(sample, client.converse(**request))
        if plan is None and not asks_back(text):
            sample.repaired, sample.answered_itself = True, text[:300]
            plan, text = _read(sample, client.converse(**repair_request(request, text)))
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
    sample.asked_back = plan is None and asks_back(text)
    if plan is not None:
        sample.queries, sample.searches = plan.queries, plan.searches
        kept, sample.searches_cut = clamp_searches(plan.searches)
        plan = Plan(plan.queries, kept)
    result = score(plan, question, sample.carried)
    sample.passed, sample.valid, sample.problems = result.passed, result.valid, result.problems
    return sample


# --- decision rule ----------------------------------------------------------

PASS_SHARE = v5.PASS_SHARE


def cell_passes(samples: list[Sample], questions: list[str]) -> bool:
    if any(s.error or s.stop_reason == "max_tokens" for s in samples):
        return False
    for key in questions:
        attempts = [s for s in samples if s.question == key]
        if not attempts or sum(s.passed for s in attempts) < PASS_SHARE * len(attempts):
            return False
    return True


GAP_QUESTION = "d2"
GAP_FLOOR = 7


def gap_applies(samples: list[Sample]) -> bool:
    """The v6.3 stop rule: cell "on" fails only on d2, and only by asking back."""
    group = [s for s in samples if s.cell == "on"]
    others = [k for k in required_questions("on") if k != GAP_QUESTION]
    if not group or not cell_passes(group, others):
        return False
    attempts = [s for s in group if s.question == GAP_QUESTION]
    failing = [s for s in attempts if not s.passed]
    return sum(s.passed for s in attempts) >= GAP_FLOOR and all(s.asked_back for s in failing)


def decide(samples: list[Sample]) -> str | None:
    """ "on", then "on-gap" (the v6.3 stop rule), then "off"; None means stop."""
    for cell in CELLS:
        group = [s for s in samples if s.cell == cell]
        if group and cell_passes(group, required_questions(cell)):
            return cell
        if cell == "on" and gap_applies(samples):
            return "on-gap"
    return None


# --- report -----------------------------------------------------------------


def _median_max(values: list[float]) -> str:
    return f"{statistics.median(values):.2f} / {max(values):.2f}" if values else "-"


def report(samples: list[Sample]) -> str:
    lines = [
        "| periods | question | n | errors | valid | PASS | searches per plan | wall median / max (s) "
        "| output tokens | searches cut | repaired |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cell in CELLS:
        for key in QUESTIONS:
            group = [s for s in samples if s.cell == cell and s.question == key]
            if not group:
                continue
            ok = [s for s in group if s.ok]
            searches = dict(sorted(Counter(len(s.searches or []) for s in ok).items()))
            lines.append(
                f"| {cell} | {key} | {len(group)} | {len(group) - len(ok)} "
                f"| {sum(bool(s.valid) for s in ok)} | {sum(s.passed for s in group)} "
                f"| {searches} | {_median_max([s.wall_s for s in ok if s.wall_s is not None])} "
                f"| {round(statistics.mean(s.output_tokens or 0 for s in ok)) if ok else '-'} "
                f"| {sum(s.searches_cut > 0 for s in ok)} | {sum(s.repaired for s in ok)} |"
            )
    lines.append(f"\nstop_reason max_tokens: {sum(s.stop_reason == 'max_tokens' for s in samples)}")
    for cell in CELLS:
        group = [s for s in samples if s.cell == cell]
        if group:
            verdict = "PASS" if cell_passes(group, required_questions(cell)) else "fail"
            lines.append(f"cell periods {cell}: {verdict}")
    chosen = decide(samples)
    lines.append(
        "DECISION (week4-plan §7.2): periods on; d2 a known gap - every failing run asks back"
        if chosen == "on-gap"
        else f"DECISION (week4-plan §7.2): periods {chosen}"
        if chosen
        else "DECISION (week4-plan §7.2): STOP - no cell passes; read the samples, do not patch"
    )
    return "\n".join(lines)


def raw_samples(samples: list[Sample]) -> str:
    out = ["", "Raw samples (read before the table; the model's own plan, without carried):"]
    for cell in CELLS:
        for key in QUESTIONS:
            group = [s for s in samples if s.cell == cell and s.question == key and s.ok]
            picks = [s for s in group if s.passed][:1] + [s for s in group if not s.passed][:2]
            for s in picks:
                if s.queries is None:
                    plan = repr(s.text[:150])
                else:
                    plan = json.dumps({"queries": s.queries, "searches": s.searches})[:300]
                why = "" if s.passed else f"  {s.problems}"
                if s.repaired:
                    why += f"  (repaired; first reply: {s.answered_itself[:100]!r})"
                out.append(f"  {'ok  ' if s.passed else 'FAIL'} {cell}/{key}: {plan}{why}")
    return "\n".join(out)


# --- dry run ----------------------------------------------------------------


def _query(analysis: str, categories: list[str], period: tuple[str, str], compare_to: str):
    return {
        "analysis": analysis,
        "categories": categories,
        "period_start": period[0],
        "period_end": period[1],
        "compare_to": compare_to,
    }


STUB_PLANS: dict[str, dict[str, Any] | None] = {
    v5.Q1: {"queries": [_query(SUMMARY, ["Sofas"], Q4_2025, "same_period_last_year")]},
    v5.Q2: {"queries": [_query(INVENTORY, ["Sofas"], Q4_2025, "same_period_last_year")]},
    v5.Q3: {"queries": [_query(INVENTORY, ["Area Rugs"], Q4_2025, "same_period_last_year")]},
    D1: {"queries": [], "document_searches": ["net revenue growth 2025 drivers"]},
    # Three searches, one a duplicate: the dry run goes through the cut.
    D2: {
        "queries": [],
        "document_searches": ["tariffs trade policy impact", " Tariffs trade policy impact", "x"],
    },
    G1: {"queries": [_query(GMROI, ["Sofas"], Q4_2025, "same_period_last_year")]},
    G2: {"queries": [_query(GMROI, ["Area Rugs"], YEAR_2025, "none")]},
    M1: {
        "queries": [_query(SUMMARY, ["Sofas"], Q4_2025, "same_period_last_year")],
        "document_searches": ["demand for home furnishings"],
    },
    P1: {"queries": [_query(SUMMARY, ["Sofas"], Q4_2025, "same_period_last_year")]},
    P2: {"queries": [_query(SUMMARY, ["Area Rugs"], YEAR_2025, "same_period_last_year")]},
    P3: {"queries": [_query(SUMMARY, ["Sofas"], Q4_2025, "none")]},
}


class StubClient:
    """Answers like a well-behaved model, so --dry-run exercises everything but AWS."""

    def converse(self, **request: Any) -> dict[str, Any]:
        last = request["messages"][-1]["content"][0]["text"]
        if last == D2 and REPAIR_NOTE.split("{")[0] not in request["system"][0]["text"]:
            # The first d2 reply answers instead of planning: the dry run goes through the repair.
            content = [{"text": "Tariffs raise the cost of imported goods."}]
            return v5.StubClient._response(content, "end_turn")
        if last == v5.Q3 and len(request["messages"]) == 1:
            content = [{"text": "Which category should Area Rugs be compared with?"}]
            return v5.StubClient._response(content, "end_turn")
        payload = dict(STUB_PLANS[last])
        payload.setdefault("document_searches", [])
        content = [
            {"reasoningContent": {"reasoningText": {"text": "Plan it."}}},
            {"toolUse": {"toolUseId": "t1", "name": "submit_plan", "input": payload}},
        ]
        return v5.StubClient._response(content, "tool_use")


# --- main -------------------------------------------------------------------


def main(argv: list[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--runs", type=int, default=10, help="attempts per cell and question")
    parser.add_argument("--cells", default="on,off", help="the period paragraph: on, off")
    parser.add_argument("--questions", default=",".join(QUESTIONS))
    parser.add_argument("--json", type=Path, help="write every sample here")
    parser.add_argument("--dry-run", action="store_true", help="stub client, no AWS calls")
    args = parser.parse_args(argv)

    cells = args.cells.split(",")
    questions = args.questions.split(",")
    for name, chosen, known in (("cell", cells, CELLS), ("question", questions, QUESTIONS)):
        unknown = [c for c in chosen if c not in known]
        if unknown:
            parser.error(f"unknown {name}: {unknown}")

    if client is None:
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

    total = args.runs * len(cells) * len(questions)
    print(
        f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC  {VERSION}  {args.model}  {args.region}  "
        f"botocore {botocore.__version__}  Python {platform.python_version()}  "
        f"{total} calls{'  (dry run)' if args.dry_run else ''}",
        flush=True,
    )
    samples: list[Sample] = []
    # Interleaved, so a slow minute on the service spreads across every cell.
    for run in range(args.runs):
        for cell in cells:
            for key in questions:
                samples.append(run_one(client, args.model, cell, QUESTIONS[key]))
        failed = sum(1 for s in samples if s.error)
        print(
            f"  run {run + 1}/{args.runs}: {len(samples)}/{total} calls, {failed} errors",
            flush=True,
        )

    print(raw_samples(samples))
    print()
    print(report(samples))
    for message, count in Counter(s.error for s in samples if s.error).most_common(5):
        print(f"error x{count}: {message}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "version": VERSION,
                    "model": args.model,
                    "region": args.region,
                    "ran_at": datetime.now(UTC).isoformat(),
                    "dry_run": args.dry_run,
                    "system": {cell: system_prompt(cell) for cell in CELLS},
                    "tool": SUBMIT_PLAN_TOOL,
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
