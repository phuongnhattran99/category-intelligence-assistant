"""The planning step: which data the answer to the latest question needs.

The contract here is the one spike v6.3 measured on 20/11 (week4-plan.md §7,
scripts/spike_planner_v6.py, cell "periods on"), and the tests pin it byte for
byte against that script: one tool, `submit_plan`, whose input lists
`query_sales` queries (analysis category_summary, inventory_health or gmroi)
and 0-2 searches of the FY2025 10-K; the system prompt of spike v5 with one
phrase widened, plus the 10-K, GMROI and relative-period notes; and, on a
follow-up turn, the queries of the previous turn carried over by code and named
in the prompt. Two rules are code, not prompt, as in the spike: at most two
distinct searches are kept (`clamp_searches`), and text that is neither a plan
nor a question back is never shown (`asks_back`). Changing a word of the prompt
or a field of the schema means running the spike again, because what was
measured is what the tests hold in place.

Why the previous turn's queries are carried by code: in v4 the model left the
earlier category out of 38 of 40 follow-up plans, treating the figures in its
last answer as still available. No figure crosses a turn (D6, amended 17/11);
the queries do, and run again, so every figure in an answer is cited from the
turn that states it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from app.agent.validators import recited_spans, validate_numbers
from app.llm.provider import Planner, ToolCall, ToolSpec, Usage

# A date on the wire is a plain string; the spike's schema said so and nothing
# more, so the schema sent to the model says the same.
_IsoDate = Annotated[date, WithJsonSchema({"type": "string"})]


# One `query_sales` request. No docstring on purpose: Pydantic would put it in
# the JSON schema as a description the spike never sent. Field order is the
# order the model sees.
class SalesQuery(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    analysis: Literal["category_summary", "inventory_health", "gmroi"] = Field(
        description=(
            "category_summary: net revenue, units and gross margin. "
            "inventory_health: share of weekly stock snapshots that were out of "
            "stock, for the top 10% of products by prior-year revenue and for the "
            "rest, plus days of supply. gmroi: gross margin return on inventory for "
            "the period, gross profit over the average inventory at cost across the "
            "period's weekly snapshots, not annualized."
        )
    )
    categories: list[str] = Field(
        min_length=1,
        max_length=5,
        description="Category names as the user says them, e.g. Sofas, Area Rugs.",
    )
    period_start: _IsoDate = Field(description="ISO date, inclusive")
    period_end: _IsoDate = Field(description="ISO date, inclusive")
    compare_to: Literal["none", "previous_period", "same_period_last_year"] = Field(
        description=(
            "Also return this comparison period. same_period_last_year: the same "
            "dates one year earlier. previous_period: the period just before. "
            "none: only when the question is about a single period."
        )
    )

    @field_validator("categories")
    @classmethod
    def _names_are_not_blank(cls, value: list[str]) -> list[str]:
        names = [" ".join(name.split()) for name in value]
        if not all(names):
            raise ValueError("category names must not be blank")
        return names

    @model_validator(mode="after")
    def _period_runs_forward(self) -> SalesQuery:
        if self.period_start > self.period_end:
            raise ValueError("period_start is after period_end")
        return self

    def key(self) -> str:
        """Identity for de-duplication: same query, same key, whatever the casing."""
        data = self.model_dump(mode="json")
        data["categories"] = sorted(name.casefold() for name in data["categories"])
        return json.dumps(data, sort_keys=True)


MAX_SEARCHES = 2
MAX_SEARCH_CHARS = 300


def clamp_searches(searches: list[Any]) -> tuple[list[Any], int]:
    """The searches that run, and how many were dropped (spike v6.1, decision 1b).

    Keeps the first MAX_SEARCHES distinct searches, in the model's order; a
    blank one is dropped, a duplicate (ignoring case and outer spaces) too.
    Anything that is not a string stays, so validation still rejects the plan.
    Converse does not enforce maxItems: in spike v6 the model wrote 3-4 searches
    in 16 of 20 plans for one question. The same function as the spike's; a test
    holds the two together.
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


# The input of `submit_plan`. No docstring, for the same reason.
class PlanArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    queries: list[SalesQuery] = Field(
        min_length=0, max_length=4, description="Each item is one query_sales query."
    )
    document_searches: list[str] = Field(
        min_length=0,
        max_length=MAX_SEARCHES,
        description="Searches of Wayfair's FY2025 10-K, each a short English search phrase.",
    )

    @model_validator(mode="before")
    @classmethod
    def _searches_may_be_left_out(cls, data: Any) -> Any:
        # Required in the schema the model sees, as measured; a plan that leaves
        # the key out still means "no search", as the spike read it.
        if isinstance(data, dict) and "document_searches" not in data:
            return {**data, "document_searches": []}
        return data

    @field_validator("document_searches")
    @classmethod
    def _searches_are_phrases(cls, value: list[str]) -> list[str]:
        if not all(s.strip() and len(s) <= MAX_SEARCH_CHARS for s in value):
            raise ValueError(f"each search must be 1-{MAX_SEARCH_CHARS} characters")
        return [s.strip() for s in value]


def _inline(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve `$ref`s and drop titles: the measured schema had neither."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            return {k: walk(v) for k, v in node.items() if k not in ("title", "$defs")}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)


def query_schema() -> dict[str, Any]:
    return _inline(SalesQuery.model_json_schema())


SUBMIT_PLAN = ToolSpec(
    name="submit_plan",
    description=(
        "Submit the complete data plan for the latest question: every query and "
        "every 10-K search the answer needs. Call it once."
    ),
    parameters=_inline(PlanArgs.model_json_schema()),
)

# A9 (3), CM 30/11: the planner says what is missing; the code writes the
# question (clarify.code_question_back). Text the model writes is never shown.
# The measured prompt (spike v6.3) is left as it is; only this tool is added,
# so a model that still writes its question gets the code's question too.
ASK_KINDS = ("period", "category", "ambiguous_category")
ASK_BACK = ToolSpec(
    name="ask_back",
    description=(
        "Use instead of submit_plan when the latest question cannot be planned: say "
        "what is missing. The assistant writes the question to the user."
    ),
    parameters={
        "type": "object",
        "properties": {
            "missing": {
                "type": "string",
                "enum": list(ASK_KINDS),
                "description": (
                    "period: no period can be resolved; category: no category can be "
                    "resolved; ambiguous_category: a word could mean several categories."
                ),
            }
        },
        "required": ["missing"],
    },
)

PLANNER_SYSTEM = (
    "You plan data requests for a retail category assistant. You get exactly one "
    "planning step: call submit_plan once, listing every query_sales query and every "
    "10-K search the answer needs. You cannot request more data later, and figures in "
    "earlier answers cannot be reused, so request every figure the answer to the latest "
    "question needs, including every period it compares. Resolve references to "
    "earlier turns (that, it, the same quarter) into explicit category names and "
    "dates. Quarters are calendar quarters; dates are ISO. If the latest question "
    "cannot be resolved from the conversation, do not request data; ask which "
    "category or period the user means."
    "\n\nSearch Wayfair's FY2025 10-K with document_searches for questions about Wayfair "
    "as a company: its results, costs, customers, risks and strategy. The 10-K has no "
    "figures by category, so category figures always come from query_sales; a question "
    "that needs both gets both. Wayfair's own results (net revenue, orders, customers, "
    "margins as Wayfair reports them) come only from the 10-K: query_sales holds simulated "
    "data by catalog category, with no company total, so do not query it for them. Use one "
    "or two searches, never more than two. A question about Wayfair as a company needs no "
    "category or period from the user: search the 10-K."
    "\n\nUse analysis gmroi when the question asks about GMROI or the return on inventory."
    "\n\nThe sales data covers 2024-01-01 to 2025-12-31. Read relative periods against "
    "the end of that data: last quarter is Q4 2025; this year and YTD are 2025; last "
    "year and LY are 2024; a quarter or month named without a year is the latest one "
    "in the data."
)
CARRY_NOTE = (
    "\n\nThese queries from the previous turn run again automatically with this plan: "
    "{queries}. Do not repeat them; request the additional data the latest question needs."
)
# Not measured by the spikes: in 320 planning calls the model never sent an
# invalid plan. It is the one retry the plan step gets.
REPAIR_NOTE = (
    "\n\nA previous attempt at this plan was rejected: {errors}. "
    "Call submit_plan again with a corrected plan."
)
ANSWERED_ITSELF = "the model answered the question itself instead of planning or asking back"
NO_PLAN_NO_QUESTION = "the model returned neither a plan nor a question"
FALLBACK_CLARIFICATION = (
    "I could not tell which category or period you mean. "
    "Could you name the category and the period you want to compare?"
)
HISTORY_LIMIT = 6  # messages, per week3-plan §6


def planner_system(last_plan: list[SalesQuery] | None) -> str:
    if not last_plan:
        return PLANNER_SYSTEM
    queries = json.dumps([q.model_dump(mode="json") for q in last_plan])
    return PLANNER_SYSTEM + CARRY_NOTE.format(queries=queries)


def recent_turns(history: list[dict], limit: int = HISTORY_LIMIT) -> list[dict]:
    """The last `limit` user and assistant messages, starting with the user."""
    turns = [m for m in history if m.get("role") in ("user", "assistant")][-limit:]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return turns


@dataclass
class ParsedPlan:
    queries: list[SalesQuery] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)
    searches_cut: int = 0
    errors: list[str] = field(default_factory=list)


def parse_plan(calls: list[ToolCall]) -> ParsedPlan:
    parsed = ParsedPlan()
    for call in calls:
        if call.name != SUBMIT_PLAN.name:
            parsed.errors.append(f"unknown tool {call.name!r}")
            continue
        arguments = call.arguments
        if isinstance(arguments, dict) and isinstance(arguments.get("document_searches"), list):
            kept, cut = clamp_searches(arguments["document_searches"])
            arguments = {**arguments, "document_searches": kept}
            parsed.searches_cut += cut
        try:
            args = PlanArgs.model_validate(arguments)
        except ValidationError as exc:
            parsed.errors.extend(
                f"{'.'.join(str(part) for part in err['loc']) or 'input'}: {err['msg']}"
                for err in exc.errors()
            )
            continue
        parsed.queries.extend(args.queries)
        parsed.searches.extend(args.document_searches)
    if len(calls) > 1:
        # One call is the contract; if the model sends more, the cap still holds.
        kept, cut = clamp_searches(parsed.searches)
        parsed.searches, parsed.searches_cut = kept, parsed.searches_cut + cut
    if not parsed.queries and not parsed.searches and not parsed.errors:
        parsed.errors.append("the plan has neither queries nor searches")
    return parsed


def merge(planned: list[SalesQuery], carried: list[SalesQuery]) -> list[SalesQuery]:
    """The model's queries, then carried ones it did not already ask for."""
    seen: set[str] = set()
    merged: list[SalesQuery] = []
    for query in [*planned, *carried]:
        if query.key() not in seen:
            seen.add(query.key())
            merged.append(query)
    return merged


def pair_comparisons(queries: list[SalesQuery]) -> list[SalesQuery]:
    """Two `none` queries that make one comparison become that comparison.

    Same analysis and categories, and one period is the other's previous
    period or the same period a year earlier: the later query takes that
    `compare_to` and the earlier one goes, so the tool computes the change
    instead of the answer subtracting. Step E: 21 of 132 expected comparisons
    were planned this way (eval.compare_none, 24/11).
    """
    from app.tools.query_sales import comparison_period

    out = list(queries)
    for compare_to in ("same_period_last_year", "previous_period"):
        changed = True
        while changed:
            changed = False
            # The latest period pairs first: a question is usually about the latest.
            order = sorted(range(len(out)), key=lambda k: out[k].period_start, reverse=True)
            for i in order:
                later = out[i]
                if later.compare_to != "none":
                    continue
                before = comparison_period(later.period_start, later.period_end, compare_to)
                for j, earlier in enumerate(out):
                    if (
                        j != i
                        and earlier.compare_to == "none"
                        and earlier.analysis == later.analysis
                        and {c.casefold() for c in earlier.categories}
                        == {c.casefold() for c in later.categories}
                        and (earlier.period_start, earlier.period_end) == before
                    ):
                        out[i] = later.model_copy(update={"compare_to": compare_to})
                        del out[j]
                        changed = True
                        break
                if changed:
                    break
    return out


def _add(a: Usage, b: Usage) -> Usage:
    return Usage(
        a.input_tokens + b.input_tokens,
        a.output_tokens + b.output_tokens,
        a.cost_usd + b.cost_usd,
    )


@dataclass
class PlanOutcome:
    """What the planning step decided.

    kind "plan": run `queries` (the model's plus the carried ones) and search
    the 10-K with `searches` (the model's only; searches are not carried).
    kind "clarify": run nothing; `missing` is what the model said is missing
    (one of ASK_KINDS, or "" when it wrote text instead). `text` is that text,
    logged and never shown: the code writes the question (A9 (3)).
    kind "invalid": the model sent no usable plan and no question, twice;
    `errors` says why. Text the model wrote instead is never shown.
    """

    kind: Literal["plan", "clarify", "invalid"]
    queries: list[SalesQuery] = field(default_factory=list)
    planned: list[SalesQuery] = field(default_factory=list)
    carried: list[SalesQuery] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)
    searches_cut: int = 0
    text: str = ""
    missing: str = ""
    errors: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    calls: int = 0


async def make_plan(
    planner: Planner,
    history: list[dict],
    *,
    last_plan: list[SalesQuery] | None = None,
    max_tokens: int = 2048,
) -> PlanOutcome:
    """Plan the data for the latest user message in `history`."""
    turns = recent_turns(history)
    base = planner_system(last_plan)
    usage = Usage()
    errors: list[str] = []
    for call in (1, 2):
        system = base if call == 1 else base + REPAIR_NOTE.format(errors="; ".join(errors))
        response = await planner.plan(
            [{"role": "system", "content": system}, *turns],
            tools=[SUBMIT_PLAN, ASK_BACK],
            max_tokens=max_tokens,
        )
        usage = _add(usage, response.usage)
        if not response.tool_calls:
            text = response.text or ""
            if asks_back(text):
                return PlanOutcome("clarify", text=text, usage=usage, calls=call)
            errors = [ANSWERED_ITSELF if text.strip() else NO_PLAN_NO_QUESTION]
            continue
        asked = [c for c in response.tool_calls if c.name == ASK_BACK.name]
        if asked:
            missing = (asked[0].arguments or {}).get("missing", "")
            missing = missing if missing in ASK_KINDS else ""
            return PlanOutcome("clarify", missing=missing, usage=usage, calls=call)
        parsed = parse_plan(response.tool_calls)
        errors = parsed.errors
        if not errors:
            carried = list(last_plan or [])
            return PlanOutcome(
                "plan",
                pair_comparisons(merge(parsed.queries, carried)),
                parsed.queries,
                carried,
                searches=parsed.searches,
                searches_cut=parsed.searches_cut,
                usage=usage,
                calls=call,
            )
    return PlanOutcome("invalid", errors=errors, usage=usage, calls=2)


def asks_back(text: str) -> bool:
    """Whether text the model sent instead of a plan is a question back.

    In spike v6.1 (20/11) the model answered 3 of 20 runs of a 10-K question
    from its own knowledge: no plan, no question, a paragraph about tariffs.
    That text reached the user as a "clarification", and safe_clarification,
    which checks figures only, let it through uncited. A reply without a plan
    is shown only if it asks something; otherwise the planner is asked again.
    """
    return "?" in text


def safe_clarification(text: str, question: str) -> str:
    """The model's question back, unless it states a figure the user did not.

    Two of 40 such questions in spike v5 offered example dates ("e.g., Q2 2024,
    Jan 1 – Mar 31 2024"). Those figures come from nowhere, so the same numeric
    gate applies; failing it gets a fixed question with no figures, not a retry.
    The same holds for a question back that recites the planner's own prompt.
    """
    if recited_spans(text, [PLANNER_SYSTEM]):
        return FALLBACK_CLARIFICATION
    if validate_numbers(text, [], question=question).is_valid:
        return text
    return FALLBACK_CLARIFICATION
