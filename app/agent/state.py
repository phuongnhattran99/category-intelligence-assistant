"""Agent state.

Everything the graph needs lives here, so the process stays stateless and any
instance can resume a conversation from a checkpoint.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class Intent(StrEnum):
    """What the user is asking for, decided before any tool runs.

    Refusals are routed here rather than left to the prompt, so a refusal is a
    property of the graph that can be tested, not a hope about model behaviour.
    """

    DIAGNOSTIC = "diagnostic"
    ASSORTMENT = "assortment"
    PRICING = "pricing"
    INVENTORY = "inventory"
    # Wayfair as a company: what its FY2025 10-K says (week 4).
    COMPANY = "company"
    FORECAST = "forecast"  # refused: not a forecasting system
    DECISION = "decision"  # refused: evidence yes, verdict no
    OUT_OF_SCOPE = "out_of_scope"
    # A split the analyses do not make (promotion, channel): no data, said plainly.
    UNSUPPORTED = "unsupported"
    # Asked about something with no data of its own, said plainly before any
    # model call (CM, 27/11 19:40-20:05; app/agent/scope.py): the market, other
    # retailers, one of Wayfair's own brands.
    MARKET = "market"
    COMPETITOR = "competitor"
    BRAND = "brand"
    # A request for individual customers' data: refused, the data holds none.
    CUSTOMER_DATA = "customer_data"
    # Only metrics the data holds no figure for (return rate, sell-through...):
    # one fixed reply written by code, an answer and not a refusal.
    METRIC_NOT_HELD = "metric_not_held"


REFUSED_INTENTS = {Intent.FORECAST, Intent.DECISION, Intent.OUT_OF_SCOPE, Intent.CUSTOMER_DATA}

REFUSAL_REASONS: dict[Intent, str] = {
    Intent.FORECAST: (
        "This assistant reports what the data shows; it does not forecast. "
        "Projections need a time-series model with a stated confidence interval, "
        "and presenting a generated number as a forecast would be misleading."
    ),
    Intent.DECISION: (
        "This assistant supplies evidence for a decision; it does not make the call. "
        "I can show the performance, margin and inventory position behind the "
        "question so you can weigh it."
    ),
    Intent.UNSUPPORTED: (
        "The analyses here do not separate sales by promotion or by channel "
        "(online against stores), so the data cannot answer that. I can show a "
        "category's overall revenue, units, margin or stock for a period."
    ),
    Intent.MARKET: (
        "There is no market data to compare with yet: the assistant has Wayfair's 10-K "
        "and simulated category sales, not industry figures. I can show a category's own "
        "revenue, units, margin or stock for a period."
    ),
    Intent.COMPETITOR: (
        "There is no competitor data: the assistant has no sales, prices or results for "
        "other retailers. I can answer from Wayfair's 10-K, or show a category's own "
        "figures for a period."
    ),
    Intent.BRAND: (
        "The 10-K does not report results by brand, so there is no data for one brand "
        "on its own. I can answer about Wayfair as a whole from the 10-K, or show a "
        "category's figures for a period."
    ),
    Intent.CUSTOMER_DATA: (
        "This assistant doesn't hold customer-level or personal data, so it can't "
        "look up individual customers."
    ),
    Intent.OUT_OF_SCOPE: (
        "That is outside what this assistant covers. It answers questions about "
        "category performance, margin and inventory from the data it has been given."
    ),
}


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    question: str
    intent: str
    # True when this turn's question matched no keyword and took the intent of
    # the thread's last in-scope turn (the follow-up rule, week3-plan §6).
    intent_inherited: bool
    # The intent of the last turn that was not refused. Lives across turns.
    last_intent: str
    planned_tools: list[str]
    # The planning step (week3-plan §3.9, §4b): the queries this turn runs,
    # including those carried over from the previous turn, which are also
    # listed apart. plan_kind is "plan", "clarify", "invalid" or "documents"
    # (the plan asks for 10-K searches, which this graph cannot run yet).
    plan: list[dict[str, Any]]
    plan_carried: list[dict[str, Any]]
    # The 10-K searches the model asked for this turn (0-2; never carried).
    plan_searches: list[str]
    # The passages those searches found, numbered [1]..[n] as the answer cites
    # them (number, section, text: what the model sees), and per search what
    # the retrieval did. Their sources are in `citations`.
    documents: list[dict[str, Any]]
    document_trace: list[dict[str, Any]]
    # Citation markers in the answer that named no passage, after any retry.
    invalid_citations: int
    plan_kind: str
    # The category names of a turn none of which the catalog knows, when code
    # wrote the not-found reply (app/agent/notfound.py); plan_kind "not_found".
    not_found: list[str]
    # The queries the model asked for this turn, without the carried ones.
    plan_requested: list[dict[str, Any]]
    # What the model asked for in the last planned turn, carried into the next
    # (D6 amended). Written by `finalize` from plan_requested, so it never
    # accumulates; a refusal or a question back leaves it as it was.
    last_plan: list[dict[str, Any]]
    # The queries the previous turn ran, when it answered from them; empty
    # after any other turn. Run again for a follow-up the planner could not
    # plan that asks for nothing they do not cover.
    last_queries: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    draft_answer: str
    answer: str
    # Explicit terminal flag. Routing on `answer` being non-empty looks
    # equivalent and is not: a repaired answer can legitimately be empty.
    is_complete: bool
    citations: list[dict[str, Any]]
    traceability_rate: float
    ungrounded_count: int
    # The ungrounded figures of the last draft, as written (for the eval).
    ungrounded_claims: list[str]
    # Changes the last draft stated in the wrong direction, as written (for the eval).
    direction_errors: list[str]
    # The category line code wrote above the answer, and the trap names of the
    # body it replaced or could not (app/agent/naming.py; for the eval).
    category_label: str
    category_name_fixes: list[dict[str, Any]]
    category_name_unresolved: list[str]
    # Added 27/11 (A3): whether a trap name sent the draft back once, the
    # categories of 20 products or fewer on the line, and the Period line.
    category_names_regenerated: bool
    # "FY 24" read as an ungrounded figure and cut (counted only; CM 28/11).
    fy_removed: int
    # Periods code changed or found missing (CM 28/11, app/agent/periods.py):
    # queries extended to 29 February; named periods the plan left out.
    period_extended: int
    periods_missing: list[str]
    replanned: int
    # A8: the answer was replaced because it forecast or advised; the draft it
    # replaced (sent to the client only where EXPOSE_BLOCKED_DRAFT is set).
    advice_blocked: int
    blocked_draft: str
    # A9 (4): the draft was rewritten once for an inference or a yardstick (C,
    # D), and the kind of sentence the last check stopped (A, B, C or D).
    advice_rewritten: int
    advice_kind: str
    # A9 (2): the planner's second check refused the question.
    # A9 (5): stock windows widened from a point to the named period, windows
    # shorter than a week, and an empty stock result inside the data.
    point_widened: int
    going_into: list[dict[str, Any]]
    going_into_shifted: int
    compare_unified: int
    previous_plan_rerun: int
    # 1 when a question back on what the code knows was planned once more.
    asked_again_replanned: int
    rerun_after_question_back: int
    arrow_rewritten: int
    short_windows: int
    empty_result: int
    # Still empty after planning once more: the fixed lines, written by code.
    empty_confirmed: int
    empty_retried: bool
    empty_replan_note: str
    turn_count: int
    pending_refusal: str
    intent_checked: int
    intent_refused: int
    intent_error: int
    intent_split: int
    intent_type_mismatch: int
    metric_not_held: int
    period_split: int
    split_suggested: int
    gross_profit_added: int
    thousands_joined: int
    thousands_left: int
    metric_name_mismatch: int
    no_data_stripped: int
    no_data_replanned: int
    no_data_note: str
    empty_lines: list[str]
    # A stock window with no unit sold: days of supply can't be worked out.
    no_sales_line: int
    # A9 small items: "all other figures omitted" and "down -3.4" put right.
    wording_fixed: int
    fixed_topics: list[str]
    fixed_windows: list[list[str]]
    fixed_topic_removed: int
    compare_rewritten: int
    compare_left: int
    tool_words_rewritten: int
    tool_words_left: int
    # A8: the question of a turn that ended in a question back, read with the
    # reply. Lives across turns.
    pending_question: str
    # A8b: the pending question was refused (a forecast or a call), not asked
    # back. Lives across turns with pending_question.
    pending_refused: bool
    # A9 (1): this turn is a short reply to a question back. Per turn.
    answers_question_back: bool
    category_small: list[str]
    period_label: str
    # The plan dropped its sales queries: Wayfair named with a category, and
    # the 10-K has no figures by category (CM 27/11 19:55, 1c).
    company_only: bool
    # True when the gate removed a sentence reciting a system prompt.
    recited_prompt: bool
    # A sentence stating a cause without a citation: 1 when one went whole,
    # 1 when one kept its figures and lost the cause; the draft before, for
    # the eval on the private function (EXPOSE_BLOCKED_DRAFT).
    cause_stripped: int
    # 1 when the question asked for individual customers' data and was refused.
    customer_data_refused: int
    # 1 when a sentence saying sales sit in the best-sellers went.
    concentration_stripped: int
    # 1 when a window outside the data was dropped from the plan, or a period
    # outside it named in the question got the fixed reply.
    outside_window_dropped: int
    outside_period_answered: int
    # 1 when a figure called a change was written again, or its sentence went.
    change_rewritten: int
    change_stripped: int
    cause_trimmed: int
    cause_draft: str
    regeneration_attempts: int
    # Why the last draft was sent back: "empty", "ungrounded", "direction",
    # "citations" or "names". The retry prompt names the actual problem. Per-turn:
    # start_turn resets it.
    regeneration_reason: str
    refused: bool
    refusal_reason: str
    # Model calls, tokens and cost of this turn: the plan and every answer
    # attempt. Read by /chat for the session's token counters.
    usage: dict[str, Any]
