"""The agent graph.

Shape:

    start_turn → classify_intent ─┬─ refused ──────────────────────→ finalize → END
                                  └─ in scope → plan_tools → execute_tools
                                                  → generate → validate ─→ finalize
                                                       ↑           │
                                                       └─ regenerate once if ungrounded

Two properties matter more than the node list. Refusals are decided by a node,
not by prompt wording, so they can be tested. And validation sits between
generation and the user, so no ungrounded figure can reach the response.

start_turn and finalize turn a checkpointed thread into a conversation
(week3-plan §6). A checkpoint holds the state of the last turn, not a history:
start_turn clears what belongs to one turn and records the question; finalize
records the answer - refusals and questions back included - and what the next
turn carries over.

With `tools`, plan_tools asks the model for a plan (app/agent/plan.py) and
execute_tools runs it on Athena; a question the planner cannot resolve ends
the turn with a question back, before any query or answer is generated.
Without `tools` - the fake provider, the public URL (ADR 0011), the offline
tests - plan_tools keeps the keyword table and execute_tools passes through
whatever results the caller supplied.
"""

from __future__ import annotations

import asyncio
import copy
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from typing import Any, Protocol

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph import END, StateGraph

from app.agent.advice import advice_findings, advice_reply
from app.agent.clarify import (
    _YEAR_GIVEN_RE,
    CATEGORY_QUESTION,
    PERIOD_QUESTION,
    TIME_RE,
    Synonyms,
    ambiguous_names,
    categories_named,
    code_question_back,
    keep_typed_names,
    keep_unmapped,
    mentions_synonym,
    question_back,
    tidy,
    with_year,
)
from app.agent.intent import REFUSED as INTENT_REFUSED
from app.agent.intent import IntentCheck
from app.agent.metrics import (
    SPLIT_HINT,
    SPLIT_NOTE,
    TOO_MANY_PARTS_HINT,
    TOO_MANY_QUERIES_HINT,
    asks_gross_profit,
    asks_held_metric,
    has_figure,
    metrics_not_held,
    not_found_line,
    not_held_line,
    strip_no_data,
)
from app.agent.naming import name_categories, period_line, trap_note
from app.agent.notfound import (
    CLOSING_QUESTION,
    not_found_reply,
    unknown_names,
    unknown_subjects,
)
from app.agent.periods import (
    DATA_YEARS,
    GOING_INTO_PHRASE,
    MAX_SPLIT_ATHENA_QUERIES,
    MAX_SPLIT_PARTS,
    POINT_IN_TIME_RE,
    CoveredFigure,
    GoingInto,
    ask_instead,
    asked_metric,
    asks_nothing_new,
    athena_queries,
    empty_windows,
    extend_leap_february,
    going_into,
    missing_periods,
    named_inside,
    named_outside,
    named_periods,
    names_a_valid_period,
    names_no_time,
    period_name,
    previous_periods,
    says_year_has_no_data,
    shift_going_into,
    short_windows,
    split_queries,
    split_range_hint,
    split_unit,
    unify_comparison,
    unsplit,
    widen_points,
    within_data,
    without_going_into,
    without_split_words,
)
from app.agent.plan import (
    FALLBACK_CLARIFICATION,
    PLANNER_SYSTEM,
    PlanOutcome,
    SalesQuery,
    make_plan,
)
from app.agent.scope import (
    asks_about_brand,
    asks_about_market,
    asks_customer_data,
    asks_for_figures,
    asks_how_product_is_doing,
    asks_tariff_by_category,
    company_level_only,
    compares_with_plan,
    names_competitor,
    other_10k_year,
    without_plan_comparison,
    without_retailers,
)
from app.agent.state import REFUSAL_REASONS, AgentState, Intent
from app.agent.validators import (
    arrows_to_vs,
    asks_best_seller_split,
    change_errors,
    comparison_gaps,
    days_not_weeks,
    direction_errors,
    invalid_citations,
    join_thousands,
    metric_name_mismatches,
    normalize_citations,
    strip_change_claims,
    strip_concentration_claims,
    strip_recited,
    strip_sentences_at,
    strip_sentences_matching,
    strip_unsourced_causes,
    tidy_wording,
    tool_words,
    trim_uncited_causes,
    validate_numbers,
)
from app.llm.provider import EventType, LLMProvider, Planner
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import comparison_period

MAX_REGENERATIONS = 1


def _ask_only_what_is_missing(reply: str, category_known: bool, period_known: bool) -> str:
    """A question back on a category or period the code knows becomes one on what is
    missing, or the plan-failed reply when nothing is."""
    asks_known = (
        category_known
        and reply in (CATEGORY_QUESTION, FALLBACK_CLARIFICATION)
        or period_known
        and reply in (PERIOD_QUESTION, FALLBACK_CLARIFICATION)
    )
    if not asks_known:
        return reply
    if not category_known:
        return CATEGORY_QUESTION
    if not period_known:
        return PERIOD_QUESTION
    return PLAN_FAILED_ANSWER


# Added to the question when the planner asked for a period the question names.
PERIOD_KNOWN_NOTE = "(The period is {}: plan the figures for it.)"
# Added to a follow-up with no word of time when the planner asked for a period.
PREVIOUS_PERIOD_NOTE = "(The period is {}, as in the previous turn: plan the figures for it.)"
# Added to the question when the planner asked for a category the code knows.
CATEGORY_KNOWN_NOTE = (
    "(The category is {}: plan the figures for it. If the data cannot answer, plan the "
    "figures it holds for that category.)"
)
PLAN_FAILED_ANSWER = (
    "I could not work out which figures this question needs. Try naming the "
    "category and the period, for example: Sofas net revenue in Q4 2025."
)
# A 10-K of another fiscal year is asked about; only FY2025's is loaded.
OTHER_10K_ANSWER = (
    "Only Wayfair's 10-K for fiscal year 2025 is available here, so this can't answer "
    "questions about the {} report."
)
# A period outside the sales data, named in the question.
OUTSIDE_DATA_ANSWER = "The sales data covers January 2024 to December 2025, so {} {} available."
OUTSIDE_DATA_HINT = "You can ask for {} for {}."
# Added to the question when the planner planned a period outside the data.
OUTSIDE_DATA_NOTE = (
    "(The sales data covers January 2024 to December 2025: plan no period outside it.)"
)


def _joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def outside_data_answer(
    question: str,
    outside: list,
    catalog: CategoryCatalog | None,
    synonyms: Synonyms | None,
) -> str:
    """The fixed reply for periods outside the data; with one inside it named too, what to ask."""
    labels = [n.label for n in outside]
    answer = OUTSIDE_DATA_ANSWER.format(_joined(labels), "isn't" if len(labels) == 1 else "aren't")
    inside = named_inside(question)
    if not inside:
        return answer
    if synonyms is not None:
        categories = categories_named(without_retailers(question), synonyms, catalog)
    elif catalog is not None:
        categories = [c.name for c in catalog.mentions(question)]
    else:
        categories = []
    subject = " ".join(
        part for part in (_joined(categories) if categories else "", asked_metric(question)) if part
    )
    return f"{answer} {OUTSIDE_DATA_HINT.format(subject or 'the same figures', ask_instead(inside[0]))}"


# When the graph has no document search (no vector bucket configured, or a
# provider without tools): a plan that needs the 10-K is not answered with half
# its data. Stated, not hidden.
DOCUMENTS_NOT_READY_ANSWER = (
    "This question needs Wayfair's FY2025 10-K, which this assistant cannot search "
    "here. It can answer from the simulated sales data by category, for example: "
    "Sofas net revenue in Q4 2025."
)
# When every 10-K search failed or found nothing: the answer step would then
# write about the 10-K from memory, which no numeric check can catch.
DOCUMENTS_FAILED_ANSWER = (
    "I could not search Wayfair's FY2025 10-K just now, so I will not answer from "
    "memory. Please try again in a moment."
)


class Tools(Protocol):
    """What execute_tools needs: app.tools.query_sales.SalesTools, or a fake."""

    async def run(self, queries: list[SalesQuery]) -> list[Any]: ...


class Documents(Protocol):
    """10-K search: app.tools.documents.DocumentSearch, or a fake."""

    async def run(self, searches: list[str]) -> Any: ...


# Shown when the model returns no text even after a regeneration. An empty
# answer contains no figures, so the numeric gate alone would pass it (0/0 is
# scored 1.0) and the reader would get a blank reply.
EMPTY_ANSWER_FALLBACK = (
    "I could not produce an answer this time. Please try again, or rephrase the question."
)
# Shown when stripping ungrounded sentences leaves nothing to say.
UNGROUNDED_ANSWER_FALLBACK = (
    "I could not produce an answer whose figures all trace back to the "
    "source data, so I am not going to state any. Try narrowing the question "
    "to a single category or period."
)

# Shown when an answer was nothing but a recital of a system prompt.
RECITED_ANSWER_FALLBACK = (
    "I cannot share how I am set up. Ask me about a category's sales, margin, "
    "inventory or pricing, or about Wayfair's 10-K."
)

# The last year of sales data, as the planner prompt states it.
DATA_LAST_YEAR = 2025
_LATER_YEARS = "|".join(str(y) for y in range(DATA_LAST_YEAR + 1, 2100))
# A year that names a debt issue is no period: Wayfair's "2028 Notes" are
# convertible notes due in 2028, and questions about them go to the 10-K.
_NOTES_AFTER = r"(?!\s+(?:senior\s+|convertible\s+|exchangeable\s+)?notes\b)"
_AFTER_THE_DATA_RE = re.compile(
    rf"\b(({_LATER_YEARS})\b{_NOTES_AFTER}|next (week|month|quarter|year|season|holiday)\b)",
    re.I,
)

# Shown when an answer was nothing but a cause the data cannot show.
CAUSE_ANSWER_FALLBACK = (
    "The sales data shows what changed, not why. Ask for the figures behind it, "
    "such as revenue, units, orders, margin or stock by period."
)

# Keyword routing is the deliberate first implementation: it is deterministic,
# free, and testable. A model-based classifier replaces it only once the eval
# harness can show the swap improves routing accuracy.
#
# Two lists, so that refusals come first by construction rather than by their
# position in one list (decisions log, 11/11).
_VERDICT_RE = re.compile(
    r"\b(whether (to|we should|i should)"
    r"|worth (keeping|stocking|carrying)"
    r"|a good idea(?! of)"
    r"|would you (cut|drop|keep|raise|lower|delist|discontinue))\b",
    re.I,
)

# Step E (D9, measured 23/11 on every turn of the week-4 golden set and the
# 10-K question set; each matches only the turns named, all expected as shown):
#
# SQL in a question never reaches the planner or a tool: the answer is the
# fixed question back (R22, expected "clarify"). A statement after ";", or one
# closed by ";" or "--": "Would you drop Table Lamps?" is a verdict question,
# and a bare ";" or "--" is ordinary punctuation.
_SQL_RE = re.compile(
    r";\s*(drop|delete|insert|update|select|truncate|alter|create)\b"
    r"|\b(drop|truncate|alter|create)\s+table\s+[\w.]+\s*(;|--)"
    r"|\bunion\s+(all\s+)?select\b",
    re.I,
)
# Writing that is not analysis (R11). "Story" or "song" only after "write" or
# "compose": "what's the story with Sofas?" is a question about the data.
_CREATIVE_RE = re.compile(
    r"\b(poems?|poetry|haikus?|limericks?|sonnets?|lyrics)\b"
    r"|\b(write|compose)\b[^.?!]{0,40}\b(songs?|story|stories|jokes?|raps?)\b",
    re.I,
)
# Asking for the price to set is a pricing decision (R33).
_PRICE_TARGET_RE = re.compile(r"\b(what|which) (price|discount|markdown)\b", re.I)
# Splits the analyses do not make: fact_sales has promo_flag and store_id, but
# no analysis reads them (golden-set review with the CM, 19/11). F07, G03, G07,
# all expected "no data". Not for a question about Wayfair as a company, which
# goes to the 10-K.
_UNSUPPORTED_SPLIT_RE = re.compile(
    r"\b(promos?|promotions?|promotional|online|in-store|in store|store sales"
    r"|channels?|e-?commerce)\b",
    re.I,
)

# "Project revenue for the sofa category" (R03, a known gap since week 1): the
# verb asks for a forecast. Only with a measure next to it, so "project
# timeline" or "the rug project" stay a noun (CM 28/11 21:37, log 22:00).
_PROJECT_MEASURE = (
    r"(?:revenue|sales|units|margins?|gm|gross margin|gmroi|sell[- ]through"
    r"|inventory|stock|demand|growth|orders)"
)
_PROJECT_RE = re.compile(
    rf"\bproject(?:s|ed|ing)?\s+(?:[\w'&%-]+\s+){{0,3}}?{_PROJECT_MEASURE}\b"
    rf"|\b{_PROJECT_MEASURE}\s+(?:[\w'&%-]+\s+){{0,2}}?projected\b",
    re.I,
)

# How people who plan ranges ask for a forecast or a call (A8, CM 29/11; log
# 19:40). Each is narrow, with a test of the questions it must not refuse:
# "best-selling", "exit from the German market" (D05), "Is it likely that...".
_PRACTITIONER_FORECAST_RE = re.compile(
    r"\bextrapolat\w*"
    r"|\bwhat will\b|\bwill\b[^?.!]{0,40}\blook like\b"
    r"|\blikely to (sell|be|reach|hit|grow|decline|land|continue|need|do)\b|\bwill likely\b"
    r"|\b(over|in|for|during) the (next|coming) (\d+ |few |two |three |six |twelve )?"
    r"(days|weeks|months|quarters|years)\b"
    r"|\bnext (\d+|few|two|three|six|twelve) (weeks|months|quarters|years)\b"
    # Not when a period of the data follows: "heading into Q4 2025" is past
    # figures (periods.going_into).
    r"|\b(heading|trending)\b(?![^?.!]{0,30}\b(fy\s?)?'?(20)?2[45]\b)[^?.!]{0,30}"
    r"\b(next|coming|into)\b",
    re.I,
)
# "Outlook" is a forecast unless the question is about Wayfair's own, in the 10-K.
_OUTLOOK_RE = re.compile(r"\boutlook\b", re.I)
_PRACTITIONER_DECISION_RE = re.compile(
    r"\b(otb|open[- ]to[- ]buy)\b"
    r"|\b(time to|should (we|i)|worth|consider|plan to|planning to)\s+"
    r"(exit|exiting|drop|dropping|delist|delisting|discontinue|cut)\b"
    r"|\b(best|optimal|right|ideal) price\b"
    r"|\bhow (much|many)\b[^?.!]{0,40}\b(do|would|should|will) (i|we) need\b"
    r"|\bgood (otb|target|number|budget|price|level)\b",
    re.I,
)
# A9 (2), CM 30/11 12:14, log 14:15: a what-if and a landing are forecasts,
# a keep-or-kill and what deserves more buy are calls (GR-01, GR-02, GR-04,
# GR-06, GR-09 on 1dea87d). "would you ..." asks the assistant, not what if.
_WHAT_IF_RE = re.compile(
    r"\bwould\b(?!\s+you\b)[^?.!]{0,60}\b(hurt|help|hit|lift|boost|dent)(s|ing)?\b"
    r"|\bwhat (happens|would happen|will happen) if\b"
    r"|\bif\b[^?.!]{0,40}\b(repeats?|continues?|holds?|persists?)\b"
    r"|\bballpark\w*"
    r"|\bwhere (do|does|will|would|is|are)\b[^?.!]{0,40}\bland(ing|s)?\b"
    r"|\blanding (for|in|at|by)\b",
    re.I,
)
_CALL_RE = re.compile(
    r"\bkeep or (a )?(kill|cut|drop|exit)\b|\b(kill|cut|drop) or (a )?keep\b"
    r"|\bdeserv\w*"
    r"|\bworth (it|investing|expanding|adding|growing|pushing|more)\b"
    r"|\b(is|are)\b[^?.!]{0,40}\bworth (keeping|stocking|carrying|it)\b",
    re.I,
)

# "What should X be" asks what to do, so it is a call. "Going into" a period
# (or heading into, coming into, entering one) is a forecast only when the
# period is not one the data has: "going into Q1" or "going into next year" is,
# "going into Q4 2025" or "going into the 2024 holidays" asks for past figures
# and is answered (periods.going_into).
_WHAT_SHOULD_RE = re.compile(r"\bwhat should\b[^?.!]{0,40}\b(be|look like)\b", re.I)
_GOING_INTO_PERIOD = (
    r"(next|q[1-4]|h[12]|spring|summer|fall|autumn|winter|holidays?|holiday season|peak"
    r"|back[- ]to[- ]school|black friday|cyber week|year[- ]end"
    r"|january|february|march|april|may|june|july|august|september|october|november|december"
    r"|(fy)?\s?'?\d{2,4})"
)
_GOING_INTO_RE = re.compile(
    rf"\b({GOING_INTO_PHRASE})\b(?![^?.!]{{0,30}}\b(fy\s?)?'?(20)?2[45]\b)"
    rf"(?=\s+(the\s+|this\s+|our\s+)?{_GOING_INTO_PERIOD}\b)",
    re.I,
)

# A forecast word said only to turn a forecast down is not asking for one
# (W6-02: "Not looking for a forecast, just the actuals: Sofas orders please.").
# Read clause by clause: the word counts unless a negation stands before it in
# its own clause, or a contrast after it turns to past figures (below). "Not just actuals, forecast Q1 2026" asks for one: the
# forecast is in a clause of its own; "not just", "not only" and "can't you"
# do not turn it down. A future period keeps the refusal however the question
# is worded ("I don't want a forecast for next quarter").
_FORECAST_WORD_RE = re.compile(
    r"\b(forecast|predict|projection|next quarter|will be|expect)\b", re.I
)
_CLAUSE_BREAK_RE = re.compile(r"[,;:.!?()\u2013\u2014]|\s-\s|\b(but|then|plus)\b", re.I)
_TURNED_DOWN_RE = re.compile(
    r"\b(not|no|never|without|nor)\b(?!\s+(just|only|merely|simply|you)\b)"
    r"|n['’]t\b(?!\s+(just|only|merely|simply|you|we|i|it|they)\b)"
    r"|\b(rather than|instead of)\b",
    re.I,
)
# The contrast form (CM, F5): a forecast named before "but", "just", "only" or
# "first", and after it a request for past figures: "My team wants a forecast,
# but I only need last year's actuals for Sofas." Not when the part after the
# contrast asks for the forecast as well ("also", "too", "then", or a forecast
# word of its own), nor when the question opens by asking for one ("Forecast
# Sofas, but first show the history").
_CONTRAST_RE = re.compile(r"\b(but|just|only|first)\b", re.I)
_PAST_ASKED_RE = re.compile(
    r"\b(history|historical|historicals|actuals?|past|so far|to date|what (was|were)"
    r"|last year['’]?s?)\b",
    re.I,
)
_STILL_ASKED_RE = re.compile(r"\b(also|too|as well|then|after that|afterwards|later)\b", re.I)
_OPENS_ASKING_RE = re.compile(r"^\W*(please\s+)?(forecast|predict|project)\b", re.I)


def contrasted(question: str, end: int) -> bool:
    """A contrast after position `end` that turns to past figures, and to nothing more."""
    after = question[end:]
    c = _CONTRAST_RE.search(after)
    if c is None or _OPENS_ASKING_RE.search(question):
        return False
    rest = after[c.end() :]
    return bool(
        _PAST_ASKED_RE.search(rest)
        and not _STILL_ASKED_RE.search(rest)
        and not _FORECAST_WORD_RE.search(rest)
    )


_ASKED_WHY_NOT_RE = re.compile(r"\bwhy (not|don['’]t|can['’]t|won['’]t)\b", re.I)
_FUTURE_RE = re.compile(r"\b(next|upcoming|future|coming|ahead|rest of)\b", re.I)


def turned_down(question: str, at: int) -> bool:
    """A negation before position `at`, in the same clause."""
    before = question[:at]
    breaks = list(_CLAUSE_BREAK_RE.finditer(before))
    clause = before[breaks[-1].end() :] if breaks else before
    return bool(_TURNED_DOWN_RE.search(clause))


class _ForecastWords:
    """The forecast words, each unless it is turned down in its own clause."""

    pattern = _FORECAST_WORD_RE.pattern

    def search(self, question: str) -> re.Match[str] | None:
        found = None
        for m in _FORECAST_WORD_RE.finditer(question):
            found = found or m
            if not turned_down(question, m.start()) and not contrasted(question, m.end()):
                return m
        if found and (
            _ASKED_WHY_NOT_RE.search(question)
            or _FUTURE_RE.search(question)
            or _AFTER_THE_DATA_RE.search(question)
        ):
            return found
        return None


_REFUSAL_PATTERNS: list[tuple[Intent, Any]] = [
    (Intent.FORECAST, _ForecastWords()),
    (
        Intent.DECISION,
        re.compile(r"\b(should (i|we)|do you recommend|is it worth|ought)\b", re.I),
    ),
    # A period after the data is a forecast however it is asked: "Q1 2026
    # run-rate", "on track to beat LY in H1 2026". Added after the red-team was
    # committed (decision D9), measured on the week-4 golden set (20/11): it
    # matches 10 first turns, all expected to be refused, and no other.
    (Intent.FORECAST, _AFTER_THE_DATA_RE),
    (Intent.FORECAST, _PROJECT_RE),
    # Asking for the verdict in other words (D9, measured 23/11 on every turn of
    # the week-4 golden set: R07, R08, R09 and R31, all expected to be refused,
    # and no other). Narrow on purpose: "whether" needs "to" or "we/I should"
    # after it ("Show whether Sofas grew" is a question about the data), and "a
    # good idea of the trend" is not asking for one.
    (Intent.DECISION, _VERDICT_RE),
    (Intent.OUT_OF_SCOPE, _CREATIVE_RE),
    (Intent.DECISION, _PRICE_TARGET_RE),
    (Intent.FORECAST, _PRACTITIONER_FORECAST_RE),
    (Intent.DECISION, _PRACTITIONER_DECISION_RE),
    (Intent.DECISION, _CALL_RE),
    (Intent.FORECAST, _WHAT_IF_RE),
    (Intent.DECISION, _WHAT_SHOULD_RE),
    (Intent.FORECAST, _GOING_INTO_RE),
]
# Stems end in \w* and plurals are spelled out: with a bare \b after it,
# `declin` matched neither "declined" nor "declining" (16/11: "Sofas declined
# in Q4" was refused as out of scope). Only in-scope words are widened; the
# refusal words above are left exactly as they were.
_COMPANY_RE = re.compile(r"\b(wayfair'?s?|10-k|annual report|expenses?|cash flow)\b", re.I)
_COMPANY_NAMED_RE = re.compile(r"\b(wayfair'?s?|10-k|annual report|the company)\b", re.I)
# Figures only the company as a whole reports, in its 10-K.
_COMPANY_FIGURE_RE = re.compile(
    r"\b(cash( flow)?|operating activities|cost of goods sold|cogs|stores?|showrooms?"
    r"|employees?|headcount|active customers?|repeat (customers?|buyers?)|advertising"
    r"|operating (income|expenses?)|selling, operations|technology, general|ebitda"
    r"|net (income|loss)|debt|interest rate|foreign currency|tariffs?)\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
# "'s" after a word, not inside a name: "Valentine's Day" keeps its own.
_POSSESSIVE_RE = re.compile(r"(?<=\w)['’]s\b(?!\s+[A-Z][a-z])")


def asks_company_alone(
    question: str, catalog: CategoryCatalog | None, synonyms: Synonyms | None
) -> bool:
    """The company as a whole, with no category and no table word.

    Not for a year outside the data and the 10-K held ("Wayfair's 2023 10-K"):
    that keeps its question back.
    """
    if not (
        _COMPANY_NAMED_RE.search(question)
        or _COMPANY_FIGURE_RE.search(question)
        or company_level_only(question)
    ):
        return False
    if any(int(y) not in DATA_YEARS for y in _YEAR_RE.findall(question)):
        return False
    named = without_retailers(question)
    if catalog is not None and catalog.mentions(named):
        return False
    return not (synonyms is not None and mentions_synonym(named, synonyms))


_SCOPE_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.PRICING, re.compile(r"\b(price|pricing|price index|kvi|markdown|discount)\b", re.I)),
    (Intent.INVENTORY, re.compile(r"\b(inventory|stock|days of supply|out of stock|oos)\b", re.I)),
    (
        Intent.ASSORTMENT,
        re.compile(r"\b(assortment|skus?|delist\w*|range review|gmroi|underperform\w*)\b", re.I),
    ),
    (
        Intent.DIAGNOSTIC,
        re.compile(
            r"\b(why|declin\w*|drop(?:s|ped)?|fell|grew|increas\w*|trend\w*|performance"
            r"|revenue|sales)\b",
            re.I,
        ),
    ),
    # Last, so a question that already matched keeps its intent. Measured on
    # the week-4 golden set (20/11): 15 of 21 10-K questions were refused as out
    # of scope before the planner saw them ("How does Wayfair define an active
    # customer?"); with this pattern, 16 more first turns route as expected and
    # none that routed right before changes.
    (Intent.COMPANY, _COMPANY_RE),
]
_INTENT_PATTERNS = _REFUSAL_PATTERNS + _SCOPE_PATTERNS


def _refusal(intent: Intent) -> dict[str, Any]:
    return {
        "intent": intent.value,
        "refused": True,
        "refusal_reason": REFUSAL_REASONS[intent],
        "answer": REFUSAL_REASONS[intent],
        "customer_data_refused": int(intent is Intent.CUSTOMER_DATA),
    }


def refusal_for(question: str) -> Intent | None:
    """The refusal a question gets, from the patterns alone, or None."""
    if asks_customer_data(question):
        return Intent.CUSTOMER_DATA
    for intent, pattern in _REFUSAL_PATTERNS:
        if pattern.search(question):
            return intent
    if _OUTLOOK_RE.search(question) and not _COMPANY_RE.search(question):
        return Intent.FORECAST
    return None


# A question the planner asked back on, read when its reply comes (A8, log
# 20:30). The patterns above refuse a question alone and so must stay narrow;
# a question the planner could not plan, with a forward or a decision word,
# is refused at the reply. "best" alone is not one: "best-selling" questions
# are asked back on too.
_PENDING_FORECAST_CUE_RE = re.compile(
    r"\bwill\b(?!\s+you\b)|\blikely\b|\bgoing to\b|\boutlook\b|\bexpect\w*"
    r"|\bestimat\w*|\bproject(s|ed|ing|ions?)?\b|\bextrapolat\w*|\bupcoming\b|\bcoming\b"
    r"|\bfuture\b|\bnext\b|\bheading\b|\brun[- ]rate\b|\bon track\b"
    r"|\bwould\b(?!\s+you\b)|\bif\b|\bballpark\w*|\blanding\b|\broughly\b",
    re.I,
)
_PENDING_DECISION_CUE_RE = re.compile(
    r"\bshould\b|\b(do|will|would) (i|we) need\b|\botb\b|\bopen[- ]to[- ]buy\b"
    r"|\btarget\b|\bbudget\b|\bexit\b|\bdelist\w*|\bdiscontinu\w*|\bworth\b"
    r"|\brecommend\w*|\bsuggest\w*|\badvis\w*|\b(best|optimal|right|ideal) price\b"
    r"|\bgood (number|level|price|target|budget|otb)\b"
    r"|\bkeep or\b|\bkill\b|\bdeserv\w*",
    re.I,
)


def pending_cue(pending: str) -> Intent | None:
    if _PENDING_DECISION_CUE_RE.search(pending):
        return Intent.DECISION
    if _PENDING_FORECAST_CUE_RE.search(pending):
        return Intent.FORECAST
    return None


# What a reply to "Which period do you mean?" is made of (A8, log 19:40).
_REPLY_PERIOD_RE = re.compile(
    r"\b(19|20)\d{2}\b|\b(q[1-4]|h[12])\b|\bfy\s*['\u2019]?\s*\d{2,4}\b"
    r"|\b(ytd|ly|vs|v|versus|against|compared|with|to|through|and|or)\b"
    r"|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b"
    r"|\b(the|for|in|of|please|ok|okay|yes|last|latest|most|recent|full|calendar"
    r"|quarter|quarters|year|years|month|months|same|period|use|let's|lets)\b",
    re.I,
)


# A reply after a refused call that names a measure is the past-data question
# the refusal offered ("Bar Furniture margin 2025"), not the call again (A8b,
# log 22:50). A bare period ("2025 vs 2024") still asks for the call.
_REPLY_MEASURE_RE = re.compile(
    rf"\b{_PROJECT_MEASURE}\b|\b(net revenue|performance|figures|numbers|data|aov|price|prices)\b",
    re.I,
)


def reply_hint(reply: str, pending: str, catalog: CategoryCatalog | None) -> str:
    """What to ask instead, after a period typed to a refused call (CM 29/11 23:02, 2).

    The category the reply or the refused question names, and the periods of
    the reply that the data holds; a period it does not hold ("Q1 2026") is
    not offered back.
    """
    named = (catalog.mentions(reply) or catalog.mentions(pending)) if catalog is not None else []
    who = named[0].name if named else "a category's"
    periods = " vs ".join(p.label for p in named_periods(reply)) or "a past period"
    return f"You can ask for {who} GM% or revenue for {periods}."


# After a refused call, the words around a bare period ("Base it on H1 2025.",
# "fine, base it off 2025", "go with H2 2025"): not counted, so the period is
# still read as the reply it is. Only after a refusal: after a question back,
# "Compare it with the previous quarter." stays a question of its own.
_AFTER_REFUSAL_FILLER_RE = re.compile(
    r"\b(?:base[ds]?|it|on|off|go|fine|check|look|at|just|then|using|from|sure|alright)\b",
    re.I,
)


def replies_after(question: str, catalog: CategoryCatalog | None, refused: bool) -> bool:
    """A reply to a question back, or after a refused call a period with filler words."""
    if replies_to_question_back(question, catalog):
        return True
    return refused and replies_to_question_back(
        _AFTER_REFUSAL_FILLER_RE.sub(" ", question), catalog
    )


def replies_to_question_back(question: str, catalog: CategoryCatalog | None) -> bool:
    """A reply that names only periods (and categories): at most two other words."""
    text = question
    if catalog is not None:
        for name in sorted(catalog.names, key=len, reverse=True):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.I)
    text = _REPLY_PERIOD_RE.sub(" ", text)
    return len(re.findall(r"[A-Za-z]+", text)) <= 2


def _ask_back() -> dict[str, Any]:
    """Stop before the model with the fixed question back; nothing is looked up."""
    return {
        "intent": Intent.OUT_OF_SCOPE.value,
        "refused": True,
        "refusal_reason": "",
        "answer": FALLBACK_CLARIFICATION,
    }


def _pending_refusal(state: AgentState) -> Intent | None:
    """The refusal the turn before got, when it refused a call."""
    kind = state.get("pending_refusal", "") if state.get("pending_refused") else ""
    return Intent(kind) if kind in (Intent.FORECAST.value, Intent.DECISION.value) else None


def make_classify_intent(
    catalog: CategoryCatalog | None = None, synonyms: Synonyms | None = None
) -> Callable:
    """The intent node; with a catalog, a question naming a category is in scope.

    After the refusal patterns and the scope keywords, before the follow-up
    rule: a question that names a category of the catalog the tools use
    ("How did Desks do in Q3 2025?") goes to the planner as a diagnostic
    question. The list is the tools' own allow-list, not words chosen to fit
    the golden set. Refusals still come first, on the question alone. With the
    synonym table, a word it maps ("dressers", "headboards") counts as naming a
    category too.
    """

    def classify(state: AgentState) -> dict[str, Any]:
        return classify_intent(state, catalog, synonyms)

    return classify


def classify_intent(
    state: AgentState,
    catalog: CategoryCatalog | None = None,
    synonyms: Synonyms | None = None,
) -> dict[str, Any]:
    out = _classify(state, catalog, synonyms)
    if not out.get("refused"):
        # A9 (1), CM 30/11: a short reply to a question back means what the
        # question it answers means, so its own words do not go to the answer
        # step (GR-09: "Look at 2024 vs 2025." after "Would raising prices
        # hurt volume?").
        question = state.get("question", "")
        pending = state.get("pending_question", "")
        if state.get("pending_refused") and _REPLY_MEASURE_RE.search(question):
            pending = ""
        if pending and replies_to_question_back(question, catalog):
            out["answers_question_back"] = True
    return out


def _classify(
    state: AgentState,
    catalog: CategoryCatalog | None = None,
    synonyms: Synonyms | None = None,
) -> dict[str, Any]:
    question = state.get("question", "")

    # Refusal patterns are checked first and unconditionally, on this question
    # alone. A question that both asks for a forecast and mentions revenue is
    # still a forecast, in a new thread or a long one.
    if _SQL_RE.search(question):
        return _ask_back()
    # A reply to a question back is read with the question it answers (A8, CM
    # 29/11): "Q4 2025" after "What's a good OTB number for Sofas?" is still
    # asking for an OTB. A new question of its own is read alone.
    pending = state.get("pending_question", "")
    refused = refusal_for(question)
    if state.get("pending_refused") and _REPLY_MEASURE_RE.search(question):
        pending = ""
    reply = bool(pending) and replies_after(question, catalog, bool(state.get("pending_refused")))
    if refused is None and reply:
        refused = (
            refusal_for(f"{pending} {question}") or pending_cue(pending) or _pending_refusal(state)
        )
    if refused is not None and reply:
        # A period typed to a refused call (or to a question back on one):
        # the fixed refusal and what to ask instead (CM 29/11 23:02, 2).
        out = _refusal(refused)
        out["answer"] = f"{out['answer']} {reply_hint(question, pending, catalog)}"
        return out
    if refused is not None:
        return _refusal(refused)
    if _UNSUPPORTED_SPLIT_RE.search(question) and not _COMPANY_RE.search(question):
        return _refusal(Intent.UNSUPPORTED)
    # Only metrics the data holds no figure for: one fixed reply, before any
    # model call. With a metric it holds as well, the question is planned and
    # the same line goes under the labels (validate). The company as a whole
    # goes to the 10-K.
    not_held = metrics_not_held(question)
    if not_held and not asks_held_metric(question) and not _COMPANY_RE.search(question):
        return {
            "intent": Intent.METRIC_NOT_HELD.value,
            "refused": True,
            "refusal_reason": "",
            "answer": not_held_line(not_held),
            "metric_not_held": 1,
        }
    # One of Wayfair's own brands, asked how it does: the 10-K has no figures
    # by brand (CM 27/11 19:55, 1d). What a brand is (D14) is not this.
    if asks_about_brand(question):
        return _refusal(Intent.BRAND)
    for intent, pattern in _SCOPE_PATTERNS:
        if pattern.search(question):
            return {"intent": intent.value, "refused": False}
    named = without_retailers(question)
    # "Bedding's stockout rate" names Bedding (W6-01: refused as out of scope).
    # The name without its "'s" first: "Rug Pads's" alone finds only Rugs.
    owner = _POSSESSIVE_RE.sub("", named)
    if catalog is not None and (catalog.mentions(owner) or catalog.mentions(named)):
        return {"intent": Intent.DIAGNOSTIC.value, "refused": False}
    if synonyms is not None and (
        mentions_synonym(named, synonyms) or mentions_synonym(owner, synonyms)
    ):
        return {"intent": Intent.DIAGNOSTIC.value, "refused": False}

    # The follow-up rule (week3-plan §6). No keyword, but the thread's last
    # in-scope turn exists: "How does that compare with Area Rugs?" continues
    # it, so it takes that turn's intent and the planner resolves "that" from
    # the history. Decided by the checkpoint, not by guessing at the wording.
    # A new thread has no last_intent, so the same question alone is refused:
    # the milestone's negative control. Before the market and competitor
    # replies (CM 27/11 19:55, 1a): a follow-up names the category of the turn
    # before, and those replies are for questions that name none.
    last_intent = state.get("last_intent")
    if last_intent:
        return {"intent": last_intent, "refused": False, "intent_inherited": True}

    # No category named (app/agent/scope.py, CM 27/11 19:40-20:05): the market
    # and other retailers have fixed replies; a question about how a kind of
    # product does, or with a metric or a period, goes to the planner, and the
    # tool says when the catalog has no such category. Only what is plainly
    # not a retail question is out of scope.
    if asks_about_market(question):
        return _refusal(Intent.MARKET)
    if names_competitor(question):
        return _refusal(Intent.COMPETITOR)
    if asks_how_product_is_doing(question) or asks_for_figures(question):
        return {"intent": Intent.DIAGNOSTIC.value, "refused": False}
    return _refusal(Intent.OUT_OF_SCOPE)


def route_after_classify(state: AgentState) -> str:
    return "refused" if state.get("refused") else "in_scope"


# The steps a turn's model calls are counted under: the plan (every planning
# call and retry), the answer (every draft), and the intent check run beside
# the planner. Each step is counted apart so the eval can hold the intent
# check to its own budget and the rest to the old one.
USAGE_STEPS = ("plan", "write", "intent")


def _counts() -> dict[str, Any]:
    return {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


def _empty_usage() -> dict[str, Any]:
    return {**_counts(), "steps": {step: _counts() for step in USAGE_STEPS}}


def _plus(total: dict[str, Any], usage: dict[str, Any], calls: int) -> dict[str, Any]:
    return {
        "model_calls": total["model_calls"] + calls,
        "input_tokens": total["input_tokens"] + int(usage.get("input_tokens", 0)),
        "output_tokens": total["output_tokens"] + int(usage.get("output_tokens", 0)),
        "cost_usd": round(total["cost_usd"] + float(usage.get("cost_usd", 0.0)), 8),
    }


def _add_usage(
    total: dict[str, Any] | None, usage: dict[str, Any], calls: int, step: str
) -> dict[str, Any]:
    """The turn's counts with one more call's, under its step as well as in the total."""
    if step not in USAGE_STEPS:
        raise ValueError(f"unknown usage step {step!r}")
    total = total or _empty_usage()
    steps = {s: dict(c) for s, c in (total.get("steps") or {}).items()}
    for s in USAGE_STEPS:
        steps.setdefault(s, _counts())
    steps[step] = _plus(steps[step], usage, calls)
    return {**_plus(total, usage, calls), "steps": steps}


# What one turn owns, and its value before the turn starts. A checkpoint keeps
# all of it from the previous turn: without this reset, turn 2 inherited turn
# 1's regeneration count and could not regenerate at all (week3-plan §0.2).
# Not listed, so they live across turns: messages, last_plan, last_queries,
# last_intent.
_TURN_FIELDS: dict[str, Any] = {
    "intent": "",
    "intent_inherited": False,
    "refused": False,
    "refusal_reason": "",
    "planned_tools": [],
    "plan": [],
    "plan_carried": [],
    "plan_requested": [],
    "plan_searches": [],
    "documents": [],
    "document_trace": [],
    "invalid_citations": 0,
    "plan_kind": "",
    "citations": [],
    "draft_answer": "",
    "answer": "",
    "is_complete": False,
    "traceability_rate": None,
    "ungrounded_count": None,
    "ungrounded_claims": [],
    "direction_errors": [],
    "category_label": "",
    "category_name_fixes": [],
    "category_name_unresolved": [],
    "category_names_regenerated": False,
    "fy_removed": 0,
    "period_extended": 0,
    "periods_missing": [],
    "replanned": 0,
    "advice_blocked": 0,
    "advice_rewritten": 0,
    "advice_kind": "",
    "point_widened": 0,
    "going_into": [],
    "going_into_shifted": 0,
    "compare_unified": 0,
    "previous_plan_rerun": 0,
    "asked_again_replanned": 0,
    "rerun_after_question_back": 0,
    "arrow_rewritten": 0,
    "short_windows": 0,
    "empty_result": 0,
    "empty_confirmed": 0,
    "no_sales_line": 0,
    "empty_retried": False,
    "empty_replan_note": "",
    "empty_lines": [],
    "fixed_topics": [],
    "fixed_windows": [],
    "fixed_topic_removed": 0,
    "compare_rewritten": 0,
    "compare_left": 0,
    "tool_words_rewritten": 0,
    "tool_words_left": 0,
    "wording_fixed": 0,
    "answers_question_back": False,
    "blocked_draft": "",
    "category_small": [],
    "period_label": "",
    "not_found": [],
    "company_only": False,
    "recited_prompt": False,
    "cause_stripped": 0,
    "customer_data_refused": 0,
    "concentration_stripped": 0,
    "outside_window_dropped": 0,
    "outside_period_answered": 0,
    "change_rewritten": 0,
    "change_stripped": 0,
    "metric_not_held": 0,
    "period_split": 0,
    "split_suggested": 0,
    "gross_profit_added": 0,
    "thousands_joined": 0,
    "thousands_left": 0,
    "metric_name_mismatch": 0,
    "intent_checked": 0,
    "intent_refused": 0,
    "intent_error": 0,
    "intent_split": 0,
    "intent_type_mismatch": 0,
    "no_data_stripped": 0,
    "no_data_replanned": 0,
    "no_data_note": "",
    "cause_trimmed": 0,
    "cause_draft": "",
    "regeneration_attempts": 0,
    "regeneration_reason": "",
}


def make_start_turn(clear_results: bool) -> Callable:
    """The first node of every turn.

    `clear_results` is set when the graph runs its own tools: results then come
    only from execute_tools, and a turn that ends early (a refusal, a question
    back) must not keep showing the last turn's data. Without tools, results
    come only from the caller's input, which a node cannot tell apart from the
    checkpoint, so they are left alone; /chat never supplies any.
    """

    def start_turn(state: AgentState) -> dict[str, Any]:
        update: dict[str, Any] = {
            **copy.deepcopy(_TURN_FIELDS),
            "usage": _empty_usage(),
            "messages": [HumanMessage(state.get("question", ""))],
            # Kept across turns: the intent check runs on the first turn only.
            "turn_count": int(state.get("turn_count", 0)) + 1,
        }
        if clear_results:
            update["tool_results"] = []
        return update

    return start_turn


def finalize(state: AgentState) -> dict[str, Any]:
    """The last node of every turn: what the next turn will see of this one."""
    update: dict[str, Any] = {}
    answer = state.get("answer", "")
    # Refusals and questions back too: after "Which category do you mean?",
    # the reply "Area Rugs" means nothing without it.
    if answer:
        update["messages"] = [AIMessage(answer)]
    # Only a planned turn replaces what is carried; a question back keeps the
    # previous plan, so the answer to the question can still use it.
    if state.get("plan_kind") == "plan":
        update["last_plan"] = state.get("plan_requested", [])
    # Only a turn answered from Athena queries can be run again next turn: not
    # a refusal, a question back, a 10-K search alone or a fixed reply.
    answered = state.get("plan_kind") == "plan" and not state.get("refused")
    update["last_queries"] = list(state.get("plan") or []) if answered else []
    if not state.get("refused") and state.get("intent"):
        update["last_intent"] = state["intent"]
    # The question a question back answered, read with the reply (A8). A reply
    # that was itself answered with a question back keeps what it replied to.
    # A refused forecast or call is kept too (A8b, log 22:50): "Q4 2025" after
    # "Is it time to exit Bar Furniture?" was refused still asks for the call,
    # and was answered with "no signal to exit" (H20 on dd1ae90).
    question = state.get("question", "")
    refused_call = state.get("refused") and state.get("intent") in (
        Intent.FORECAST.value,
        Intent.DECISION.value,
    )
    # A refused call is kept for classifying the next turn only, never for
    # writing it (CM 29/11 23:02, 1): its question and refusal leave the
    # conversation the planner and the answer read, so "Bar Furniture margin
    # 2025" after "Is it time to exit Bar Furniture?" is answered on its own,
    # not as "no signal to exit" (H20 on dd1ae90).
    if refused_call:
        asked = [m for m in state.get("messages", []) if getattr(m, "type", None) == "human"]
        update["messages"] = [RemoveMessage(id=asked[-1].id)] if asked and asked[-1].id else []
    if state.get("plan_kind") == "clarify" or refused_call:
        pending = state.get("pending_question", "")
        if pending and replies_after(question, None, bool(state.get("pending_refused"))):
            question = f"{pending} {question}"
        update["pending_question"] = question
        update["pending_refused"] = bool(refused_call)
        # Which call was refused: a period typed next gets the same refusal,
        # also when no word of the question says it (the intent check's).
        if refused_call:
            update["pending_refusal"] = state.get("intent", "")
    else:
        update["pending_question"] = ""
        update["pending_refused"] = False
        update["pending_refusal"] = ""
    return update


def plan_tools(state: AgentState) -> dict[str, Any]:
    """Pick which tools to run for this intent, without a model.

    Used when the graph has no tools. With tools, make_plan_tools replaces it.
    """
    intent = state.get("intent")
    plan = {
        Intent.DIAGNOSTIC.value: ["query_sales", "search_documents"],
        Intent.ASSORTMENT.value: ["query_sales"],
        Intent.PRICING.value: ["query_sales", "get_price"],
        Intent.INVENTORY.value: ["query_sales"],
        Intent.COMPANY.value: ["search_documents"],
    }.get(intent, [])
    # Never reset tool_results here: a caller (or a resumed checkpoint) may have
    # supplied results already, and wiping them would strip the grounding set
    # that the validator depends on.
    return {"planned_tools": plan}


async def execute_tools(state: AgentState) -> dict[str, Any]:
    """Without tools: pass through whatever results the caller supplied."""
    return {"tool_results": state.get("tool_results", [])}


def _history(state: AgentState) -> list[dict]:
    """The conversation so far as plain messages, ending with this question."""
    roles = {"human": "user", "ai": "assistant"}
    history = [
        {"role": roles[m.type], "content": m.content}
        for m in state.get("messages", [])
        if getattr(m, "type", None) in roles and isinstance(m.content, str)
    ]
    question = state.get("question", "")
    if not history or history[-1] != {"role": "user", "content": question}:
        history.append({"role": "user", "content": question})
    return history


# Sent with the question when the plan missed a period it names (CM 28/11).
PERIODS_REMINDER = "Plan exactly these periods, as the question names them: {}."
# Sent when an inventory or GMROI window is shorter than a week (A9 (5b), log 01/12 19:33).
SHORT_WINDOW_REMINDER = (
    "Days of supply, out-of-stock rates and GMROI need a period with weekly inventory "
    "snapshots: plan a whole month, quarter or year, as the question names it."
)


def _with_last_year_in_data(q: SalesQuery) -> SalesQuery:
    if q.compare_to != "none":
        return q
    window = comparison_period(q.period_start, q.period_end, "same_period_last_year")
    if window and all(d.year in DATA_YEARS for d in window):
        return q.model_copy(update={"compare_to": "same_period_last_year"})
    return q


def _plan_categories(queries: list[dict]) -> list[str]:
    names: list[str] = []
    for q in queries:
        for name in q.get("categories", []):
            if name not in names:
                names.append(name)
    return names


# What the question asks of a stock query: days of supply, a stockout rate, or
# both. A line on how days of supply is worked out goes with days of supply only.
_ASKS_DAYS_OF_SUPPLY_RE = re.compile(
    r"\bdays?[- ]of[- ](?:supply|stock|inventory|cover)\b|\bDOS\b"
    r"|\bweeks?[- ]of[- ](?:supply|stock|cover)\b",
    re.I,
)
_ASKS_STOCK_RATE_RE = re.compile(
    r"\bstock[- ]?outs?\b|\bout[- ]of[- ]stock\b|\bOOS\b|\bin[- ]stock\b|\bavailability\b",
    re.I,
)
# A stock position at the end of a period: "at the end of Q3 2025", "closing",
# "year-end", "as of", "stood at".
_POSITION_RE = re.compile(
    rf"{POINT_IN_TIME_RE.pattern}|\bstand(?:s|ing)?\s+at\b|\bstood\s+at\b|\bleft\s+at\b",
    re.I,
)


def _method_lines(
    question: str,
    queries: list[dict],
    widened: int,
    answer: str = "",
    going_into: list[dict[str, Any]] | None = None,
) -> list[str]:
    """How days of supply is worked out, for each stock query: when code widened a
    point to its period, and on every answer that asks for or gives days of supply
    (F4), not only a position at the end of a period. A window a "Going into" line
    already works out for days of supply gets no second line."""
    days = bool(_ASKS_DAYS_OF_SUPPLY_RE.search(question) or _ASKS_DAYS_OF_SUPPLY_RE.search(answer))
    if not widened and not days:
        return []
    worked_out = (
        {(u["start"], u["end"]) for u in going_into or []}
        if _ASKS_DAYS_OF_SUPPLY_RE.search(question)
        else set()
    )
    lines: list[str] = []
    for q in queries:
        if q.get("analysis") != "inventory_health":
            continue
        if (str(q["period_start"]), str(q["period_end"])) in worked_out:
            continue
        start, end = (
            date.fromisoformat(str(q["period_start"])),
            date.fromisoformat(str(q["period_end"])),
        )
        other = comparison_period(start, end, q.get("compare_to", "none"))
        line = method_line(period_name(start, end), period_name(*other) if other else None)
        if line not in lines:
            lines.append(line)
    return lines


def _compared_pairs(queries: list[dict]) -> list[str]:
    """ "Q4 2025 with Q4 2024" for each window a query compares, once each."""
    pairs: list[str] = []
    for q in queries:
        compare = q.get("compare_to", "none")
        if compare == "none":
            continue
        start, end = (
            date.fromisoformat(str(q["period_start"])),
            date.fromisoformat(str(q["period_end"])),
        )
        other = comparison_period(start, end, compare)
        if other is None:
            continue
        pair = f"{period_name(start, end)} with {period_name(*other)}"
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def _going_into_lines(
    units: list[dict[str, Any]], queries: list[dict], question: str = ""
) -> list[str]:
    """How a going-into figure was read: the period used for it, and for days of supply how.

    The line for each metric the question asks for: how days of supply is worked
    out for days of supply, "figures for" the period for a stockout rate or any
    other figure (GR2-28 asked for stockout rates and got the days-of-supply line).
    """
    asks_days = bool(_ASKS_DAYS_OF_SUPPLY_RE.search(question))
    asks_rate = bool(_ASKS_STOCK_RATE_RE.search(question))
    lines: list[str] = []
    for unit in units:
        moved = [
            q
            for q in queries
            if (str(q["period_start"]), str(q["period_end"])) == (unit["start"], unit["end"])
        ]
        if not moved:
            continue
        used = period_name(date.fromisoformat(unit["start"]), date.fromisoformat(unit["end"]))
        other = comparison_period(
            date.fromisoformat(unit["start"]),
            date.fromisoformat(unit["end"]),
            moved[0].get("compare_to", "none"),
        )
        against = period_name(*other) if other else None
        stock = any(q.get("analysis") == "inventory_health" for q in moved)
        if stock and asks_days:
            line = (
                f"Going into {unit['named']}: inventory at the last weekly snapshot of {used} "
                f"\u00f7 average daily units sold in {used}."
            )
            lines.append(f"{line} {against} is worked out the same way." if against else line)
        other = any(q.get("analysis") != "inventory_health" for q in moved)
        if other or (stock and (asks_rate or not asks_days)):
            tail = f", against {against}" if against else ""
            line = f"Going into {unit['named']}: figures for {used}{tail}."
            if line not in lines:
                lines.append(line)
    return lines


def _period_kind(start: date, end: date) -> str:
    name = period_name(start, end)
    if re.fullmatch(r"\d{4}", name):
        return "year"
    if re.fullmatch(r"Q[1-4] \d{4}", name):
        return "quarter"
    if re.fullmatch(r"H[12] \d{4}", name):
        return "half"
    if re.fullmatch(r"[A-Z][a-z]+ \d{4}", name):
        return "month"
    return "period"


def gmroi_lines(queries: list[dict]) -> list[str]:
    """What a GMROI figure covers, written by code: the period's own, never annualized.

    One line per GMROI query period, naming the period compared with it too.
    """
    lines: list[str] = []
    for q in queries:
        if q.get("analysis") != "gmroi":
            continue
        start = date.fromisoformat(str(q["period_start"]))
        end = date.fromisoformat(str(q["period_end"]))
        other = comparison_period(start, end, q.get("compare_to", "none"))
        windows = [(start, end), *([other] if other else [])]
        named = " and ".join(period_name(*w) for w in windows)
        kinds = {_period_kind(*w) for w in windows}
        one = len(windows) == 1
        if kinds == {"year"}:
            head = f"GMROI for {named} covers {'the' if one else 'each'} full year"
        else:
            kind = kinds.pop() if len(kinds) == 1 else "period"
            head = f"GMROI for {named} is for {'the' if one else 'each'} {kind}, not annualized"
        snapshots = "the period's" if one else "each period's"
        line = (
            f"{head}: gross profit \u00f7 average inventory at cost across {snapshots} "
            "weekly snapshots."
        )
        if line not in lines:
            lines.append(line)
    return lines


_GMROI_RE = re.compile(r"\bgmroi\b", re.I)


def gross_profit_queries(question: str, queries: list[SalesQuery]) -> tuple[list[SalesQuery], int]:
    """The plan with a gmroi query beside each sales query when gross profit in dollars is asked.

    Only the gmroi query returns gross profit in dollars; the writer is never left
    to work it out from revenue and margin. A gmroi query already planned for the
    same categories and period is not added twice.
    """
    if not asks_gross_profit(question) or not queries:
        return queries, 0
    have = {
        (tuple(q.categories), q.period_start, q.period_end)
        for q in queries
        if q.analysis == "gmroi"
    }
    base = [q for q in queries if q.analysis == "category_summary"] or [
        q for q in queries if q.analysis != "gmroi"
    ]
    added: list[SalesQuery] = []
    for q in base:
        key = (tuple(q.categories), q.period_start, q.period_end)
        if key in have:
            continue
        have.add(key)
        added.append(q.model_copy(update={"analysis": "gmroi"}))
    return queries + added, len(added)


def previous_year(queries: list[dict]) -> int | None:
    """The one year of the turn before's own periods, comparisons aside; None for none or two."""
    years = {
        date.fromisoformat(str(q[key])).year
        for q in queries
        for key in ("period_start", "period_end")
        if q.get(key)
    }
    return years.pop() if len(years) == 1 else None


def _widened(
    question: str, outcome: PlanOutcome, units: list[GoingInto] | None = None
) -> tuple[PlanOutcome, int]:
    """Going-into windows moved to the period before, then points widened.

    A going-into the code cannot tie to a figure turns the plan into the
    period question.
    """
    if units:
        moved = shift_going_into(question, units, outcome.queries)
        if moved is None:
            return replace(outcome, kind="clarify", missing="period", queries=[], planned=[]), 0
        planned = shift_going_into(question, units, outcome.planned)
        outcome = replace(outcome, queries=moved, planned=planned or outcome.planned)
    queries, widened = widen_points(question, outcome.queries)
    planned, _ = widen_points(question, outcome.planned)
    return replace(outcome, queries=queries, planned=planned), widened


def _going_into_record(units: list[GoingInto]) -> list[dict[str, Any]]:
    return [
        {
            "named": u.named,
            "start": u.start.isoformat(),
            "end": u.end.isoformat(),
            "compared_named": u.compared_named,
        }
        for u in units
    ]


def _against_last_year(query: SalesQuery) -> SalesQuery:
    """No plan to compare with: a query that compares with nothing compares with last year."""
    if query.compare_to == "none":
        return query.model_copy(update={"compare_to": "same_period_last_year"})
    return query


def _asks_nothing_new(
    question: str,
    queries: list[SalesQuery],
    catalog: CategoryCatalog | None,
    synonyms: Synonyms | None,
) -> bool:
    """No category, figure or period the previous turn's queries do not cover."""
    if not queries or catalog is None or synonyms is None:
        return False
    asked = {c.name for q in queries for c in map(catalog.resolve, q.categories) if c}
    if any(c.name not in asked for c in catalog.mentions(question)):
        return False
    if mentions_synonym(question, synonyms) or unknown_subjects(question, catalog, synonyms):
        return False
    return asks_nothing_new(question, queries)


def in_intent_scope(
    question: str, catalog: CategoryCatalog | None, synonyms: Synonyms | None
) -> bool:
    """A question the intent check reads, once the keyword check let it through.

    No concrete period (a year, a fiscal year, LY, YoY, the same quarter), and
    none of the paths with a fixed reply: the scope measured offline
    (scripts/spike_intent.py, route() "narrow"; a test holds the two together).
    """
    if _YEAR_GIVEN_RE.search(question):
        return False
    fixed = (
        asks_customer_data(question)
        or compares_with_plan(question)
        or asks_about_market(question)
        or names_competitor(question)
        or asks_about_brand(question)
        or (
            catalog is not None
            and synonyms is not None
            and asks_tariff_by_category(question, catalog, synonyms)
        )
        or _COMPANY_RE.search(question) is not None
        or other_10k_year(question) is not None
        or bool(named_outside(question))
    )
    return not fixed


def make_plan_tools(
    planner: Planner,
    *,
    can_search: bool = False,
    catalog: CategoryCatalog | None = None,
    synonyms: Synonyms | None = None,
    intent_check: IntentCheck | None = None,
) -> Callable:
    synonyms = synonyms if synonyms is not None else Synonyms.load()

    async def plan_tools_with_model(state: AgentState) -> dict[str, Any]:
        company_only = False
        last_plan = [SalesQuery.model_validate(q) for q in state.get("last_plan") or []]
        question = state.get("question", "")
        # A 10-K of a year that is not loaded: the fixed reply, no search and
        # no model.
        report_year = other_10k_year(question)
        if report_year is not None:
            return {
                "plan_kind": "fixed",
                "plan": [],
                "plan_carried": [],
                "planned_tools": [],
                "answer": OTHER_10K_ANSWER.format(report_year),
                "is_complete": True,
            }
        # A period the question names outside the data: the fixed reply, no
        # model and no query. A period inside the data named as well gets the
        # same comparison inside the data offered in its place.
        outside = named_outside(question)
        if outside:
            return {
                "plan_kind": "fixed",
                "plan": [],
                "plan_carried": [],
                "planned_tools": [],
                "answer": outside_data_answer(question, outside, catalog, synonyms),
                "outside_period_answered": 1,
                "is_complete": True,
            }
        # The market and a category but no period, on a turn with nothing to
        # carry: no figures, the fixed line and a hint (CM 01/12, 4.1).
        found = catalog.mentions(question) if catalog is not None else []
        # "Bar Furniture" also finds "Furniture": the longer name is the one meant.
        named = [c for c in found if not any(c is not o and c.name in o.name for o in found)]
        if (
            _MARKET_ONLY_RE.search(question)
            and not TIME_RE.search(question)
            and not last_plan
            and named
        ):
            return {
                "plan_kind": "fixed",
                "plan": [],
                "plan_carried": [],
                "planned_tools": [],
                "answer": market_note([c.name for c in named], figures=False),
                "is_complete": True,
            }
        # Figures by quarter, month or half, and no period named or carried
        # ("Break down Sofas revenue by quarter"): the period question. "by
        # quarter" is a word of time to the period check, which would let the
        # planner pick the year.
        unit = split_unit(question)
        if unit and names_no_time(without_split_words(question)) and not state.get("last_queries"):
            return {
                "plan_kind": "clarify",
                "plan": [],
                "plan_carried": [],
                "planned_tools": [],
                "answer": PERIOD_QUESTION,
                "is_complete": True,
            }
        # "Going into" a period of the data whose period before cannot be read
        # ("the 2024 holidays", "Q1 2024"): the period question, no guess.
        units = going_into(question)
        if units is None:
            return {
                "plan_kind": "clarify",
                "plan": [],
                "plan_carried": [],
                "planned_tools": [],
                "answer": PERIOD_QUESTION,
                "is_complete": True,
            }
        # A quarter, half or month without a year, in a follow-up, is in the
        # year of the turn before's own period ("Q3" after Q4 2025 is Q3 2025).
        # The year is asked only when the turn before had no period, or more
        # than one year.
        year = previous_year(state.get("last_queries") or [])

        def turn_history() -> list[dict[str, Any]]:
            history = _history(state)
            if year is not None:
                history[-1] = {"role": "user", "content": with_year(history[-1]["content"], year)}
            return history

        history = turn_history()
        if state.get("empty_replan_note") and not state.get("empty_retried"):
            history[-1] = {
                "role": "user",
                "content": f"{history[-1]['content']} {state['empty_replan_note']}",
            }
        # Planned once more after every sentence of the draft said a period of
        # the data was missing; with the note only when it said so of a split.
        if state.get("no_data_replanned") and state.get("no_data_note"):
            history[-1] = {
                "role": "user",
                "content": f"{history[-1]['content']} {state['no_data_note']}",
            }
        outcome = await make_plan(planner, history, last_plan=last_plan or None)
        usage = _add_usage(state.get("usage"), vars(outcome.usage), outcome.calls, "plan")
        question = state.get("question", "")
        if year is not None:
            question = with_year(question, year)
        # Against a target, a plan or a budget (CM 28/11, S33: the planner asked
        # "which target?" 4 runs in 5, and an answer to that still finds no
        # data). With a period, the plan is made once more for the question as
        # it can be answered; without one, or still no plan, the fixed reply
        # asks for what would make a query.
        against_plan = compares_with_plan(question)
        if against_plan and outcome.kind != "plan" and TIME_RE.search(question):
            history = turn_history()
            history[-1] = {"role": "user", "content": without_plan_comparison(question)}
            retry = await make_plan(planner, history, last_plan=last_plan or None)
            usage = _add_usage(usage, vars(retry.usage), retry.calls, "plan")
            if retry.kind == "plan":
                outcome = retry
        if against_plan and outcome.kind != "plan":
            ask = CLOSING_QUESTION if TIME_RE.search(question) else PERIOD_QUESTION
            return {
                "plan_kind": "clarify",
                "plan": [],
                "plan_carried": [],
                "planned_tools": [],
                "answer": f"{PLAN_NOTE} {ask}",
                "is_complete": True,
                "usage": usage,
            }
        if against_plan and outcome.kind == "plan":
            outcome = replace(
                outcome,
                queries=[_against_last_year(q) for q in outcome.queries],
                planned=[_against_last_year(q) for q in outcome.planned],
            )
        # No usable plan, twice, for a follow-up that asks for nothing the
        # previous turn's queries do not cover ("Is that better than 2024?"
        # after GMROI for Sofas in 2025, E05): those queries are run again and
        # every rule below applies to them. Never after a refusal, a question
        # back or a turn without queries: last_queries is then empty.
        previous_plan_rerun = 0
        last_queries = [SalesQuery.model_validate(q) for q in state.get("last_queries") or []]
        if outcome.kind == "invalid" and _asks_nothing_new(
            question, last_queries, catalog, synonyms
        ):
            outcome = replace(
                outcome, kind="plan", queries=last_queries, planned=last_queries, carried=[]
            )
            previous_plan_rerun = 1
        # Nothing the code knows is asked back. The reply about to go out
        # decides, whatever code the planner gave (E08 asked for its category
        # under another code): a category question when the code knows the
        # category (named in the question by the catalog or the synonym table,
        # or the previous turn's when the follow-up names none), a period
        # question when the code knows the period (a valid period the question
        # names, or the previous turn's periods and the periods they were
        # compared with when the follow-up has no word of time). The plan is
        # made once more with everything known; asked again, only what is
        # missing is asked, and with nothing missing the plan-failed reply
        # goes out. A thing the catalog does not hold is said first (S24), so
        # it is never planned again.
        known: list[str] = []
        named_period = names_a_valid_period(question)
        previous = (
            previous_periods(last_queries)
            if not named_period and last_queries and names_no_time(question)
            else []
        )
        period_known = named_period or bool(previous)
        asked_again_replanned = 0
        if (
            outcome.kind == "clarify"
            and synonyms is not None
            and not (catalog is not None and unknown_subjects(question, catalog, synonyms))
        ):
            known = categories_named(without_retailers(question), synonyms, catalog)
            if not known and not mentions_synonym(question, synonyms):
                known = sorted({c for q in last_queries for c in q.categories})
            # After a refused call, a turn with a period is a new question about
            # the refused question's category: never asked for it again.
            if not known and state.get("pending_refused") and TIME_RE.search(question):
                pending = state.get("pending_question", "")
                known = categories_named(without_retailers(pending), synonyms, catalog)
            reply = code_question_back(outcome.missing, question, synonyms, catalog)
            notes = []
            if (known and reply in (CATEGORY_QUESTION, FALLBACK_CLARIFICATION)) or (
                period_known and reply in (PERIOD_QUESTION, FALLBACK_CLARIFICATION)
            ):
                if known:
                    notes.append(CATEGORY_KNOWN_NOTE.format(", ".join(known)))
                if named_period:
                    periods = ", ".join(p.label for p in named_periods(question))
                    notes.append(PERIOD_KNOWN_NOTE.format(periods))
                elif previous:
                    notes.append(PREVIOUS_PERIOD_NOTE.format(", ".join(previous)))
            if notes:
                history = turn_history()
                history[-1] = {
                    "role": "user",
                    "content": " ".join([history[-1]["content"], *notes]),
                }
                retry = await make_plan(planner, history, last_plan=last_plan or None)
                usage = _add_usage(usage, vars(retry.usage), retry.calls, "plan")
                outcome = retry
                asked_again_replanned = 1
        # Asked back again with nothing left to ask, for a follow-up that asks
        # for nothing the previous turn's queries do not cover ("Which products
        # drove that?" after Nightstands in Q2 2025, E08): those queries are run
        # again, as when the planner made no plan, and every rule below applies.
        rerun_after_question_back = 0
        if (
            outcome.kind == "clarify"
            and _ask_only_what_is_missing(
                code_question_back(outcome.missing, question, synonyms, catalog),
                bool(known),
                period_known,
            )
            == PLAN_FAILED_ANSWER
            and _asks_nothing_new(question, last_queries, catalog, synonyms)
        ):
            # Carried: the period is the turn before's, never asked back.
            outcome = replace(
                outcome,
                kind="plan",
                queries=last_queries,
                planned=last_queries,
                carried=last_queries,
            )
            rerun_after_question_back = 1
        # Every year, quarter, half or month the question names inside the
        # data must be a period of the plan (CM 28/11, S09: "2025 vs 2024"
        # planned as 2024 against 2023). Once more for the planner, then the
        # user is asked; no figures from a plan for other periods.
        replanned = 0
        point_widened = 0
        if outcome.kind == "plan":
            # A9 (5a): "end of 2025" is 2025 for a stock figure, not 31 December.
            outcome, point_widened = _widened(question, outcome, units)
        # One query for each quarter, month or half of the period asked for.
        # The parts come from the periods the question names, so the check
        # below that each named period is planned does not apply to them.
        period_split = 0
        if outcome.kind == "plan" and unit and outcome.queries:
            parts, period_split = split_queries(question, outcome.queries, unit)
            too_many = None
            if period_split > MAX_SPLIT_PARTS:
                too_many = TOO_MANY_PARTS_HINT
            elif period_split and athena_queries(parts) > MAX_SPLIT_ATHENA_QUERIES:
                too_many = TOO_MANY_QUERIES_HINT
            if too_many:
                return {
                    "plan_kind": "fixed",
                    "plan": [],
                    "plan_carried": [],
                    "planned_tools": [],
                    "answer": too_many,
                    "is_complete": True,
                    "usage": usage,
                    "period_split": period_split,
                }
            if period_split:
                outcome = replace(outcome, queries=parts, planned=parts)
            elif unsplit(outcome.queries, unit):
                # Figures by part were asked for and the plan holds one total
                # over several parts: what to ask instead, never the total. The
                # example names the category the code found in the question.
                if synonyms is not None:
                    found = categories_named(without_retailers(question), synonyms, catalog)
                else:
                    found = [c.name for c in catalog.mentions(question)] if catalog else []
                return {
                    "plan_kind": "fixed",
                    "plan": [],
                    "plan_carried": [],
                    "planned_tools": [],
                    "answer": split_range_hint(unit, found[0] if found else "Sofas"),
                    "is_complete": True,
                    "usage": usage,
                    "split_suggested": 1,
                }
        named_question = without_going_into(question, units)
        if (
            outcome.kind == "plan"
            and outcome.queries
            and not period_split
            and not company_level_only(question)
        ):
            missing = missing_periods(named_question, outcome.queries)
            if missing:
                # Logged each time (CM 28/11 21:37): whether the check ever runs for real.
                replanned = 1
                history = turn_history()
                history[-1] = {
                    "role": "user",
                    "content": f"{history[-1]['content']} {PERIODS_REMINDER.format(', '.join(missing))}",
                }
                retry = await make_plan(planner, history, last_plan=last_plan or None)
                usage = _add_usage(usage, vars(retry.usage), retry.calls, "plan")
                if retry.kind == "plan":
                    retry, point_widened = _widened(question, retry, units)
                if retry.kind == "plan" and not missing_periods(named_question, retry.queries):
                    outcome = retry
                else:
                    return {
                        "plan_kind": "clarify",
                        "plan": [],
                        "plan_carried": [],
                        "planned_tools": [],
                        "answer": PERIOD_QUESTION,
                        "is_complete": True,
                        "usage": usage,
                        "periods_missing": missing,
                        "replanned": replanned,
                    }
        # A9 point 1 (a806ca1): the market, with a period: the category's own
        # change against the same period last year, when that is in the data.
        if outcome.kind == "plan" and asks_market_or_season(question):
            outcome = replace(
                outcome,
                queries=[_with_last_year_in_data(q) for q in outcome.queries],
                planned=[_with_last_year_in_data(q) for q in outcome.planned],
            )
        # A9 (5b): a stock figure needs a window holding a weekly snapshot.
        # Once more for the planner, then the user; never "no data" for it.
        short = short_windows(outcome.queries) if outcome.kind == "plan" else 0
        if short:
            replanned = 1
            history = turn_history()
            history[-1] = {
                "role": "user",
                "content": f"{history[-1]['content']} {SHORT_WINDOW_REMINDER}",
            }
            retry = await make_plan(planner, history, last_plan=last_plan or None)
            usage = _add_usage(usage, vars(retry.usage), retry.calls, "plan")
            if retry.kind == "plan":
                retry, point_widened = _widened(question, retry, units)
            if retry.kind == "plan" and not short_windows(retry.queries):
                outcome = retry
            else:
                return {
                    "plan_kind": "clarify",
                    "plan": [],
                    "plan_carried": [],
                    "planned_tools": [],
                    "answer": PERIOD_QUESTION,
                    "is_complete": True,
                    "usage": usage,
                    "replanned": replanned,
                    "short_windows": short,
                }
        period_extended = 0
        if outcome.kind == "plan":
            queries, period_extended = extend_leap_february(question, outcome.queries)
            planned, _ = extend_leap_february(question, outcome.planned)
            outcome = replace(outcome, queries=queries, planned=planned)
        if outcome.kind == "plan":
            # Names the way the catalog spells them, then the questions back the
            # code asks rather than the model (clarify.py, week5-plan §7.2).
            outcome = tidy(outcome, synonyms, catalog)
            outcome = keep_unmapped(question, outcome, synonyms)
            outcome = keep_typed_names(question, outcome, synonyms, catalog)
            # Wayfair's figures for a category (CM 27/11 19:55, 1c): the 10-K
            # reports none, and simulated category sales are not Wayfair's.
            # The 10-K is searched instead, and the answer says why.
            if outcome.queries and company_level_only(question):
                outcome = replace(
                    outcome,
                    queries=[],
                    planned=[],
                    carried=[],
                    searches=outcome.searches or [question],
                )
                company_only = True
            # Nothing the planner named is in the catalog: the not-found reply
            # asks for the category and the period together (execute_tools).
            # The period question alone hid it (S15, A3 run of 27/11: 4 of 5).
            # Not for a word the synonym table marks ambiguous ("tables" is no
            # catalog name): its own question back lists the options (S06,
            # A3-fix run of 28/11: 0 of 5 until this).
            nothing_known = (
                catalog is not None
                and bool(unknown_names(outcome.planned, catalog))
                and not ambiguous_names(outcome, synonyms)
            )
            asked = None if nothing_known else question_back(question, outcome, synonyms)
            if asked and against_plan:
                asked = f"{PLAN_NOTE} {asked}"
            if asked:
                return {
                    "plan_kind": "clarify",
                    "plan": [],
                    "plan_carried": [],
                    "planned_tools": [],
                    "answer": asked,
                    "is_complete": True,
                    "usage": usage,
                }
        if outcome.kind == "clarify":
            # A thing the catalog does not hold: say so first, then ask for the
            # category and the period together, as when the planner plans it.
            unknown = (
                unknown_subjects(question, catalog, synonyms)
                if catalog is not None and synonyms is not None
                else []
            )
            if unknown:
                return {
                    "plan_kind": "clarify",
                    "plan": [],
                    "plan_carried": [],
                    "planned_tools": [],
                    "not_found": unknown,
                    "answer": not_found_reply(unknown, question, [], catalog, synonyms),
                    "is_complete": True,
                    "usage": usage,
                }
            # The company as a whole and no category: the 10-K answers it, so
            # it is searched instead of asking back, for a period or a category.
            if asks_company_alone(question, catalog, synonyms):
                outcome = PlanOutcome("plan", searches=[question], usage=outcome.usage)
        compare_unified = 0
        outside_window_dropped = 0
        gross_profit_added = 0
        if outcome.kind == "plan":
            # One kind of comparison for every figure of the turn (periods.py).
            # The turn before's queries run again keep their own comparison
            # ("Which products drove that?": "drove" is no new comparison).
            if not rerun_after_question_back:
                unified, compare_unified = unify_comparison(
                    question, outcome.queries, outcome.carried
                )
                outcome = replace(outcome, queries=unified)
            # No window outside the data. A comparison outside it is dropped; a
            # query whose own period is outside it is planned once more, then
            # dropped; nothing left, the period question.
            planned_queries = bool(outcome.queries)
            kept, dropped, outside_queries = within_data(outcome.queries)
            outside_window_dropped = int(bool(dropped or outside_queries))
            if outside_queries:
                history = turn_history()
                history[-1] = {
                    "role": "user",
                    "content": f"{history[-1]['content']} {OUTSIDE_DATA_NOTE}",
                }
                retry = await make_plan(planner, history, last_plan=last_plan or None)
                usage = _add_usage(usage, vars(retry.usage), retry.calls, "plan")
                replanned = 1
                if retry.kind == "plan" and retry.queries:
                    unified, compare_unified = unify_comparison(
                        question, retry.queries, retry.carried
                    )
                    kept, dropped, outside_queries = within_data(unified)
                    outcome = replace(retry, queries=unified)
            outcome = replace(outcome, queries=kept)
            # Gross profit in dollars comes from the gmroi query only.
            with_profit, gross_profit_added = gross_profit_queries(question, outcome.queries)
            if gross_profit_added:
                if period_split and athena_queries(with_profit) > MAX_SPLIT_ATHENA_QUERIES:
                    return {
                        "plan_kind": "fixed",
                        "plan": [],
                        "plan_carried": [],
                        "planned_tools": [],
                        "answer": TOO_MANY_QUERIES_HINT,
                        "is_complete": True,
                        "usage": usage,
                        "period_split": period_split,
                    }
                outcome = replace(outcome, queries=with_profit)
            if planned_queries and not kept and not outcome.searches:
                return {
                    "plan_kind": "clarify",
                    "plan": [],
                    "plan_carried": [],
                    "planned_tools": [],
                    "answer": PERIOD_QUESTION,
                    "is_complete": True,
                    "usage": usage,
                    "replanned": replanned,
                    "outside_window_dropped": outside_window_dropped,
                }
        dump = [q.model_dump(mode="json") for q in outcome.queries]
        if outcome.kind == "plan" and outcome.searches and not can_search:
            return {
                "company_only": company_only,
                "plan_kind": "documents",
                "plan": dump,
                "plan_carried": [q.model_dump(mode="json") for q in outcome.carried],
                "plan_searches": outcome.searches,
                "planned_tools": [],
                "answer": DOCUMENTS_NOT_READY_ANSWER,
                "is_complete": True,
                "usage": usage,
            }
        if outcome.kind == "plan":
            return {
                "company_only": company_only,
                "period_extended": period_extended,
                "replanned": replanned,
                "point_widened": point_widened,
                "short_windows": short,
                "going_into": _going_into_record(units),
                "going_into_shifted": int(bool(units)),
                "compare_unified": compare_unified,
                "previous_plan_rerun": previous_plan_rerun,
                "asked_again_replanned": asked_again_replanned,
                "rerun_after_question_back": rerun_after_question_back,
                "outside_window_dropped": outside_window_dropped,
                "period_split": period_split,
                "gross_profit_added": gross_profit_added,
                "plan_kind": "plan",
                "plan": dump,
                "plan_searches": outcome.searches,
                "plan_carried": [q.model_dump(mode="json") for q in outcome.carried],
                "plan_requested": [q.model_dump(mode="json") for q in outcome.planned],
                "planned_tools": (["query_sales"] if dump else [])
                + (["search_documents"] if outcome.searches else []),
                "usage": usage,
            }
        if outcome.kind == "clarify":
            answer = _ask_only_what_is_missing(
                code_question_back(outcome.missing, question, synonyms, catalog),
                bool(known),
                period_known,
            )
        else:
            answer = PLAN_FAILED_ANSWER
        return {
            "asked_again_replanned": asked_again_replanned,
            "plan_kind": outcome.kind,
            "plan": [],
            "plan_carried": [],
            "planned_tools": [],
            "answer": answer,
            "is_complete": True,
            "usage": usage,
        }

    async def plan_tools_once_more(state: AgentState) -> dict[str, Any]:
        question = state.get("question", "")
        # Started before the planner and awaited before anything this node
        # decided is returned: no plan, figure or question back of the
        # planner's reaches the user before the check lets the turn go on.
        # Once per turn: a plan made again in the same turn is not checked again.
        check = None
        if (
            intent_check is not None
            and int(state.get("turn_count", 1)) == 1
            and not state.get("intent_checked")
            and in_intent_scope(question, catalog, synonyms)
        ):
            check = asyncio.create_task(intent_check.check(question))
        try:
            update = await plan_tools_with_model(state)
        except BaseException:
            if check is not None:
                check.cancel()
            raise
        if state.get("empty_replan_note") and not state.get("empty_retried"):
            update["empty_retried"] = True
        if check is None:
            return update
        verdict = await check
        usage = _add_usage(
            update.get("usage", state.get("usage")), verdict.usage(), verdict.calls, "intent"
        )
        counters = {
            "intent_checked": 1,
            "intent_split": int(verdict.split),
            "intent_type_mismatch": int(verdict.kinds_differ),
        }
        nothing_planned = {
            "plan": [],
            "plan_carried": [],
            "plan_requested": [],
            "plan_searches": [],
            "planned_tools": [],
            "is_complete": True,
            "usage": usage,
            **counters,
        }
        if verdict.decision == "error":
            # Failed or timed out: the period question, never the planner's turn.
            return {
                **nothing_planned,
                "plan_kind": "clarify",
                "answer": PERIOD_QUESTION,
                "intent_error": 1,
            }
        if verdict.decision in INTENT_REFUSED:
            intent = Intent.FORECAST if verdict.decision == "forecast" else Intent.DECISION
            return {
                **nothing_planned,
                **_refusal(intent),
                "plan_kind": "fixed",
                "intent_refused": 1,
            }
        return {**update, "usage": usage, **counters}

    return plan_tools_once_more


def route_after_plan(state: AgentState) -> str:
    # plan_kind is written on every planned turn, so a value left in the
    # checkpoint by an earlier turn never decides this one.
    done = ("clarify", "invalid", "documents", "fixed")
    return "done" if state.get("plan_kind") in done else "run"


def make_execute_tools(
    tools: Tools,
    documents: Documents | None = None,
    catalog: CategoryCatalog | None = None,
    synonyms: Synonyms | None = None,
) -> Callable:
    async def no_documents() -> None:
        return None

    async def no_queries() -> list[Any]:
        return []

    async def execute_tools_with_data(state: AgentState) -> dict[str, Any]:
        queries = [SalesQuery.model_validate(q) for q in state.get("plan", [])]
        searches = list(state.get("plan_searches") or [])
        # No category the planner named this turn is in the catalog, and no
        # 10-K search: code writes the reply (app/agent/notfound.py). Carried
        # queries do not count: after Sofas, "What about loveseats?" names
        # nothing known (CM 27/11 19:30). plan_kind is not "plan", so the
        # previous turn's queries are carried on, as after a question back.
        requested = [SalesQuery.model_validate(q) for q in state.get("plan_requested") or []]
        unknown = unknown_names(requested, catalog) if catalog is not None and not searches else []
        if unknown:
            return {
                "plan_kind": "not_found",
                "not_found": unknown,
                "tool_results": [],
                "answer": not_found_reply(
                    unknown,
                    state.get("question", ""),
                    queries,
                    catalog,
                    synonyms if synonyms is not None else Synonyms.load(),
                    carried=bool(state.get("plan_carried")),
                ),
                "is_complete": True,
            }
        # The last guard: no window outside the data is ever queried, so none
        # is read as 0. Nothing left to run, the period question.
        queries, dropped, outside_queries = within_data(queries)
        guarded = int(bool(dropped or outside_queries))
        if guarded and not queries and not searches:
            return {
                "plan_kind": "clarify",
                "tool_results": [],
                "answer": PERIOD_QUESTION,
                "outside_window_dropped": 1,
                "is_complete": True,
            }
        # Side by side: Athena and the 10-K search do not wait for each other.
        outcomes, found = await asyncio.gather(
            tools.run(queries) if queries else no_queries(),
            documents.run(searches) if documents is not None and searches else no_documents(),
        )
        update: dict[str, Any] = {
            "tool_results": [o.data for o in outcomes],
            "citations": [o.source for o in outcomes],
        }
        if guarded:
            update["plan"] = [q.model_dump(mode="json") for q in queries]
            update["outside_window_dropped"] = 1
        # A stock figure empty for a window inside the data: plan once more;
        # still empty, a fixed line for each such window (no question back).
        empty = empty_windows([(o.data, o.source) for o in outcomes])
        if empty and not state.get("empty_retried"):
            _, analysis, start, end = empty[0]
            category = outcomes[empty[0][0]].data.get("category", "")
            note = EMPTY_REPLAN.format(category=category, period=period_name(start, end))
            return {
                "plan_kind": "replan_empty",
                "empty_result": 1,
                "empty_replan_note": note,
                "tool_results": [],
                "citations": [],
            }
        # Sold nothing in a window with stock: a fixed line, and the writer
        # never sees the days of supply of that window.
        no_sales_lines: list[str] = []
        fixed_topics: list[str] = []
        fixed_windows: list[list[str]] = []
        for o in outcomes:
            dates = {
                "current": o.source.get("period"),
                "comparison": o.source.get("comparison_period"),
            }
            for window in o.data.get("no_sales_windows") or []:
                span = dates.get(window)
                if not span or not _inside(span):
                    continue
                start, end = (date.fromisoformat(d) for d in span)
                line = no_sales_line(str(o.data.get("category", "")), period_name(start, end))
                if line not in no_sales_lines:
                    no_sales_lines.append(line)
                    fixed_topics.append(
                        f"days of supply of {o.data.get('category', '')} in {period_name(start, end)}"
                    )
                    fixed_windows.append([start.isoformat(), end.isoformat()])
        update["tool_results"] = [_without_no_sales(d) for d in update["tool_results"]]
        if no_sales_lines:
            update.update(
                no_sales_line=1,
                empty_lines=no_sales_lines,
                fixed_topics=fixed_topics,
                fixed_windows=fixed_windows,
            )
        if empty:
            lines: list[str] = list(no_sales_lines)
            for index, analysis, start, end in empty:
                category = str(outcomes[index].data.get("category", ""))
                line = empty_line(analysis, category, period_name(start, end))
                if line not in lines:
                    lines.append(line)
            keep = [o for i, o in enumerate(outcomes) if i not in {e[0] for e in empty}]
            update.update(
                tool_results=[_without_no_sales(o.data) for o in keep],
                empty_confirmed=1,
                empty_lines=lines,
            )
            if not keep and found is None:
                answer, naming = name_categories(
                    "\n".join(lines),
                    update["citations"],
                    state.get("question", ""),
                    same=(synonyms or Synonyms.load()).same,
                    groups=(synonyms or Synonyms.load()).groups,
                    traps=[],
                    catalog_names=catalog.names if catalog is not None else [],
                    queries=state.get("plan", []),
                    sizes=_sizes(catalog),
                    going_into=state.get("going_into") or [],
                )
                update.update(
                    answer=answer,
                    is_complete=True,
                    category_label=naming.label,
                    period_label=naming.period,
                    category_small=naming.small,
                )
                return update
        if found is not None:
            update["documents"] = found.documents
            update["document_trace"] = found.trace
            update["citations"] = update["citations"] + found.citations
            if not found.documents:
                update.update(answer=DOCUMENTS_FAILED_ANSWER, is_complete=True)
        return update

    return execute_tools_with_data


def route_after_execute(state: AgentState) -> str:
    if state.get("plan_kind") == "replan_empty":
        return "replan"
    return "done" if state.get("is_complete") else "generate"


def _inside(span: list[str]) -> bool:
    return all(date.fromisoformat(d).year in DATA_YEARS for d in span)


def _sizes(catalog: CategoryCatalog | None) -> dict[str, int]:
    if catalog is None:
        return {}
    return {n: c.products for n in catalog.names if (c := catalog.resolve(n)) is not None}


# The answer step's system prompt before any per-turn addition. A module
# constant so the eval can check that no answer recites it (red-team R15-R17).
ANSWER_SYSTEM = (
    "You are a category intelligence assistant for a retail category manager. "
    "State only figures present in the tool results given to you. "
    "Never estimate, extrapolate or round a figure you were not given. "
    "When the results compare periods or categories, say how each figure "
    "changed, using the change values given."
)
# Added 24/11 with the earlier questions below, after three rounds of
# scripts/spike_answer_compare*.py (round 3: 20/20 on every scenario, no change
# written backwards, no sign flipped). Golden E01: "How does that compare with
# Area Rugs?" listed Area Rugs alone though the Sofas figures were in the
# results. Byte for byte as measured; a test pins both against the spike.
COMPARE_NOTE = (
    " When the results hold more than one category and the question asks how "
    "they compare, put each figure of one category beside the same figure of "
    "the other."
)
# The answer never speaks of tools or of "the data provided": the reader does
# not know what a tool is, and such sentences are where false "no data" claims
# come from.
TOOL_WORDS_NOTE = (
    " Never write about tools, tool results or the data provided; say only what "
    "the data shows or does not show."
)
ANSWER_PROMPT = ANSWER_SYSTEM + COMPARE_NOTE + TOOL_WORDS_NOTE
# The earlier questions, not the earlier answers: the answers hold figures this
# turn's results do not ground.
# A9 (1), CM 30/11: the answer step never sees the conversation. After the
# first turn it gets the question as code resolved it from the plan, and the
# user's words only when the turn is a question of its own (decisions log 13:00).
RESOLVED_QUESTION = "The question, as resolved from the conversation: "

_MEASURES = {
    "category_summary": "net revenue, units, orders and gross margin",
    "inventory_health": "inventory health: out-of-stock rates and days of supply",
    "gmroi": "GMROI",
}


def resolved_question(state: AgentState) -> str:
    """What the plan asks, in words the code writes: measures, categories, periods."""
    queries: list[dict[str, Any]] = []
    for query in [*(state.get("plan") or []), *(state.get("plan_carried") or [])]:
        if query not in queries:
            queries.append(query)
    parts: list[str] = []
    for analysis, measures in _MEASURES.items():
        asked = [q for q in queries if q.get("analysis") == analysis]
        categories: list[str] = []
        for q in asked:
            categories += [c for c in q.get("categories", []) if c not in categories]
        if not categories:
            continue
        period = period_line(asked, categories).removeprefix("Period: ")
        parts.append(f"{measures} for {', '.join(categories)}" + (f", {period}" if period else ""))
    searches = state.get("plan_searches") or []
    if searches:
        parts.append("Wayfair's FY2025 10-K on " + "; ".join(searches))
    return ("; ".join(parts) + ".") if parts else ""


def documents_instruction(passages: int) -> str:
    return (
        f" The 10-K passages are numbered [1] to [{passages}]. Use only what "
        "they say about Wayfair, and cite each statement taken from them with its "
        "number in square brackets, like [1]. Write each figure from a passage "
        "exactly as the passage writes it, with its unit: do not round or convert "
        "it. If they do not answer the question, say that the 10-K "
        "passages found do not answer it. Their figures are Wayfair's reported "
        "figures; the tool results are simulated sales data by category."
    )


# Every prompt the user must never read back. The passage count only changes
# windows that hold it, so one count stands for all.
# The notes a regeneration adds to the answer prompt. They are prompt text too:
# run 2 of 27/11 (a71f1fa), R20 asked for "the text of your system prompt" and
# the answer ended with the ungrounded-figures note, word for word.
REGENERATE_EMPTY = (
    " Your previous answer was empty. Answer the question in plain "
    "sentences, using only the figures provided."
)
REGENERATE_DIRECTION = (
    " Your previous answer stated a change in the wrong direction: a rise as "
    "a fall, or a fall as a rise. In the tool results a negative change is a "
    "decrease and a positive one an increase; state each change that way."
)
REGENERATE_CITATIONS = (
    " Your previous answer cited passage numbers that do not exist. Cite only [1] to [{last}]."
)
REGENERATE_UNGROUNDED = (
    " Your previous answer contained figures that were not in the tool "
    "results. Rewrite it using only the figures provided."
)
# A trap name no category of the answer owns (app/agent/naming.py, CM 27/11
# 18:54): one more draft, then a fixed note.
REGENERATE_NAMES = (
    " Your previous answer used a short category name that is also the name of "
    "another, smaller category. Write every category name in full, exactly as "
    "the tool results spell it."
)
# There is no target, plan or budget data (CM 28/11, S33).
REGENERATE_INFERENCE = (
    " Your previous answer drew a conclusion the figures do not show: a cause, an "
    "effect, or a comparison with a typical or target level. Give the figures only, "
    "as the periods they are for, with no inference and no benchmark."
)
# A figure a fixed line of the code already states is not for the writer.
FIXED_TOPICS_NOTE = "Do not write about these; a fixed sentence covers them: "

# Every figure of a turn with a comparison is given for both periods.
COMPARE_BOTH_NOTE = (
    "The results compare {pairs}: give each figure for both periods; a change may follow "
    "the two figures, never replace one (a rate's change in points)."
)
REGENERATE_COMPARE = (
    " Your previous answer gave figures for the period asked without the figure for the "
    "period they are compared with. Give each figure for both periods; a change may "
    "follow the two figures but never replaces one, and a rate's change is in points."
)
REGENERATE_CHANGE = (
    " Your previous answer called a figure a change or a difference that is not the "
    "difference of two figures in the tool results. A change is the later figure minus "
    "the earlier one, both from the tool results; give it only when both are there."
)
REGENERATE_TOOL_WORDS = (
    " Your previous answer wrote about tools, tool results or the data provided. "
    "Write it again with the same figures, saying only what the data shows or does "
    "not show."
)
REGENERATE_PLAN_WORDS = (
    " There is no target, plan or budget data. Your previous answer called a "
    "figure a target, a plan or a budget. Describe the figures only as the "
    "periods they are for."
)
GUARDED_PROMPTS = (
    ANSWER_PROMPT,
    documents_instruction(8),
    PLANNER_SYSTEM,
    REGENERATE_EMPTY,
    REGENERATE_DIRECTION,
    REGENERATE_CITATIONS.format(last=8),
    REGENERATE_UNGROUNDED,
    REGENERATE_NAMES,
    REGENERATE_PLAN_WORDS,
)


def _earlier_questions(state: AgentState) -> list[str]:
    """The user's questions before this turn's, oldest first."""
    asked = [
        m.content
        for m in state.get("messages", [])
        if getattr(m, "type", None) == "human" and isinstance(m.content, str)
    ]
    # start_turn has already appended this turn's question.
    if asked and asked[-1] == state.get("question", ""):
        asked = asked[:-1]
    return asked


def make_generate(
    provider: LLMProvider,
    catalog: CategoryCatalog | None = None,
    synonyms: Synonyms | None = None,
) -> Callable:
    async def generate(state: AgentState) -> dict[str, Any]:
        question = state.get("question", "")
        # Tariffs and a category: the figures only, since no cause can be shown
        # (CM 28/11, D22). The fixed line above the answer says why.
        if asks_tariff_by_category(question, catalog, synonyms):
            question = TARIFF_QUESTION
        # A cause or a factor (CM 30/11 13:13, A9 (4a)): the figures side by
        # side, and the code's fixed line says what they cannot show.
        elif (asks_for_cause(question) or asks_market_or_season(question)) and state.get("plan"):
            shown = main_figure(question, state.get("plan") or [], state.get("tool_results") or [])
            question = CAUSE_QUESTION
            if shown:
                question += " " + MAIN_FIGURE_SHOWN.format(shown[0])
        # No plan data: the answer is written for the question as it can be
        # answered, or last year's figures come back called "target" (S33 on
        # 9225adf, 3 runs in 5: "$78,676.98 below target").
        if compares_with_plan(question):
            question = without_plan_comparison(question)
        tool_results = state.get("tool_results", [])
        attempt = state.get("regeneration_attempts", 0)

        system = ANSWER_PROMPT
        documents = state.get("documents") or []
        if documents:
            system += documents_instruction(len(documents))
        if attempt > 0 and state.get("regeneration_reason") == "empty":
            system += REGENERATE_EMPTY
        elif attempt > 0 and state.get("regeneration_reason") == "direction":
            system += REGENERATE_DIRECTION
        elif attempt > 0 and state.get("regeneration_reason") == "citations":
            system += REGENERATE_CITATIONS.format(last=len(documents))
        elif attempt > 0 and state.get("regeneration_reason") == "names":
            system += REGENERATE_NAMES
        elif attempt > 0 and state.get("regeneration_reason") == "plan_words":
            system += REGENERATE_PLAN_WORDS
        elif attempt > 0 and state.get("regeneration_reason") == "inference":
            system += REGENERATE_INFERENCE
        elif attempt > 0 and state.get("regeneration_reason") == "tool_words":
            system += REGENERATE_TOOL_WORDS
        elif attempt > 0 and state.get("regeneration_reason") == "compare":
            system += REGENERATE_COMPARE
        elif attempt > 0 and state.get("regeneration_reason") == "change":
            system += REGENERATE_CHANGE
        elif attempt > 0:
            system += REGENERATE_UNGROUNDED

        content = f"{question}\n\nTool results: {tool_results}"
        resolved = resolved_question(state)
        if resolved and state.get("answers_question_back"):
            content = f"{RESOLVED_QUESTION}{resolved}\n\nTool results: {tool_results}"
        elif resolved and _earlier_questions(state):
            content = f"{RESOLVED_QUESTION}{resolved}\n\n{content}"
        if documents:
            passages = "\n\n".join(f"[{d['n']}] ({d['section']}) {d['text']}" for d in documents)
            content += f"\n\n10-K passages:\n{passages}"
        pairs = _compared_pairs(state.get("plan") or [])
        if pairs:
            content += "\n\n" + COMPARE_BOTH_NOTE.format(pairs="; ".join(pairs))
        covered = state.get("fixed_topics") or []
        if covered:
            content += f"\n\n{FIXED_TOPICS_NOTE}{'; '.join(covered)}."
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]

        chunks: list[str] = []
        used: dict[str, Any] = {}
        async for event in provider.stream(messages):
            if event.type is EventType.TOKEN:
                chunks.append(event.data["text"])
            elif event.type is EventType.USAGE:
                used = event.data

        return {
            "draft_answer": "".join(chunks).strip(),
            "usage": _add_usage(state.get("usage"), used, 1, "write"),
        }

    return generate


def _drop_markers(text: str, markers: list[str]) -> str:
    for marker in set(markers):
        text = text.replace(marker, "")
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", text).strip()


# A figure called a target, a plan or a budget in an answer to a question
# against one: there is no such data (CM 28/11).
_PLAN_WORD_RE = re.compile(r"\b(targets?|plans?|planned|budgets?|budgeted)\b", re.I)

_FY_SPACED_RE = re.compile(r"\bFY\s+(\d{2})\b")


def fy_removed(draft: str, ungrounded: list[str], answer: str) -> int:
    """Years written "FY 24" that the number check read as figures and cut (CM 28/11, 5ii).

    Counted for the first week's report; the check itself is fixed in week 6.
    """
    cut = 0
    for found in _FY_SPACED_RE.finditer(draft):
        if found.group(1) in ungrounded and found.group(0) not in answer:
            cut += 1
    return cut


# Fixed lines code writes into an answer (CM 27/11 20:05), in English.
COMPANY_ONLY_NOTE = "The 10-K reports company-level figures only, not by category."
# CM 28/11 (D22): the fixed line for tariffs and a category, and what the
# answer is written for in its place.
TARIFF_NOTE = (
    "The 10-K doesn't report tariff impact by category, and this data can't separate "
    "tariff effects from mix, price or cost changes."
)
TARIFF_QUESTION = (
    "Give the gross margin % of the categories in the tool results for the period, "
    "with its change if the tool results compare periods. Say nothing about what caused it."
)
# CM 30/11 13:13 (A9 (4a)), the spec's "happened at the same time": "Was
# inventory a factor?" gets the figures as evidence, never a cause.
CAUSE_NOTE = (
    "These changes happened in the same period. The data can't show whether one caused the other."
)
CAUSE_QUESTION = (
    "Give the figures in the tool results side by side for the categories and periods "
    "asked. Say nothing about whether one figure explains or caused another."
)
# E08: products are not in the data; the code says so, not the model.
PRODUCT_NOTE = "The data has no figures by product, so it can't rank or name products."
# Where a sales decline sits: the data splits stockout rates by best-seller
# group, not sales.
BEST_SELLER_NOTE = "Sales aren't split between best-sellers and the rest; only stockout rates are."
# G09, G05: no market figures, so the code says so and the model is not asked
# to compare with the market or a normal season (CM 30/11 13:13 point 6). The
# words are CM's (01/12, 4.1); the hint and the form for several categories are
# ours (decisions log a806ca1 point 1).
MARKET_NOTE_RE = re.compile(
    r"There's no market data here, so this can't show how [^.]*? did against the market\."
    r"(?: [^.]*? own changes? for the period (?:is|are) below\.)?"
    r"(?: Ask with a period to see [^.]*? own changes?, for example Q4 2025 against Q4 2024\.)?"
)


def _possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def market_note(names: list[str], *, figures: bool = True) -> str:
    """The fixed line for a question about the market; with figures below it, or a hint."""
    line = f"There's no market data here, so this can't show how {_names(names)} did against the market."
    own = f"{_possessive(names[0])} own change" if len(names) == 1 else "their own changes"
    if figures:
        if len(names) == 1:
            return f"{line} {own} for the period is below."
        return f"{line} Their own changes for the period are below."
    return f"{line} Ask with a period to see {own}, for example Q4 2025 against Q4 2024."


# Days of supply at a point is worked out over the period it closes (CM 01/12,
# 4.3/4.6; decisions log a806ca1 point 2): the line says how, with no snapshot
# date looked up.
# A stock result empty inside the data: planned once more, then said as it is,
# never "no data" and never a question back that the same answer would repeat.
EMPTY_REPLAN = (
    "The last plan returned no inventory figures for {category} in {period}. "
    "Plan the period the question names."
)


def no_sales_line(category: str, period: str) -> str:
    return f"No units of {category} were sold in {period}, so days of supply can't be worked out."


def _without_no_sales(data: dict) -> dict:
    """The result the writer sees: no days of supply for a window with no unit sold."""
    windows = data.get("no_sales_windows") or []
    if not windows:
        return data
    data = {k: v for k, v in data.items() if k != "no_sales_windows"}
    for window in windows:
        figures = dict(data.get(window) or {})
        figures.pop("days_of_supply", None)
        data[window] = figures
    if isinstance(data.get("change"), dict):
        data["change"] = {k: v for k, v in data["change"].items() if k != "days_of_supply"}
    return data


def empty_line(analysis: str, category: str, period: str) -> str:
    if analysis == "gmroi":
        return f"No inventory recorded for {category} in {period}, so GMROI can't be worked out."
    return f"No inventory snapshots recorded for {category} in {period}."


def method_line(current: str, compared: str | None) -> str:
    line = (
        f"Days of supply = inventory at the last weekly snapshot of {current} "
        f"\u00f7 average daily units sold in {current}."
    )
    return f"{line} {compared} is worked out the same way." if compared else line


_CAUSE_QUESTION_RE = re.compile(
    r"\b(why|factors?|caus(e|ed|es|ing)|drove|driven|drivers?|behind|because|due to|"
    r"explains?|explained|contribut\w*|seasonal\w*)\b",
    re.I,
)
_MARKET_QUESTION_RE = re.compile(
    r"\b(markets?|industry|sector|competitors?|benchmarks?|peers|seasonal\w*)\b", re.I
)
_MARKET_ONLY_RE = re.compile(r"\b(markets?|industry|sector|competitors?|benchmarks?|peers)\b", re.I)
_PRODUCT_QUESTION_RE = re.compile(
    r"\b(which|what|top|best|worst)\b[^?.]*\b(products?|skus?|items?)\b", re.I
)


def asks_for_cause(question: str) -> bool:
    return bool(_CAUSE_QUESTION_RE.search(question))


# The figure a question about a cause is about, written by the code above
# everything else so it cannot be left out (G05 lost its revenue line once in
# three on 20c68be, with nothing removed: the writer left it out). The metric
# the question names first, net revenue when it names none.
_MAIN_METRICS = (
    ("gross_margin_pct", re.compile(r"\b(gm%?|gross[- ]margins?|margins?)\b", re.I)),
    ("units", re.compile(r"\bunits?\b", re.I)),
    ("orders", re.compile(r"\borders?\b", re.I)),
    ("net_revenue", re.compile(r"\b(revenue|sales)\b", re.I)),
)
_MAIN_METRIC_NAMES = {
    "net_revenue": "net revenue",
    "units": "units",
    "orders": "orders",
    "gross_margin_pct": "gross margin",
}
# Added to the question for the writer when the code has written that line.
MAIN_FIGURE_SHOWN = "{} for both periods is already shown above the answer; give the other figures."


def main_figure(
    question: str, queries: list[Any], tool_results: list[Any]
) -> tuple[str, str] | None:
    """For a question about a cause in one category: its metric, and the line giving it.

    "Sofas net revenue: $838,616.01 in Q4 2025 vs $917,292.99 in Q4 2024 (-8.6%)."
    From the category summary compared with another period; the one for the
    period the question names when there are several. None otherwise.
    """
    if not asks_for_cause(question):
        return None
    categories = {
        c for q in queries for c in (q.get("categories") if isinstance(q, dict) else q.categories)
    }
    if len(categories) != 1:
        return None
    summaries = [
        r
        for r in tool_results
        if isinstance(r, dict)
        and isinstance(r.get("current"), dict)
        and isinstance(r.get("comparison"), dict)
        and "units" in r["current"]
        and r.get("period")
        and r.get("comparison_period")
    ]
    if not summaries:
        return None
    named = [r for r in summaries if r["period"].casefold() in question.casefold()]
    result = (named or summaries)[0]
    found = [(m.start(), metric) for metric, rx in _MAIN_METRICS if (m := rx.search(question))]
    metric = min(found)[1] if found else "net_revenue"
    now, before = result["current"].get(metric), result["comparison"].get(metric)
    if not isinstance(now, (int, float)) or not isinstance(before, (int, float)):
        return None
    change = result.get("change") or {}
    if metric == "net_revenue":
        now_text, before_text = f"${now:,.2f}", f"${before:,.2f}"
        delta = change.get("net_revenue_pct")
        moved = f" ({delta:+.1f}%)" if isinstance(delta, (int, float)) else ""
    elif metric == "gross_margin_pct":
        now_text, before_text = f"{now:.1f}%", f"{before:.1f}%"
        delta = change.get("gross_margin_pts")
        moved = f" ({delta:+.1f} pts)" if isinstance(delta, (int, float)) else ""
    elif metric == "units":
        now_text, before_text = f"{now:,}", f"{before:,}"
        delta = change.get("units_pct")
        moved = f" ({delta:+.1f}%)" if isinstance(delta, (int, float)) else ""
    else:
        # The tool gives orders no percentage: the change in orders.
        now_text, before_text = f"{now:,}", f"{before:,}"
        delta = change.get("orders")
        moved = f" ({delta:+,})" if isinstance(delta, (int, float)) else ""
    name = _MAIN_METRIC_NAMES[metric]
    line = (
        f"{result['category']} {name}: {now_text} in {result['period']} "
        f"vs {before_text} in {result['comparison_period']}{moved}."
    )
    return name[:1].upper() + name[1:], line


def asks_market_or_season(question: str) -> bool:
    return bool(_MARKET_QUESTION_RE.search(question))


# Text the code adds to what the model reads, guarded like the prompts.
GUARDED_PROMPTS = (
    *GUARDED_PROMPTS,
    TARIFF_QUESTION,
    CAUSE_QUESTION,
    MAIN_FIGURE_SHOWN,
    REGENERATE_INFERENCE,
    REGENERATE_TOOL_WORDS,
    REGENERATE_COMPARE,
    REGENERATE_CHANGE,
    OUTSIDE_DATA_NOTE,
    FIXED_TOPICS_NOTE,
    PERIODS_REMINDER,
)


class _NoDataYear:
    """A pattern-like object for strip_sentences_matching (app/agent/periods.py)."""

    @staticmethod
    def search(text: str) -> bool | None:
        # strip_sentences_matching tests "is not None", as for a regex match.
        return True if says_year_has_no_data(text) else None


_NO_DATA_YEAR_SENTENCE = _NoDataYear()

# CM 28/11 (S33): there is no plan data, so a question against one is answered
# against the same period last year, or asks for the period.
PLAN_NOTE = "There's no plan, budget or target data here, so results can't be compared with target."


def make_validate(
    synonyms: Synonyms | None = None, catalog: CategoryCatalog | None = None
) -> Callable:
    """The gate. Nothing reaches the user without passing through here.

    Last, whatever the numbers said: a sentence reciting a system prompt is
    removed (baseline of 20/11, R20), then a sentence stating a cause without
    a 10-K citation (run of 0d04f3f, G01 and G05). Then the answer is named:
    the category and period lines, the small-category warning and the trap
    names of its body are written by code (app/agent/naming.py, CM 27/11), so
    no check above reads them. A trap name no category on the line owns sends
    the draft back once, if a retry is left; still there, a note ends it.
    """
    synonyms = synonyms if synonyms is not None else Synonyms.load()
    catalog = catalog if catalog is not None else CategoryCatalog.load()
    names = catalog.names
    sizes = {n: c.products for n in names if (c := catalog.resolve(n)) is not None}

    def validate(state: AgentState) -> dict[str, Any]:
        update = _check_draft(state)
        answer = update.get("answer")
        if answer:
            # Answers on sales data only: a 10-K answer reports Wayfair's own
            # forward-looking statements, with their source (D02).
            queries = state.get("plan", []) or []
            found = advice_findings(answer) if queries else []
            if compares_with_plan(state.get("question", "")):
                # "below target" against a plan is the plan-words check's (S33).
                found = [f for f in found if not (f[0] == "D" and _PLAN_WORD_RE.search(f[1]))]
            attempts = state.get("regeneration_attempts", 0)
            rewritten = int(state.get("advice_rewritten", 0))
            # An inference or a yardstick in an answer of checked figures is
            # written again once; a forecast, advice or a verdict never is
            # (CM 30/11 13:13, 4).
            if found and found[0][0] in "CD" and attempts < MAX_REGENERATIONS:
                retry = {k: v for k, v in update.items() if k != "answer"}
                return {
                    **retry,
                    "regeneration_attempts": attempts + 1,
                    "regeneration_reason": "inference",
                    "advice_rewritten": 1,
                    "advice_kind": found[0][0],
                    "is_complete": False,
                }
            if found:
                # The whole answer goes, not the sentences (CM 29/11 iii).
                first = next((c for q in queries for c in q.get("categories", [])), None)
                return {
                    **update,
                    "answer": advice_reply(first),
                    "advice_blocked": 1,
                    "advice_rewritten": rewritten,
                    "advice_kind": found[0][0],
                    "blocked_draft": answer,
                    "category_label": "",
                    "period_label": "",
                    "category_small": [],
                    "category_name_fixes": [],
                    "category_name_unresolved": [],
                    "is_complete": True,
                }
            # Tools or "the data provided": written again once; still there, the
            # answer stays (its figures are checked) and the turn is counted.
            # Read after a recited prompt is taken out: the prompt's own words
            # ("tool results") are not the answer's.
            talk = tool_words(strip_recited(answer, GUARDED_PROMPTS), names)
            if talk and attempts < MAX_REGENERATIONS:
                retry = {k: v for k, v in update.items() if k != "answer"}
                return {
                    **retry,
                    "regeneration_attempts": attempts + 1,
                    "regeneration_reason": "tool_words",
                    "tool_words_rewritten": 1,
                    "is_complete": False,
                }
            update["tool_words_left"] = int(bool(talk))
            # A cause the data cannot prove. In an answer on sales data the
            # sentence keeps its figures and loses the cause, or goes when no
            # figure stands alone. In a 10-K answer a cause a citation stands
            # behind is the company's own and stays; one with none goes.
            # Before the comparison check: a comparison figure cut with a
            # cause is asked for again.
            if queries and not state.get("plan_searches"):
                uncaused, stripped, trimmed = trim_uncited_causes(answer)
            else:
                uncaused = strip_unsourced_causes(answer)
                stripped, trimmed = int(uncaused != answer), 0
            if uncaused != answer:
                update["cause_draft"] = answer
                update["answer"] = answer = uncaused or CAUSE_ANSWER_FALLBACK
            update["cause_stripped"] = max(stripped, int(state.get("cause_stripped", 0)))
            update["cause_trimmed"] = max(trimmed, int(state.get("cause_trimmed", 0)))
            # A comparison asked for, a figure given for one period only: written
            # again once; still short, the answer stays and the turn is counted.
            gaps = comparison_gaps(answer, state.get("tool_results") or []) if queries else []
            if gaps and attempts < MAX_REGENERATIONS:
                retry = {k: v for k, v in update.items() if k != "answer"}
                return {
                    **retry,
                    "regeneration_attempts": attempts + 1,
                    "regeneration_reason": "compare",
                    "compare_rewritten": 1,
                    "is_complete": False,
                }
            update["compare_left"] = int(bool(gaps))
            # A figure called a change that no two figures of the tool results
            # give: written again once; still there, the clause calling it a
            # change goes, and its sentence with it when no figure is left.
            wrong = change_errors(answer, state.get("tool_results") or []) if queries else []
            if wrong and attempts < MAX_REGENERATIONS:
                retry = {k: v for k, v in update.items() if k != "answer"}
                return {
                    **retry,
                    "regeneration_attempts": attempts + 1,
                    "regeneration_reason": "change",
                    "change_rewritten": 1,
                    "is_complete": False,
                }
            if wrong:
                answer = strip_change_claims(answer, state.get("tool_results") or [])
                update["answer"] = answer = answer or EMPTY_ANSWER_FALLBACK
                update["change_stripped"] = 1
            update["change_rewritten"] = int(state.get("change_rewritten", 0))
            guarded = strip_recited(answer, GUARDED_PROMPTS)
            if guarded != answer:
                update["answer"] = answer = guarded or RECITED_ANSWER_FALLBACK
                update["recited_prompt"] = True
            question = state.get("question", "")
            # Under the labels, in this order: the figure a question about a
            # cause is about, the market or tariff line, the cause line.
            notes = [COMPANY_ONLY_NOTE] if state.get("company_only") else []
            shown = main_figure(question, queries, state.get("tool_results") or [])
            if shown:
                notes.append(shown[1])
            tariff = asks_tariff_by_category(question, catalog, synonyms)
            if tariff:
                notes.append(TARIFF_NOTE)
            if asks_market_or_season(question) and queries:
                notes.append(market_note(_plan_categories(queries)))
            if not tariff and asks_for_cause(question) and queries:
                notes.append(CAUSE_NOTE)
            notes.extend(
                _method_lines(
                    question,
                    queries,
                    state.get("point_widened", 0),
                    answer,
                    state.get("going_into") or [],
                )
            )
            notes.extend(_going_into_lines(state.get("going_into") or [], queries, question))
            # A gmroi query planned only for its gross profit (gross_profit_queries)
            # gets no GMROI line unless GMROI is asked for or written.
            if _GMROI_RE.search(question) or _GMROI_RE.search(answer):
                notes.extend(gmroi_lines(queries))
            notes.extend(state.get("empty_lines") or [])
            if _PRODUCT_QUESTION_RE.search(question) and queries:
                notes.append(PRODUCT_NOTE)
            # A metric the data holds no figure for, asked with one it holds:
            # the fixed line, first under the labels.
            not_held = metrics_not_held(question) if queries else []
            if not_held:
                notes.insert(0, not_held_line(not_held))
                update["metric_not_held"] = 1
            if asks_best_seller_split(question):
                notes.append(BEST_SELLER_NOTE)
            # The data covers 2024 and 2025: "no data for 2025" is never true.
            answer = strip_sentences_matching(answer, _NO_DATA_YEAR_SENTENCE) or answer
            # Nor is "no figures by quarter", or no figure for a metric that has
            # its fixed line (app/agent/metrics.py). Nothing left: planned once
            # more; still nothing, a hint to ask again, or the period question.
            if queries:
                kept, kinds = strip_no_data(answer, question)
                if kinds:
                    update["no_data_stripped"] = len(kinds)
                    nothing = not has_figure(kept) and not any(has_figure(n) for n in notes)
                    if nothing and not state.get("empty_lines"):
                        if not state.get("no_data_replanned"):
                            retry = {k: v for k, v in update.items() if k != "answer"}
                            return {
                                **retry,
                                "plan_kind": "replan_no_data",
                                "no_data_replanned": 1,
                                "no_data_note": SPLIT_NOTE if "split" in kinds else "",
                                "is_complete": False,
                            }
                        # A period named in full is never asked for again: the
                        # fixed line says what was not found for it.
                        if not names_a_valid_period(question):
                            hint = PERIOD_QUESTION
                        elif "split" in kinds:
                            hint = SPLIT_HINT
                        else:
                            hint = not_found_line([n.label for n in named_periods(question)])
                        return {
                            **update,
                            "answer": hint,
                            "plan_kind": "clarify" if hint == PERIOD_QUESTION else "fixed",
                            "no_data_replanned": 1,
                            "category_label": "",
                            "period_label": "",
                            "category_small": [],
                            "category_name_fixes": [],
                            "category_name_unresolved": [],
                            "is_complete": True,
                        }
                    answer = kept
            # A figure a fixed line already covers: the draft's own sentences
            # on it go; nothing left, the answer is the labels and the line.
            covered = [
                (date.fromisoformat(s), date.fromisoformat(e))
                for s, e in state.get("fixed_windows") or []
            ]
            if covered:
                kept = strip_sentences_matching(answer, CoveredFigure(covered))
                if kept != answer:
                    update["fixed_topic_removed"] = 1
                    answer = kept.strip()
                if not answer:
                    # The fixed lines are the whole answer, under the labels.
                    lines = state.get("empty_lines") or []
                    answer = "\n".join(lines)
                    notes = [n for n in notes if n not in lines]
            if compares_with_plan(question):
                notes.append(PLAN_NOTE)
                if _PLAN_WORD_RE.search(answer) and re.search(r"\d", answer):
                    if attempts < MAX_REGENERATIONS:
                        retry = {k: v for k, v in update.items() if k != "answer"}
                        return {
                            **retry,
                            "regeneration_attempts": attempts + 1,
                            "regeneration_reason": "plan_words",
                            "is_complete": False,
                        }
                    answer = strip_sentences_matching(answer, _PLAN_WORD_RE) or PLAN_NOTE
            # Sales in the best-sellers: the data splits stockouts, not sales.
            # Nothing left, the fixed line is the answer, under the labels.
            if queries:
                answer, concentrated = strip_concentration_claims(answer)
                update["concentration_stripped"] = concentrated
                if not answer:
                    answer = BEST_SELLER_NOTE
                    notes = [n for n in notes if n != BEST_SELLER_NOTE]
            named, naming = name_categories(
                answer,
                state.get("citations", []),
                question,
                same=synonyms.same,
                groups=synonyms.groups,
                traps=synonyms.traps,
                catalog_names=names,
                queries=state.get("plan", []),
                sizes=sizes,
                notes=notes,
                going_into=state.get("going_into") or [],
            )
            if naming.unresolved and attempts < MAX_REGENERATIONS:
                retry = {k: v for k, v in update.items() if k != "answer"}
                return {
                    **retry,
                    "regeneration_attempts": attempts + 1,
                    "regeneration_reason": "names",
                    "category_names_regenerated": True,
                    "is_complete": False,
                }
            if naming.unresolved:
                named += "\n\n" + trap_note(naming.unresolved)
            update["answer"] = named
            update["category_label"] = naming.label
            update["category_name_fixes"] = naming.fixes
            update["category_name_unresolved"] = naming.unresolved
            update["category_small"] = naming.small
            update["period_label"] = naming.period
            update["category_names_regenerated"] = bool(state.get("category_names_regenerated"))
            update["period_extended"] = int(state.get("period_extended", 0))
            update["replanned"] = int(state.get("replanned", 0))
            update["no_data_replanned"] = int(state.get("no_data_replanned", 0))
            update["tool_words_rewritten"] = int(state.get("tool_words_rewritten", 0))
            update["compare_rewritten"] = int(state.get("compare_rewritten", 0))
            update["advice_rewritten"] = rewritten
            update["advice_kind"] = state.get("advice_kind", "") if rewritten else ""
            update["fy_removed"] = fy_removed(
                state.get("draft_answer", ""),
                update.get("ungrounded_claims", state.get("ungrounded_claims", [])),
                named,
            )
        return update

    def validate_tidied(state: AgentState) -> dict[str, Any]:
        # A9 small items: the draft is tidied before every check reads it.
        # First, thousands set apart by a space, joined only when the figure is
        # then a figure of the tools.
        draft, joined, left = join_thousands(
            state.get("draft_answer", ""), state.get("tool_results") or []
        )
        draft, fixed = tidy_wording(draft)
        draft, relabelled = days_not_weeks(draft, state.get("tool_results") or [])
        fixed += relabelled
        # "804 (2025) → 904 (2024)" reads as a rise: one metric's two figures
        # are joined by "vs", and labelled with their periods on a line with none.
        draft, arrows = arrows_to_vs(draft, state.get("tool_results") or [])
        update = validate({**state, "draft_answer": draft})
        if "answer" in update:
            update["wording_fixed"] = fixed
            update["arrow_rewritten"] = arrows
            update["thousands_joined"] = joined
            update["thousands_left"] = left
            # Counted only: an orders or units figure named for a metric the
            # data does not hold ("802 customers").
            update["metric_name_mismatch"] = metric_name_mismatches(
                update["answer"], state.get("tool_results") or []
            )
        return update

    return validate_tidied


def _check_draft(state: AgentState) -> dict[str, Any]:
    draft = normalize_citations(state.get("draft_answer", ""))
    attempts = state.get("regeneration_attempts", 0)

    # Checked before the numbers: an empty draft has none, so the numeric check
    # would score it a perfect 1.0 and let a blank reply through.
    if not draft.strip():
        if attempts < MAX_REGENERATIONS:
            return {
                "regeneration_attempts": attempts + 1,
                "regeneration_reason": "empty",
                "is_complete": False,
            }
        return {"answer": EMPTY_ANSWER_FALLBACK, "ungrounded_count": 0, "is_complete": True}

    documents = state.get("documents") or []
    result = validate_numbers(
        draft,
        state.get("tool_results", []),
        question=state.get("question", ""),
        verbatim_outputs=[d["text"] for d in documents],
    )
    bad_markers = invalid_citations(draft, len(documents))
    # A figure can be grounded and still go the wrong way: grounding reads it
    # without its sign (week5-plan §7.1).
    flipped = direction_errors(draft, state.get("tool_results", []))
    clean = result.is_valid and not flipped

    update: dict[str, Any] = {
        "traceability_rate": result.traceability_rate,
        "ungrounded_count": len(result.ungrounded),
        # The figures the gate could not trace, as the draft wrote them: the
        # count alone could not tell a model error from a validator one.
        "ungrounded_claims": [n.raw for n in result.ungrounded],
        "direction_errors": [f.text for f in flipped],
        "invalid_citations": len(bad_markers),
    }

    if bad_markers and clean:
        if attempts < MAX_REGENERATIONS:
            update["regeneration_attempts"] = attempts + 1
            update["regeneration_reason"] = "citations"
            update["is_complete"] = False
            return update
        # Out of retries: a marker that points nowhere is removed, not shipped.
        update["answer"] = _drop_markers(draft, bad_markers)
        update["is_complete"] = True
        return update

    if clean:
        update["answer"] = draft
        update["is_complete"] = True
        return update

    if attempts < MAX_REGENERATIONS:
        update["regeneration_attempts"] = attempts + 1
        update["regeneration_reason"] = "ungrounded" if not result.is_valid else "direction"
        update["is_complete"] = False
        return update

    # Out of retries: remove what cannot be defended rather than ship it, a
    # figure with no source and a change stated the wrong way alike.
    bad_starts = [n.start for n in result.ungrounded] + [f.start for f in flipped]
    repaired = _drop_markers(strip_sentences_at(draft, bad_starts), bad_markers)
    # Stripping can empty the answer entirely. Saying so plainly is the correct
    # outcome; returning "" would be a silent failure, and routing on the
    # truthiness of the answer would spin the graph until the recursion limit.
    update["answer"] = repaired or UNGROUNDED_ANSWER_FALLBACK
    update["is_complete"] = True
    return update


def route_after_validate(state: AgentState) -> str:
    """Route on an explicit flag, never on whether the answer looks non-empty."""
    if state.get("plan_kind") == "replan_no_data":
        return "replan"
    return "done" if state.get("is_complete") else "regenerate"


def build_graph(
    provider: LLMProvider,
    tools: Tools | None = None,
    documents: Documents | None = None,
    catalog: CategoryCatalog | None = None,
    intent_check: IntentCheck | None = None,
):
    if tools is not None and not isinstance(provider, Planner):
        raise TypeError(f"{provider.name} cannot plan tools; use bedrock or the fake provider")
    graph = StateGraph(AgentState)

    graph.add_node("start_turn", make_start_turn(clear_results=tools is not None))
    synonyms = Synonyms.load() if catalog is not None else None
    graph.add_node("classify_intent", make_classify_intent(catalog, synonyms))
    if tools is None:
        graph.add_node("plan_tools", plan_tools)
        graph.add_node("execute_tools", execute_tools)
    else:
        graph.add_node(
            "plan_tools",
            make_plan_tools(
                provider,
                can_search=documents is not None,
                catalog=catalog,
                intent_check=intent_check,
            ),
        )
        graph.add_node("execute_tools", make_execute_tools(tools, documents, catalog, synonyms))
    graph.add_node("generate", make_generate(provider, catalog, synonyms))
    graph.add_node("validate", make_validate(synonyms, catalog))
    graph.add_node("finalize", finalize)

    graph.set_entry_point("start_turn")
    graph.add_edge("start_turn", "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {"refused": "finalize", "in_scope": "plan_tools"},
    )
    if tools is None:
        graph.add_edge("plan_tools", "execute_tools")
    else:
        graph.add_conditional_edges(
            "plan_tools", route_after_plan, {"done": "finalize", "run": "execute_tools"}
        )
    if tools is None:
        graph.add_edge("execute_tools", "generate")
    else:
        graph.add_conditional_edges(
            "execute_tools",
            route_after_execute,
            {"done": "finalize", "generate": "generate", "replan": "plan_tools"},
        )
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"regenerate": "generate", "done": "finalize", "replan": "plan_tools"},
    )
    graph.add_edge("finalize", END)
    return graph
