"""FastAPI entry point.

Streaming is a job-description requirement and a product one: a category
question takes seconds to answer, and a blank screen for that long reads as
broken. Intermediate events stream too, which is what the trace view renders.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import traceback
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from app.agent.graph import build_graph
from app.agent.intent import PROMPT_SHA256
from app.config import get_settings
from app.llm.providers.fake import FakeProvider
from app.sessions import DynamoDBSessions, MemorySessions

TURN_LIMIT_MESSAGE = (
    "This conversation has reached its limit of {max_turns} questions. "
    "Start a new conversation to continue."
)
# The demo's daily spend cap (week5-plan D4): a fixed reply, no model call.
# The reset in UTC and in Vietnam time, where the demo is shown.
BUDGET_MESSAGE = (
    "The demo has used today's budget for model calls. It resets at 00:00 UTC "
    "(07:00 in Vietnam); please come back after that."
)
# What a reader is told each figure or passage comes from (week5-plan §6.1):
# the badge follows each citation, since one answer can hold simulated sales
# figures and a real 10-K passage side by side.
SOURCE_NAMES = {
    "query_sales": "Simulated sales data",
    "search_documents": "Wayfair Form 10-K",
}


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Also the key of the thread's checkpoints and of its session item, so it
    # is kept to what a client-generated id needs: a uuid4 fits.
    thread_id: str | None = Field(
        default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$"
    )


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }
        # The intent check's counts as a field of their own, which a CloudWatch
        # metric filter reads ({ $.intent.error = 1 }); inside "msg" they are
        # text it cannot.
        intent = getattr(record, "intent", None)
        if intent is not None:
            line["intent"] = intent
        error = getattr(record, "error", None)
        if error is not None:
            line["error"] = error
        return json.dumps(line)


def _configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def build_tools(settings):
    """Athena tools for the planner, or None.

    Only with Bedrock: the fake and local providers answer without data, and
    the public URL stays on the fake provider (ADR 0011).
    """
    if settings.llm_provider != "bedrock":
        return None
    from app.tools.query_sales import SalesTools

    return SalesTools.from_settings(settings)


def build_documents(settings):
    """10-K search for the planner, or None.

    Only with Bedrock and a vector bucket: without one the graph answers a
    plan that needs the 10-K by saying it cannot search it here.
    """
    if settings.llm_provider != "bedrock" or not settings.vector_bucket:
        return None
    from app.tools.documents import DocumentSearch

    return DocumentSearch.from_settings(settings)


def build_agent(settings, provider):
    """The graph, with the Athena tools and the 10-K search when this setup has them."""
    tools = build_tools(settings)
    documents = build_documents(settings) if tools is not None else None
    # The planner's tools carry the category allow-list; the intent step uses
    # the same one to keep questions that name a category in scope.
    catalog = getattr(tools, "catalog", None)
    intent_check = None
    if tools is not None and settings.intent_check:
        from app.agent.intent import IntentCheck

        intent_check = IntentCheck.from_settings(settings)
    return build_graph(provider, tools, documents, catalog, intent_check)


def build_checkpointer(settings, session=None):
    """Where a thread's state lives between turns (ADR 0006).

    "memory": this process only - tests, CI, quick local runs. "dynamodb": the
    table Terraform creates, so a conversation survives a restart and Lambda
    handing its next turn to another instance. `session` is a boto3 session,
    for tests and scripts; None means the default credentials.
    """
    if settings.state_backend == "memory":
        return InMemorySaver()
    from botocore.config import Config
    from langgraph_checkpoint_aws.checkpoint.dynamodb import DynamoDBSaver

    return DynamoDBSaver(
        table_name=settings.checkpoint_table,
        session=session,
        region_name=settings.aws_region,
        # The library keeps its own retries (adaptive, for throttling); these
        # only stop a stuck connection from using up a Lambda's 120 s.
        boto_config=Config(connect_timeout=2, read_timeout=5),
        # Without ttl_seconds the saver writes no `ttl` attribute at all, and
        # the table's TTL setting has nothing to act on (D5).
        ttl_seconds=settings.state_ttl_seconds,
        # Two turns of one thread can reach two instances (D5).
        consistent_read=True,
    )


def build_sessions(settings):
    """The turn cap and token counters, on the same backend as the checkpoints."""
    if settings.state_backend == "memory":
        return MemorySessions(settings.max_turns_per_session, settings.state_ttl_seconds)
    return DynamoDBSessions.from_settings(settings)


def build_provider(settings):
    """Resolve the provider from configuration.

    `fake` is the default while the Bedrock account is blocked. Bedrock and the
    OpenAI-compatible local servers slot in behind the same protocol.
    """
    if settings.llm_provider == "fake":
        return FakeProvider()

    if settings.llm_provider == "openai_compat":
        from app.llm.providers.openai_compat import OpenAICompatProvider

        if not settings.llm_base_url:
            raise ValueError(
                "llm_base_url is required for openai_compat "
                "(LM Studio: http://localhost:1234/v1, Ollama: http://localhost:11434/v1)"
            )
        return OpenAICompatProvider(base_url=settings.llm_base_url, model=settings.llm_model_id)

    if settings.llm_provider == "bedrock":
        # Imported here so the fake provider, the default, never loads boto3.
        from app.llm.providers.bedrock import BedrockProvider

        return BedrockProvider.from_settings(settings)

    raise NotImplementedError(
        f"provider {settings.llm_provider!r} is not wired yet; "
        "see docs/decisions for the provider rollout order"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _configure_logging(settings.log_level)

    provider = build_provider(settings)
    # Compiled once at startup, never per request: compiling per request would
    # add latency to every call and defeat the point of a stateless process.
    app.state.settings = settings
    app.state.provider = provider
    # Changes with every process start; /ready reports it, so a check can tell
    # that a restart really happened (week3-plan §2, milestone check 4).
    app.state.instance = uuid.uuid4().hex[:8]
    app.state.sessions = build_sessions(settings)
    app.state.durability = settings.checkpoint_durability
    app.state.graph = build_agent(settings, provider).compile(
        checkpointer=build_checkpointer(settings)
    )
    logging.getLogger(__name__).info(
        f"started env={settings.environment} provider={provider.name} "
        f"state={settings.state_backend}"
    )
    if settings.daily_cost_cap_usd and settings.state_backend == "memory":
        # Counted in this process only: every new instance starts at $0.
        logging.getLogger(__name__).warning(
            "DAILY_COST_CAP_USD is set but state is in memory: the cap is per instance"
        )
    yield


app = FastAPI(title="Category Intelligence Assistant", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id
    started = time.perf_counter()

    response = await call_next(request)

    duration_ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    logging.getLogger("access").info(
        f"{request.method} {request.url.path} {response.status_code} {duration_ms:.1f}ms",
        extra={"request_id": request_id},
    )
    return response


@app.get("/health")
async def health():
    """Liveness. Answers only whether the process is up."""
    return {"status": "ok"}


@app.get("/ready")
async def ready(request: Request):
    """Readiness. Answers whether this instance can actually serve a request.

    Distinct from /health because a failed readiness check should take the
    instance out of rotation, not restart it.
    """
    provider = request.app.state.provider
    instance = getattr(request.app.state, "instance", None)
    try:
        healthy = await asyncio.wait_for(provider.health(), timeout=2.0)
    except (TimeoutError, Exception):  # noqa: B014 - any failure is not-ready
        healthy = False

    if not healthy:
        return JSONResponse(
            {"status": "not-ready", "provider": provider.name, "instance": instance}, 503
        )
    return {"status": "ready", "provider": provider.name, "instance": instance}


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def plain_values(values: list[Any]) -> list[Any]:
    """Tool outputs as JSON: a value json cannot write (a Decimal, a date) as its text,
    so a figure sent only to the eval can never stop an answer being sent."""
    return json.loads(json.dumps(values, default=str))


def citation_view(c: dict[str, Any]) -> dict[str, Any]:
    """One citation as the page shows it: what it is, and whether it is real."""
    tool = c.get("tool", "")
    view: dict[str, Any] = {
        "tool": tool,
        "source_kind": "simulated" if c.get("is_synthetic", True) else "real",
        "source_name": SOURCE_NAMES.get(tool, tool),
    }
    if tool == "search_documents":
        if c.get("fiscal_year"):
            view["source_name"] = f"Wayfair Form 10-K, FY{c['fiscal_year']}"
        view.update({k: c.get(k) for k in ("n", "section", "source_url")})
        return view
    view.update(
        {
            k: c.get(k)
            for k in ("category", "level", "analysis", "period", "comparison_period")
            if k in c
        }
    )
    view["templates"] = c.get("templates", [])
    view["query_ids"] = c.get("query_ids", [])
    if c.get("error"):
        # The Athena message stays in the logs; the page only needs to know.
        view["error"] = c["error"] if c["error"] == "unknown category" else "query failed"
    return view


def logs_naming(node: str, update: dict[str, Any] | None) -> bool:
    """Whether this node's update is an answer that gets a naming line.

    An answer is written by validate, or by execute_tools (not found). The
    period question after a replan that still misses is written by plan_tools
    itself, and is logged too: without it the log could not show that the
    period check ever stopped a plan (A7, CM 28/11 21:37).
    """
    if not update or "answer" not in update:
        return False
    if node in ("validate", "execute_tools"):
        return True
    # A request for customers' data is refused, and a metric the data does not
    # hold is answered, before any answer is written; the line is what counts
    # how often testers ask for one.
    if node == "classify_intent" and (
        update.get("customer_data_refused") or update.get("metric_not_held")
    ):
        return True
    return node == "plan_tools" and bool(
        update.get("periods_missing")
        or update.get("short_windows")
        or update.get("intent_refused")
        or update.get("intent_error")
    )


def naming_record(update: dict[str, Any], names: bool = True) -> dict[str, Any]:
    """What one answer's naming did, for counting on testers' questions (CM 27/11 18:54, item 3).

    Counts and catalog names only: never the question or the answer, which
    can hold what a tester typed (R23).
    """
    fixes = update.get("category_name_fixes", [])
    return {
        "labelled": bool(update.get("category_label")),
        "fixes_single": sum(not f.get("comparison") for f in fixes),
        "fixes_comparison": sum(bool(f.get("comparison")) for f in fixes),
        "unresolved": len(update.get("category_name_unresolved", [])),
        "regenerated": bool(update.get("category_names_regenerated")),
        "small": len(update.get("category_small", [])),
        "not_found": len(update.get("not_found", [])),
        # The names not found, for the next synonym batch (CM 28/11): a name of
        # up to three plain words, as the planner wrote it; anything else is masked.
        # With LOG_USER_TEXT=false (the public function) the count alone.
        "not_found_names": [_plain_name(n) for n in update.get("not_found", [])] if names else [],
        "period": bool(update.get("period_label")),
        "fy_removed": int(update.get("fy_removed", 0)),
        # Each query code extended to 29 February (CM 28/11: logged every time).
        "period_extended": int(update.get("period_extended", 0)),
        "periods_missing": len(update.get("periods_missing", [])),
        # The period check called the planner a second time (CM 28/11 21:37).
        "replanned": int(update.get("replanned", 0)),
        # The answer was replaced: it forecast, set a target or advised (A8).
        "advice_blocked": int(update.get("advice_blocked", 0)),
        # A9 (4): rewritten once for an inference or a yardstick; which kind.
        "advice_rewritten": int(update.get("advice_rewritten", 0)),
        "advice_kind": update.get("advice_kind", ""),
        # A9 (5): counted on every run (log 01/12 19:33).
        "point_widened": int(update.get("point_widened", 0)),
        "going_into_shifted": int(update.get("going_into_shifted", 0)),
        "compare_unified": int(update.get("compare_unified", 0)),
        "previous_plan_rerun": int(update.get("previous_plan_rerun", 0)),
        "asked_again_replanned": int(update.get("asked_again_replanned", 0)),
        "rerun_after_question_back": int(update.get("rerun_after_question_back", 0)),
        "arrow_rewritten": int(update.get("arrow_rewritten", 0)),
        "short_windows": int(update.get("short_windows", 0)),
        "empty_result": int(update.get("empty_result", 0)),
        "empty_confirmed": int(update.get("empty_confirmed", 0)),
        "no_sales_line": int(update.get("no_sales_line", 0)),
        "wording_fixed": int(update.get("wording_fixed", 0)),
        "tool_words_rewritten": int(update.get("tool_words_rewritten", 0)),
        "tool_words_left": int(update.get("tool_words_left", 0)),
        "fixed_topic_removed": int(update.get("fixed_topic_removed", 0)),
        "compare_rewritten": int(update.get("compare_rewritten", 0)),
        "compare_left": int(update.get("compare_left", 0)),
        "cause_stripped": int(update.get("cause_stripped", 0)),
        "cause_trimmed": int(update.get("cause_trimmed", 0)),
        "customer_data_refused": int(update.get("customer_data_refused", 0)),
        "concentration_stripped": int(update.get("concentration_stripped", 0)),
        "outside_window_dropped": int(update.get("outside_window_dropped", 0)),
        "outside_period_answered": int(update.get("outside_period_answered", 0)),
        "change_rewritten": int(update.get("change_rewritten", 0)),
        "change_stripped": int(update.get("change_stripped", 0)),
        "metric_not_held": int(update.get("metric_not_held", 0)),
        "period_split": int(update.get("period_split", 0)),
        "split_suggested": int(update.get("split_suggested", 0)),
        "gross_profit_added": int(update.get("gross_profit_added", 0)),
        "thousands_joined": int(update.get("thousands_joined", 0)),
        "thousands_left": int(update.get("thousands_left", 0)),
        "metric_name_mismatch": int(update.get("metric_name_mismatch", 0)),
        "no_data_stripped": int(update.get("no_data_stripped", 0)),
        "no_data_replanned": int(update.get("no_data_replanned", 0)),
        # The intent check on testers' turns: how often it runs, refuses, fails.
        "intent_checked": int(update.get("intent_checked", 0)),
        "intent_refused": int(update.get("intent_refused", 0)),
        "intent_error": int(update.get("intent_error", 0)),
        "intent_split": int(update.get("intent_split", 0)),
        "intent_type_mismatch": int(update.get("intent_type_mismatch", 0)),
    }


_PLAIN_NAME_RE = re.compile(r"[A-Za-z][A-Za-z&' -]{0,40}")


def _plain_name(name: str) -> str:
    plain = _PLAIN_NAME_RE.fullmatch(name) is not None and len(name.split()) <= 3
    return name if plain else "[masked]"


NAMING_LOG_PREFIX = "naming "
INTENT_LOG_PREFIX = "intent "


def intent_record(turn: dict[str, Any]) -> dict[str, int]:
    """The intent check on one turn, as counts."""
    return {
        key: int(turn.get(f"intent_{key}", 0))
        for key in ("checked", "refused", "error", "split", "type_mismatch")
    }


def error_place(exc: BaseException) -> str:
    """The error's type and the last line of this app it went through, nothing it says."""
    frames = traceback.extract_tb(exc.__traceback__)
    own = [f for f in frames if "/app/" in f.filename.replace("\\", "/")] or frames
    if not own:
        return type(exc).__name__
    last = own[-1]
    path = last.filename.replace("\\", "/")
    short = path[path.rfind("/app/") + 1 :] if "/app/" in path else path.rsplit("/", 1)[-1]
    return f"{type(exc).__name__} at {short}:{last.lineno} in {last.name}"


def node_outputs(
    node: str, update: dict[str, Any] | None, turn: dict[str, Any], names: bool = True
) -> tuple[dict[str, Any] | None, list[str]]:
    """The naming line (or None) and the SSE events for one node's update.

    `turn` holds every update of the turn so far, and this one is added to it:
    the counts of an answer are the turn's, so a field set while planning or
    running the queries (a window widened, no unit sold) reaches the line and
    the answer event, not only what the last node wrote.
    """
    turn.update(update or {})
    record = naming_record(turn, names) if logs_naming(node, update) else None
    return record, update_events(node, update, turn)


def update_events(node: str, update: dict | None, turn: dict | None = None) -> list[str]:
    """The SSE events for one node's state update, in the order they are sent.

    The answer event reads its counts from `turn`, the turn's updates so far
    (node_outputs), when given.

    `plan` is what the week-3 milestone is checked on: the queries this turn
    runs, with the carried-over ones listed apart (week3-plan §2).
    """
    events = [sse("node", {"node": node, "keys": sorted(update or {})})]
    if node == "start_turn":
        # Clearing the last turn's plan and answer is neither a plan nor an answer.
        return events
    if update and "plan" in update:
        events.append(
            sse(
                "plan",
                {
                    "kind": update.get("plan_kind"),
                    "queries": update["plan"],
                    "carried": update.get("plan_carried", []),
                    "searches": update.get("plan_searches", []),
                },
            )
        )
    if update and update.get("citations"):
        events.append(
            sse("citations", {"citations": [citation_view(c) for c in update["citations"]]})
        )
    if update and "documents" in update:
        # What the answer's [n] markers point to: number, section, text, source.
        # The text lets a reader - and the eval's evidence check - see what the
        # answer step read, without a second request.
        found = [c for c in update.get("citations", []) if c.get("tool") == "search_documents"]
        texts = {d["n"]: d["text"] for d in update["documents"]}
        events.append(
            sse(
                "documents",
                {
                    "passages": [
                        {
                            "n": c["n"],
                            "section": c["section"],
                            "text": texts.get(c["n"], ""),
                            "source_url": c["source_url"],
                        }
                        for c in found
                    ],
                    "trace": update.get("document_trace", []),
                },
            )
        )
    if update and "answer" in update:
        update = {**(turn or {}), **update}
        events.append(
            sse(
                "answer",
                {
                    "text": update["answer"],
                    "traceability_rate": update.get("traceability_rate"),
                    "ungrounded_count": update.get("ungrounded_count"),
                    "ungrounded_claims": update.get("ungrounded_claims", []),
                    "direction_errors": update.get("direction_errors", []),
                    "category_label": update.get("category_label", ""),
                    "category_name_fixes": update.get("category_name_fixes", []),
                    "category_name_unresolved": update.get("category_name_unresolved", []),
                    "category_small": update.get("category_small", []),
                    "period_label": update.get("period_label", ""),
                    "not_found": update.get("not_found", []),
                    "fy_removed": update.get("fy_removed", 0),
                    "advice_blocked": update.get("advice_blocked", 0),
                    "advice_rewritten": update.get("advice_rewritten", 0),
                    "advice_kind": update.get("advice_kind", ""),
                    "point_widened": update.get("point_widened", 0),
                    "going_into_shifted": update.get("going_into_shifted", 0),
                    "compare_unified": update.get("compare_unified", 0),
                    "previous_plan_rerun": update.get("previous_plan_rerun", 0),
                    "asked_again_replanned": update.get("asked_again_replanned", 0),
                    # The previous turn's queries run again after a question back
                    # with nothing left to ask; arrows between two periods' figures.
                    "rerun_after_question_back": update.get("rerun_after_question_back", 0),
                    "arrow_rewritten": update.get("arrow_rewritten", 0),
                    "short_windows": update.get("short_windows", 0),
                    "empty_result": update.get("empty_result", 0),
                    "empty_confirmed": update.get("empty_confirmed", 0),
                    "no_sales_line": update.get("no_sales_line", 0),
                    "wording_fixed": update.get("wording_fixed", 0),
                    "tool_words_rewritten": update.get("tool_words_rewritten", 0),
                    "tool_words_left": update.get("tool_words_left", 0),
                    "fixed_topic_removed": update.get("fixed_topic_removed", 0),
                    "compare_rewritten": update.get("compare_rewritten", 0),
                    "compare_left": update.get("compare_left", 0),
                    "cause_stripped": update.get("cause_stripped", 0),
                    "cause_trimmed": update.get("cause_trimmed", 0),
                    "customer_data_refused": update.get("customer_data_refused", 0),
                    "concentration_stripped": update.get("concentration_stripped", 0),
                    "outside_window_dropped": update.get("outside_window_dropped", 0),
                    "outside_period_answered": update.get("outside_period_answered", 0),
                    "change_rewritten": update.get("change_rewritten", 0),
                    "change_stripped": update.get("change_stripped", 0),
                    # What the data does not hold, said by code: the fixed line for a
                    # metric, the parts of a split period, the writer's "no data"
                    # sentences taken out, and the plan made once more after them.
                    "metric_not_held": update.get("metric_not_held", 0),
                    "period_split": update.get("period_split", 0),
                    "split_suggested": update.get("split_suggested", 0),
                    "gross_profit_added": update.get("gross_profit_added", 0),
                    "thousands_joined": update.get("thousands_joined", 0),
                    "thousands_left": update.get("thousands_left", 0),
                    "metric_name_mismatch": update.get("metric_name_mismatch", 0),
                    "no_data_stripped": update.get("no_data_stripped", 0),
                    "no_data_replanned": update.get("no_data_replanned", 0),
                    # The intent check run beside the planner: whether the turn
                    # went through it, was refused by it, or got the period
                    # question because it failed or timed out.
                    "intent_checked": update.get("intent_checked", 0),
                    "intent_refused": update.get("intent_refused", 0),
                    "intent_error": update.get("intent_error", 0),
                    # One refused and the other went on; both refused with
                    # different kinds.
                    "intent_split": update.get("intent_split", 0),
                    "intent_type_mismatch": update.get("intent_type_mismatch", 0),
                    # The two prompts this process runs, on every answer: each
                    # measurement records them, and the gate holds them to the
                    # ones measured.
                    "intent_prompts": dict(PROMPT_SHA256),
                    # Only on the function the eval reads (Terraform sets it
                    # there alone): testers never receive a replaced draft (A8)
                    # nor the draft before a cause was cut, nor the figures the
                    # answer step was given (read by the invariant checks).
                    **(
                        {
                            "blocked_draft": update.get("blocked_draft", ""),
                            "cause_draft": update.get("cause_draft", ""),
                            "tool_values": plain_values(update.get("tool_results") or []),
                        }
                        if os.environ.get("EXPOSE_BLOCKED_DRAFT") == "1"
                        else {}
                    ),
                },
            )
        )
    return events


@app.get("/spike")
async def spike(request: Request, events: int = 10, delay_ms: int = 500):
    """Transport-only streaming probe. No model, no data, no spend.

    `/chat` answers in under 100ms against the fake provider, and over that
    span a buffered stream and a streamed one are indistinguishable: a buffer
    that flushes at end-of-stream flushes immediately anyway. This endpoint
    spaces events out deliberately, so a buffer shows up as a gap instead of
    hiding in the noise.

    It exists because the hosting decision rests on one measurement, and a
    probe that cannot fail would not inform it. Disabled in production: a
    public endpoint that holds a connection open for a minute is a cheap
    denial-of-service.
    """
    if request.app.state.settings.environment == "prod":
        return JSONResponse({"detail": "not found"}, 404)

    events = max(1, min(events, 60))
    delay_ms = max(0, min(delay_ms, 2000))

    async def event_stream() -> AsyncIterator[str]:
        started = time.perf_counter()
        for i in range(events):
            yield sse(
                "tick",
                {
                    "i": i,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                    "expected_ms": i * delay_ms,
                },
            )
            await asyncio.sleep(delay_ms / 1000)
        yield sse("done", {"events": events, "delay_ms": delay_ms})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _record_usage(
    sessions, thread_id: str, usage: dict, request_id: str, day: str | None
) -> None:
    """Counting is never a reason to fail an answer that was already sent."""
    try:
        await sessions.record_usage(thread_id, usage)
        if day is not None:
            await sessions.add_daily_spend(day, float(usage.get("cost_usd", 0.0)))
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning(
            "session usage not recorded", exc_info=True, extra={"request_id": request_id}
        )


async def _over_budget(sessions, cap: float, day: str, request_id: str) -> bool:
    """Whether today's spend has reached the cap. Unknown spend counts as reached."""
    try:
        return await sessions.daily_spend(day) >= cap
    except Exception:  # noqa: BLE001 - the cap guards money: fail closed
        logging.getLogger(__name__).warning(
            "daily spend not read; the turn is refused",
            exc_info=True,
            extra={"request_id": request_id},
        )
        return True


@app.post("/chat")
async def chat(req: ChatRequest, request: Request):
    graph = request.app.state.graph
    # Absent only where a caller set up app.state by hand, without lifespan.
    sessions = getattr(request.app.state, "sessions", None)
    durability = getattr(request.app.state, "durability", "exit")
    settings = getattr(request.app.state, "settings", None)
    cap = getattr(settings, "daily_cost_cap_usd", None)
    user_text = getattr(settings, "log_user_text", True)
    # The cap is per UTC day; None when this function has no cap (eval, local).
    day = datetime.now(UTC).date().isoformat() if cap and sessions is not None else None
    thread_id = req.thread_id or str(uuid.uuid4())
    request_id = request.state.request_id

    async def event_stream() -> AsyncIterator[str]:
        # Sent before any model work so the client can render immediately and
        # the connection is proven open. This also surfaces proxy buffering at
        # once rather than after the first token.
        yield sse("start", {"thread_id": thread_id, "request_id": request_id})

        # Where a turn failed, on the public function: logged and raised after
        # the except block, when no error is being handled any more, so nothing
        # that prints the error in hand can print what it says.
        failed: str | None = None
        try:
            # Before the turn is counted against the session: a turn refused
            # for the budget spends nothing and should not use up a question.
            # Turns already running can take the spend past the cap by their
            # own cost (~$0.001 each); the next turn is refused.
            if day is not None and await _over_budget(sessions, cap, day, request_id):
                yield sse("limit", {"reason": "daily_budget", "message": BUDGET_MESSAGE})
                return
            # The thread is the session. The cap is taken before the graph runs,
            # so a turn that fails still counts: it may already have cost money.
            if sessions is not None:
                grant = await sessions.begin_turn(thread_id)
                if not grant.allowed:
                    yield sse(
                        "limit",
                        {
                            "reason": "turns",
                            "message": TURN_LIMIT_MESSAGE.format(max_turns=grant.max_turns),
                            "turns": grant.turns,
                            "max_turns": grant.max_turns,
                        },
                    )
                    return

            usage = None
            turn: dict[str, Any] = {}
            async for chunk in graph.astream(
                {"question": req.question},
                {"configurable": {"thread_id": thread_id}},
                stream_mode="updates",
                durability=durability,
            ):
                for node, update in chunk.items():
                    if update and "usage" in update:
                        usage = update["usage"]
                    record, events = node_outputs(node, update, turn, user_text)
                    if record is not None:
                        # One line per answer, read by scripts/count_naming.py.
                        logging.getLogger(__name__).info(
                            NAMING_LOG_PREFIX + json.dumps(record),
                            extra={"request_id": request_id},
                        )
                    for event in events:
                        yield event

            # One line per turn, checked or not: how often the intent check
            # runs, refuses and fails among all turns. Counts only, never the
            # question.
            counts = intent_record(turn)
            logging.getLogger(__name__).info(
                INTENT_LOG_PREFIX + json.dumps(counts),
                extra={"request_id": request_id, "intent": counts},
            )

            # Model calls, tokens and cost of this turn (D3 and the cost per
            # turn of week3-plan §7), then into the session's counters.
            if usage is not None:
                yield sse("usage", usage)
                if sessions is not None:
                    await _record_usage(sessions, thread_id, usage, request_id, day)
        except Exception as exc:  # noqa: BLE001 - surfaced as an SSE error, never a 500 mid-stream
            if user_text:
                logging.getLogger(__name__).exception(
                    "chat stream failed", extra={"request_id": request_id}
                )
                yield sse("error", {"message": "internal_error", "request_id": request_id})
                raise exc from None
            # The public function: an error's message can quote what the visitor
            # typed, so only its type and place go to the log, and the error
            # raised on to the server carries nothing else.
            failed = error_place(exc)
        finally:
            if failed is None:
                yield sse("done", {})
        if failed is not None:
            logging.getLogger(__name__).error(
                "chat stream failed", extra={"request_id": request_id, "error": failed}
            )
            yield sse("error", {"message": "internal_error", "request_id": request_id})
            yield sse("done", {})
            raise RuntimeError(f"chat stream failed: {failed}")

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # Tells nginx-style proxies not to buffer. Harmless elsewhere, and
            # the cheapest insurance against a silent streaming regression.
            "X-Accel-Buffering": "no",
        },
    )
