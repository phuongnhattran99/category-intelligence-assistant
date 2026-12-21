"""What the eval reads besides the answer: the figures the answer step was given,
the 10-K sections behind the [n] markers, and the cost of each step of a turn,
with the intent check held to a budget of its own."""

import json
from datetime import date
from decimal import Decimal

import pytest

from app.agent.graph import USAGE_STEPS, _add_usage, _empty_usage
from app.llm.provider import EventType, StreamEvent
from app.main import update_events
from eval import gate
from eval.costs import cost_metrics, intent_cost, rest_cost, with_costs
from eval.score import (
    TOOL_VALUES_LIMIT_BYTES,
    Phrases,
    Turn,
    cited_numbers,
    score_item,
    tool_values_size,
)
from tests.test_a8 import Drafts, plan, run
from tests.test_eval_gate import LIMITS, SUMMARY, with_

SOFAS = {
    "category": "Sofas",
    "period": "Q4 2025",
    "current": {"net_revenue": 838616.01},
    "comparison": {"net_revenue": 917292.99},
}


# -- usage by step ---------------------------------------------------------------


def test_each_call_counts_in_its_step_and_in_the_total():
    usage = _add_usage(
        None, {"input_tokens": 900, "output_tokens": 50, "cost_usd": 0.0002}, 1, "plan"
    )
    usage = _add_usage(
        usage, {"input_tokens": 1200, "output_tokens": 300, "cost_usd": 0.0003}, 1, "write"
    )
    assert usage["model_calls"] == 2 and usage["cost_usd"] == 0.0005
    assert usage["steps"]["plan"]["cost_usd"] == 0.0002
    assert usage["steps"]["write"]["output_tokens"] == 300
    assert usage["steps"]["intent"] == _empty_usage()["steps"]["intent"]
    for key in ("model_calls", "input_tokens", "output_tokens"):
        assert sum(usage["steps"][s][key] for s in USAGE_STEPS) == usage[key]


def test_a_call_with_no_step_is_refused():
    with pytest.raises(ValueError):
        _add_usage(None, {"cost_usd": 0.1}, 1, "classify")


class Paid(Drafts):
    async def stream(self, messages, *, tools=None, max_tokens=1024):
        async for event in super().stream(messages, tools=tools, max_tokens=max_tokens):
            if event.type is EventType.DONE:
                yield StreamEvent(
                    EventType.USAGE,
                    {"input_tokens": 1500, "output_tokens": 200, "cost_usd": 0.0003},
                )
            yield event


@pytest.mark.asyncio
async def test_a_turn_counts_its_plan_and_its_answer_apart():
    out = await run(Paid(["Gross profit was $237,056.29."], plans=[plan()]), "Sofas GP Q4 2025?")
    steps = out["usage"]["steps"]
    assert steps["plan"]["model_calls"] == 1 and steps["write"]["model_calls"] == 1
    assert steps["write"]["cost_usd"] == 0.0003 and steps["intent"]["model_calls"] == 0
    assert out["usage"]["cost_usd"] == round(sum(s["cost_usd"] for s in steps.values()), 8)


# -- the answer event ------------------------------------------------------------


def _answer(update, monkeypatch, env):
    if env is None:
        monkeypatch.delenv("EXPOSE_BLOCKED_DRAFT", raising=False)
    else:
        monkeypatch.setenv("EXPOSE_BLOCKED_DRAFT", env)
    (chunk,) = [c for c in update_events("validate", update) if c.startswith("event: answer")]
    return json.loads(chunk.split("data: ", 1)[1])


@pytest.mark.parametrize(("env", "sent"), [("1", True), (None, False), ("0", False)])
def test_the_tool_values_go_only_where_the_eval_reads(monkeypatch, env, sent):
    data = _answer({"answer": "ok", "tool_results": [SOFAS]}, monkeypatch, env)
    assert ("tool_values" in data) is sent
    if sent:
        assert data["tool_values"] == [SOFAS]


def test_a_value_json_cannot_write_is_sent_as_text(monkeypatch):
    odd = {"category": "Sofas", "current": {"units": Decimal("804")}, "day": date(2025, 12, 28)}
    data = _answer({"answer": "ok", "tool_results": [odd]}, monkeypatch, "1")
    assert data["tool_values"] == [
        {"category": "Sofas", "current": {"units": "804"}, "day": "2025-12-28"}
    ]


def test_a_turn_without_queries_sends_no_values(monkeypatch):
    assert _answer({"answer": "Which period?"}, monkeypatch, "1")["tool_values"] == []


def test_the_intent_counters_are_sent_to_everyone(monkeypatch):
    data = _answer({"answer": "ok", "intent_checked": 1, "intent_error": 1}, monkeypatch, None)
    assert (data["intent_checked"], data["intent_refused"], data["intent_error"]) == (1, 0, 1)


# -- the results file ------------------------------------------------------------

ITEM = {
    "id": "X01",
    "group": "D",
    "topic": "tenk",
    "turns": ["What was Wayfair's free cash flow in 2025?"],
    "expect": ["answer"],
    "evidence": [{"turn": 1, "phrase": "free cash flow"}],
}
PASSAGES = [
    {"n": 1, "section": "Item 7 > Liquidity", "text": "Free cash flow was ...", "source_url": "u"},
    {"n": 2, "section": "Item 1A > Risk Factors", "text": "Tariffs ...", "source_url": "u"},
]


def _row(answer_data):
    turn = Turn(
        ITEM["turns"][0],
        [
            {
                "event": "plan",
                "at": 1.0,
                "data": {"kind": "plan", "queries": [], "searches": ["fcf"]},
            },
            {"event": "documents", "at": 2.0, "data": {"passages": PASSAGES}},
            {"event": "answer", "at": 3.0, "data": answer_data},
        ],
    )
    return score_item(ITEM, [turn], {}, Phrases({}))["turns"][0]


def test_the_sections_behind_the_markers_are_kept_without_the_text():
    row = _row({"text": "Free cash flow was $X [1]. See [1], [2]."})
    assert row["sources"] == [
        {"n": 1, "section": "Item 7 > Liquidity"},
        {"n": 2, "section": "Item 1A > Risk Factors"},
    ]
    assert row["cited"] == [1, 2]
    assert row["evidence"] == {
        "phrase": "free cash flow",
        "rank": 1,
        "section": "Item 7 > Liquidity",
    }
    assert row["tool_values"] is None


def test_the_values_and_counters_reach_the_row():
    row = _row({"text": "ok", "tool_values": [SOFAS], "intent_checked": 1})
    assert row["tool_values"] == [SOFAS]
    assert (row["intent_checked"], row["intent_refused"], row["intent_error"]) == (1, 0, 0)


@pytest.mark.parametrize(
    ("text", "numbers"),
    [("No markers.", []), ("A [3], B [1] and A again [3].", [3, 1]), ("Year [2025]", [])],
)
def test_cited_numbers(text, numbers):
    assert cited_numbers(text) == numbers


def test_turns_with_large_values_are_named():
    big = [{"rows": "x" * (TOOL_VALUES_LIMIT_BYTES + 1)}]
    results = [
        {
            "id": "A01",
            "turns": [{"turn": 1, "tool_values": [SOFAS]}, {"turn": 2, "tool_values": big}],
        },
        {"id": "R01", "turns": [{"turn": 1, "tool_values": []}, {"turn": 2, "tool_values": None}]},
    ]
    size = tool_values_size(results)
    assert size["turns"] == 2 and size["over_limit"] == ["A01.2"]
    assert size["bytes_max"] > TOOL_VALUES_LIMIT_BYTES


# -- cost ------------------------------------------------------------------------


def turn(kind, cost, intent=0.0, **counters):
    steps = {"intent": {"cost_usd": intent}}
    return {"kind": kind, "usage": {"cost_usd": cost, "steps": steps}, **counters}


def test_the_intent_check_is_counted_apart_from_the_rest():
    turns = [
        turn("answer", 0.0005, intent=0.0001, intent_checked=1),
        turn("clarify", 0.0003, intent=0.0001, intent_checked=1),
        turn("answer", 0.0004),
        # Refused by the intent check: the planner run beside it is its cost too.
        turn("refuse", 0.00025, intent=0.0001, intent_checked=1, intent_refused=1),
        # Refused by the keyword check: free.
        turn("refuse", 0.0),
    ]
    costs = cost_metrics(turns)
    assert costs["usd_per_model_turn"] == round((0.0004 + 0.0002 + 0.0004) / 3, 6)
    assert costs["usd_refused"] == 0.0
    assert costs["intent_usd_total"] == 0.00045
    assert costs["intent_usd_per_turn"] == round(0.00045 / 5, 6)
    assert (costs["intent_turns"], costs["intent_refused_turns"], costs["intent_errors"]) == (
        3,
        1,
        0,
    )


def test_a_turn_refused_by_the_check_is_all_its_cost():
    refused = turn("refuse", 0.00025, intent=0.0001, intent_refused=1)
    assert intent_cost(refused) == 0.00025 and rest_cost(refused) == 0.0


def test_a_file_from_before_the_check_is_all_rest():
    old = {"kind": "answer", "usage": {"cost_usd": 0.0004}}
    assert intent_cost(old) == 0.0 and rest_cost(old) == 0.0004


def test_failed_checks_are_counted():
    assert cost_metrics([turn("clarify", 0.0002, intent_error=1)])["intent_errors"] == 1


# -- the gate --------------------------------------------------------------------


def _problems(summary):
    return gate.metric_problems(summary, SUMMARY, LIMITS)


def test_the_budget_is_a_share_of_the_baseline_cost_per_model_turn():
    assert LIMITS["relative"]["intent_cost_per_turn_max_share"] == 0.15
    budget = SUMMARY["cost"]["usd_per_model_turn"] * 0.15
    assert _problems(with_(SUMMARY, ("cost", "intent_usd_per_turn"), budget)) == []
    (problem,) = _problems(with_(SUMMARY, ("cost", "intent_usd_per_turn"), budget * 1.01))
    assert problem.startswith("intent check $")


def test_red_when_the_check_failed_on_a_turn():
    (problem,) = _problems(with_(SUMMARY, ("cost", "intent_errors"), 1))
    assert "failed or timed out" in problem


def test_the_cost_report_says_what_the_check_cost():
    current = with_(SUMMARY, ("cost", "intent_usd_per_turn"), 0.0001)
    report = gate.cost_report(current, SUMMARY)
    assert "intent check per turn (gated): 0.0001, 5.0% of the baseline's" in report


def test_a_merged_baseline_saved_before_the_check():
    # The committed baseline is three runs merged before the intent check: its cost
    # section is read as saved, with no intent figures.
    baseline = {"meta": {"runs": 3}, "summary": SUMMARY, "runs": []}
    saved = with_costs(baseline)
    assert "intent_usd_per_turn" not in saved["cost"]
    current = with_(SUMMARY, ("cost", "intent_usd_per_turn"), 0.0002)
    assert gate.metric_problems(current, saved, LIMITS) == []
    (problem,) = gate.metric_problems(
        with_(SUMMARY, ("cost", "intent_usd_per_turn"), 0.0004), saved, LIMITS
    )
    assert problem.startswith("intent check $")
