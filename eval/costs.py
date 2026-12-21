"""Cost per turn, split by what the turn cost (decided 23/11, before the step-D eval).

Standard library only: the CI gate imports it without installing the app.

A refused turn never reaches the model, so it costs $0. Averaging over every
turn therefore measured how much the app refused as much as what it spent:
image 0d04f3f answered more questions than the baseline and showed +17% per
turn while the same answered turns got 4% cheaper. The gate compares the mean
cost of the turns that called the model (answer, clarify, fallback, error),
and reports the rest.

The intent check run beside the planner has a budget of its own. What it
costs on a turn is its own step of the usage; on a turn it refuses, the whole
turn, the planner run beside it included (a call sent is paid for, cancelled
or not). Everything else is "the rest", held to the old limit. A turn refused
by the keyword check still costs nothing. A results file from before the
intent check has no steps: all its cost is the rest, as before.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _cost(turn: dict[str, Any]) -> float:
    return float((turn.get("usage") or {}).get("cost_usd", 0.0))


def intent_cost(turn: dict[str, Any]) -> float:
    """What the intent check cost on this turn."""
    if turn.get("intent_refused"):
        return _cost(turn)
    steps = (turn.get("usage") or {}).get("steps") or {}
    return float((steps.get("intent") or {}).get("cost_usd", 0.0))


def rest_cost(turn: dict[str, Any]) -> float:
    """What the turn cost apart from the intent check."""
    return max(0.0, _cost(turn) - intent_cost(turn))


def _mean(total: float, count: int) -> float | None:
    return round(total / count, 6) if count else None


def cost_metrics(turns: Iterable[dict[str, Any]]) -> dict[str, Any]:
    turns = list(turns)
    model = [t for t in turns if t["kind"] != "refuse"]
    answers = [t for t in turns if t["kind"] == "answer"]
    refused = [t for t in turns if t["kind"] == "refuse"]
    intent = sum(intent_cost(t) for t in turns)
    return {
        # Gated: what a turn that called the model cost, the intent check apart.
        "usd_per_model_turn": _mean(sum(rest_cost(t) for t in model), len(model)),
        "model_turns": len(model),
        # Reported only.
        "usd_per_answer": _mean(sum(rest_cost(t) for t in answers), len(answers)),
        # Everything the model was paid for, over the answers people got: rises
        # when clarify and fallback turns waste more (9910478: +2% while the
        # gated figure fell 8%).
        "usd_spent_per_answer": _mean(sum(_cost(t) for t in model), len(answers)),
        # Must stay 0: a refused turn costs nothing but the intent check.
        "usd_refused": round(sum(rest_cost(t) for t in refused), 6),
        # Gated against its own budget: the intent check over every turn.
        "intent_usd_per_turn": _mean(intent, len(turns)),
        "intent_usd_total": round(intent, 6),
        "intent_turns": sum(bool(t.get("intent_checked")) for t in turns),
        "intent_refused_turns": sum(bool(t.get("intent_refused")) for t in turns),
        # Must be 0 on the golden set: a failed or timed-out check asks for the period.
        "intent_errors": sum(bool(t.get("intent_error")) for t in turns),
        # Reported only: one prompt refused and the other went on; both refused
        # with different kinds.
        "intent_split_turns": sum(bool(t.get("intent_split")) for t in turns),
        "intent_type_mismatch_turns": sum(bool(t.get("intent_type_mismatch")) for t in turns),
        "all_turns": len(turns),
    }


def with_costs(results: dict[str, Any]) -> dict[str, Any]:
    """The summary of a results file, its cost section recomputed from the turns.

    Recomputed rather than read, so a baseline saved before this metric existed
    is measured the same way as the run it is compared with.
    """
    summary = dict(results["summary"])
    rows = results.get("results")
    if rows is not None:
        turns = [t for r in rows for t in r["turns"]]
        summary["cost"] = {**summary.get("cost", {}), **cost_metrics(turns)}
    return summary
