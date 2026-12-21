"""eval/costs.py: the cost the gate compares, and the figures it reports."""

import json
from pathlib import Path

import pytest

from eval.costs import cost_metrics, with_costs

BASELINE = Path(__file__).resolve().parents[1] / "eval" / "results" / "week4-baseline.json"


def turn(kind, cost):
    return {"kind": kind, "usage": {"cost_usd": cost}}


def test_refused_turns_are_left_out_of_the_gated_mean():
    turns = [turn("answer", 0.0005), turn("clarify", 0.0002), turn("refuse", 0.0)]
    costs = cost_metrics(turns)
    assert costs["usd_per_model_turn"] == 0.00035
    assert costs["model_turns"] == 2
    assert costs["usd_per_answer"] == 0.0005
    assert costs["usd_spent_per_answer"] == 0.0007
    assert costs["usd_refused"] == 0.0


def test_fallback_and_error_turns_count_as_model_turns():
    turns = [turn("answer", 0.0004), turn("fallback", 0.0006), turn("error", 0.0)]
    assert cost_metrics(turns)["usd_per_model_turn"] == round(0.001 / 3, 6)


def test_turns_without_usage_cost_nothing():
    assert cost_metrics([{"kind": "answer", "usage": None}])["usd_per_model_turn"] == 0.0


def test_no_turns_no_mean():
    costs = cost_metrics([])
    assert costs["usd_per_model_turn"] is None and costs["usd_per_answer"] is None


def test_with_costs_keeps_the_saved_figures_and_adds_the_new_ones():
    results = {
        "summary": {"cost": {"usd_per_turn": 0.1}},
        "results": [{"turns": [turn("answer", 0.2)]}],
    }
    assert with_costs(results)["cost"] == {
        "usd_per_turn": 0.1,
        "usd_per_model_turn": 0.2,
        "model_turns": 1,
        "usd_per_answer": 0.2,
        "usd_spent_per_answer": 0.2,
        "usd_refused": 0.0,
        "intent_usd_per_turn": 0.0,
        "intent_usd_total": 0.0,
        "intent_turns": 0,
        "intent_refused_turns": 0,
        "intent_errors": 0,
        "intent_split_turns": 0,
        "intent_type_mismatch_turns": 0,
        "all_turns": 1,
    }
    assert with_costs({"summary": {"cost": {"usd_per_turn": 0.1}}})["cost"] == {"usd_per_turn": 0.1}


@pytest.mark.skipif(not BASELINE.exists(), reason="no committed baseline")
def test_the_committed_baseline_as_the_decision_log_records_it():
    """Decision log 23/11. Until the re-baseline commit: c77e8df, one run.
    After it: the mean of three runs of f8c208e (eval/runs.py)."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    costs = with_costs(baseline)["cost"]
    assert costs["usd_refused"] == 0.0
    # Saved before the intent check, as the mean of three runs whose cost section is
    # read as saved: it has no intent figures, and the gate reads that as none.
    assert costs.get("intent_usd_per_turn", 0.0) == 0.0 and costs.get("intent_turns", 0) == 0
    if baseline["meta"].get("runs", 1) == 3:
        assert baseline["meta"]["image_tag"] == "f8c208e"
        assert costs["usd_per_model_turn"] == 0.000413
        assert costs["model_turns"] == 107
    else:
        assert baseline["meta"]["image_tag"] == "c77e8df"
        assert costs["usd_per_model_turn"] == 0.000452
        assert costs["model_turns"] == 85
        assert costs["usd_per_answer"] == 0.000486


def test_a_refused_turn_that_cost_money_is_reported():
    assert cost_metrics([turn("refuse", 0.0003)])["usd_refused"] == 0.0003
