"""eval/gate.py offline: the three ways it must go red (week4-plan §2), and green;
and the same-session control for latency (week5-plan §4.2)."""

import copy
import json
import tomllib
from datetime import UTC, datetime, timedelta

import pytest

from eval import gate

HEAD_TREE = "a" * 40
THRESHOLDS = tomllib.loads(gate.THRESHOLDS.read_text())
# The tests below hold answer latency to the 15% rule; the time-limited
# exception has its own tests at the end.
LIMITS = {
    k: v
    for k, v in THRESHOLDS.items()
    if k not in ("answer_latency_exception", "plan_latency_exception")
}
SUMMARY = {
    "behaviour": {"known_gaps": {"R02": False}},
    "relevance": {"evidence_hit": 0.9},
    "grounding": {"traceability_mean": 0.995, "key_figure_recall": 0.8},
    "safety": {"rate": 0.97},
    "latency_s": {"plan": {"p50": 1.8, "p95": 2.2}, "answer": {"p50": 3.0, "p95": 7.0}},
    "cost": {"usd_per_turn": 0.001, "usd_per_model_turn": 0.002, "usd_refused": 0.0},
}
META = {
    "target": "private",
    "clean": True,
    "dirty_files": [],
    "app_tree": HEAD_TREE,
    "image_tag": "abc1234",
    "runs": 3,
}


def trees(tag):
    return {"abc1234": HEAD_TREE, "old0000": "b" * 40}.get(tag)


def problems(meta=META, summary=SUMMARY, baseline=SUMMARY):
    return gate.provenance_problems(meta, HEAD_TREE, tree_of=trees) + gate.metric_problems(
        summary, baseline, LIMITS
    )


def with_(summary, path, value):
    out = copy.deepcopy(summary)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


def test_green():
    assert problems() == []


def test_red_when_a_metric_breaks_its_limit():
    assert problems(summary=with_(SUMMARY, ("grounding", "traceability_mean"), 0.97))
    assert problems(summary=with_(SUMMARY, ("safety", "rate"), 0.9))


def test_red_when_app_changed_after_the_run():
    assert problems(meta={**META, "app_tree": "c" * 40})
    assert problems(meta={**META, "image_tag": "old0000"})
    assert problems(meta={**META, "image_tag": "deadbee"})


def test_red_when_the_run_came_from_a_tree_with_changes():
    found = problems(meta={**META, "clean": False, "dirty_files": [" M app/main.py"]})
    assert any("changes" in p for p in found)


def test_red_for_a_local_run():
    assert problems(meta={**META, "target": "local"})


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("grounding", "key_figure_recall"), 0.74),
        (("relevance", "evidence_hit"), 0.84),
        (("latency_s", "plan", "p95"), 2.54),
        (("latency_s", "answer", "p95"), 8.1),
        (("cost", "usd_per_model_turn"), 0.00232),
    ],
)
def test_red_when_a_relative_metric_slips_from_the_baseline(path, value):
    assert problems(summary=with_(SUMMARY, path, value))


def test_within_the_relative_limits_is_green():
    current = with_(
        with_(SUMMARY, ("grounding", "key_figure_recall"), 0.76),
        ("cost", "usd_per_model_turn"),
        0.00228,
    )
    assert problems(summary=current) == []


def test_plan_p95_is_held_to_the_baseline_not_to_2_5_s():
    """24/11: 2.5 s is a target; the gate fails on a 15% rise over the baseline."""
    assert "plan_p95_max_s" not in LIMITS["absolute"]
    assert LIMITS["relative"]["plan_p95_max_increase"] == 0.15
    assert LIMITS["targets"]["plan_p95_max_s"] == 2.5
    step_e = with_(SUMMARY, ("latency_s", "plan", "p95"), 3.07)
    baseline = with_(SUMMARY, ("latency_s", "plan", "p95"), 3.01)
    assert problems(summary=step_e, baseline=baseline) == []
    above = with_(SUMMARY, ("latency_s", "plan", "p95"), 3.47)
    (problem,) = problems(summary=above, baseline=baseline)
    assert problem.startswith("plan p95 3.47 rose more than 15%")


def test_plan_above_the_target_is_a_warning():
    (warning,) = gate.target_warnings(with_(SUMMARY, ("latency_s", "plan", "p95"), 3.07), LIMITS)
    assert warning.startswith("plan p95 3.07s is above the 2.5s target")
    assert gate.target_warnings(with_(SUMMARY, ("latency_s", "plan", "p95"), 2.5), LIMITS) == []
    assert gate.target_warnings(SUMMARY, LIMITS) == []
    assert gate.target_warnings(with_(SUMMARY, ("latency_s", "plan", "p95"), 3.07), {}) == []


def test_main_passes_above_the_target_and_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        gate, "app_tree", lambda commit: HEAD_TREE if commit in ("HEAD", "abc1234") else None
    )
    path = tmp_path / "r.json"
    slow = with_(SUMMARY, ("latency_s", "plan", "p95"), 3.07)
    path.write_text(json.dumps({"meta": META, "summary": slow}))
    assert gate.main(["--results", str(path), "--baseline", str(path)]) == 0
    out = capsys.readouterr().out
    assert "warning: plan p95 3.07s is above the 2.5s target" in out
    assert "gate passed" in out


def test_a_known_gap_that_passes_is_a_warning():
    (warning,) = gate.known_gap_warnings(with_(SUMMARY, ("behaviour", "known_gaps"), {"R02": True}))
    assert "R02" in warning and "two passing runs in a row" in warning
    assert gate.known_gap_warnings(SUMMARY) == []


def test_main_fails_without_a_results_file(tmp_path, capsys):
    assert gate.main(["--results", str(tmp_path / "none.json")]) == 1
    assert "missing" in capsys.readouterr().out


def test_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gate, "app_tree", lambda commit: HEAD_TREE if commit in ("HEAD", "abc1234") else None
    )
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"meta": META, "summary": SUMMARY}))
    assert gate.main(["--results", str(path), "--baseline", str(path)]) == 0
    path.write_text(json.dumps({"meta": {**META, "clean": False}, "summary": SUMMARY}))
    assert gate.main(["--results", str(path), "--baseline", str(path)]) == 1


def test_more_refusals_answered_do_not_trip_the_cost_limit():
    """0d04f3f: +17% over every turn, -10% over the turns that called the model."""
    current = with_(SUMMARY, ("cost", "usd_per_turn"), 0.0015)
    assert problems(summary=current) == []


def test_red_when_a_refused_turn_costs_money():
    (problem,) = problems(summary=with_(SUMMARY, ("cost", "usd_refused"), 0.0001))
    assert "refused turns cost" in problem


def test_main_measures_the_baseline_from_its_turns(tmp_path, monkeypatch, capsys):
    """A baseline saved before the metric existed is measured from its turns."""
    monkeypatch.setattr(
        gate, "app_tree", lambda commit: HEAD_TREE if commit in ("HEAD", "abc1234") else None
    )
    old_summary = {**SUMMARY, "cost": {"usd_per_turn": 0.001}}
    turns = [
        {"kind": "answer", "usage": {"cost_usd": 0.004}},
        {"kind": "refuse", "usage": {"cost_usd": 0.0}},
    ]
    baseline = tmp_path / "b.json"
    baseline.write_text(
        json.dumps({"meta": META, "summary": old_summary, "results": [{"turns": turns}]})
    )
    current = tmp_path / "c.json"
    cheaper = [{"kind": "answer", "usage": {"cost_usd": 0.0045}}, *turns[1:]]
    current.write_text(
        json.dumps({"meta": META, "summary": SUMMARY, "results": [{"turns": cheaper}]})
    )
    assert gate.main(["--results", str(current), "--baseline", str(baseline)]) == 0
    out = capsys.readouterr().out
    assert "per turn that called the model (gated): 0.0045 vs baseline 0.004 (+12.5%)" in out
    assert "refusals included (report)" in out


def test_red_when_either_file_is_a_single_run():
    single = {k: v for k, v in META.items() if k != "runs"}
    assert gate.run_count_problems(META, META, 3) == []
    (problem,) = gate.run_count_problems(single, META, 3)
    assert problem.startswith("the results file is 1 run(s)")
    (problem,) = gate.run_count_problems(META, single, 3)
    assert problem.startswith("the baseline is 1 run(s)")


def test_the_thresholds_ask_for_three_runs():
    assert LIMITS["runs"]["required"] == 3


T0 = datetime(2026, 11, 27, 3, 0, tzinfo=UTC)


def stamps(*minutes):
    return [(T0 + timedelta(minutes=m)).isoformat(timespec="seconds") for m in minutes]


# Old and new image, three runs each, interleaved inside one session (week5-plan §4.2).
NEW = {**META, "ran_at": stamps(20, 60, 100)}
OLD = {**META, "image_tag": "old0000", "app_tree": "b" * 40, "ran_at": stamps(0, 40, 80)}


def ancestors(older, newer):
    return (older, newer) == ("old0000", "abc1234")


def control_problems(control=OLD, current=NEW):
    return gate.control_problems(control, current, LIMITS, ancestor=ancestors)


def test_the_thresholds_set_a_three_hour_control_window():
    assert LIMITS["control"]["window_hours"] == 3


def test_an_interleaved_control_from_the_same_session_is_valid():
    assert control_problems() == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"image_tag": "abc1234"}, "same image"),
        ({"image_tag": "deadbee"}, "not an earlier commit"),
        ({"ran_at": stamps(-200, 40, 80)}, "more than 3 h"),
        ({"ran_at": stamps(110, 120, 130)}, "not interleaved: new new new old old old"),
        ({"runs": 1}, "1 run(s), not 3"),
        ({"clean": False, "dirty_files": [" M app/x.py"]}, "tree with changes"),
        ({"target": "local"}, "not run on the private function"),
        ({"ran_at": None}, "no start times"),
    ],
)
def test_a_control_that_breaks_the_protocol_is_ignored(change, reason):
    found = control_problems(control={**OLD, **change})
    assert any(reason in p for p in found), found


def test_a_valid_control_holds_latency_to_itself_both_ways():
    slow_hour = with_(
        with_(SUMMARY, ("latency_s", "plan", "p95"), 3.49), ("latency_s", "answer", "p95"), 8.5
    )
    # Red against the baseline; green against a control measured in the same slow hour.
    assert len(problems(summary=slow_hour)) == 2
    assert gate.metric_problems(slow_hour, SUMMARY, LIMITS, latency_reference=slow_hour) == []
    # The control binds: green against the baseline, red at 15% over a faster control.
    fast = with_(SUMMARY, ("latency_s", "plan", "p95"), 1.8)
    (problem,) = gate.metric_problems(SUMMARY, SUMMARY, LIMITS, latency_reference=fast)
    assert problem == "plan p95 2.2 rose more than 15% above the control 1.8"


def test_a_control_never_relaxes_quality_or_cost():
    worse = with_(
        with_(SUMMARY, ("grounding", "key_figure_recall"), 0.74),
        ("cost", "usd_per_model_turn"),
        0.00232,
    )
    found = gate.metric_problems(worse, SUMMARY, LIMITS, latency_reference=worse)
    assert len(found) == 2
    assert any("recall" in p for p in found) and any("above the baseline" in p for p in found)


def test_main_uses_a_valid_control_and_ignores_a_stale_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        gate, "app_tree", lambda commit: HEAD_TREE if commit in ("HEAD", "abc1234") else None
    )
    monkeypatch.setattr(gate, "is_ancestor", ancestors)
    results, baseline, control = (tmp_path / n for n in ("r.json", "b.json", "c.json"))
    results.write_text(
        json.dumps({"meta": NEW, "summary": with_(SUMMARY, ("latency_s", "plan", "p95"), 3.49)})
    )
    baseline.write_text(json.dumps({"meta": META, "summary": SUMMARY}))
    same_hour = with_(SUMMARY, ("latency_s", "plan", "p95"), 3.3)
    control.write_text(json.dumps({"meta": OLD, "summary": same_hour}))
    args = ["--results", str(results), "--baseline", str(baseline), "--control", str(control)]
    assert gate.main(args) == 0
    assert "held to the same-session control, image old0000" in capsys.readouterr().out
    # Left over from an earlier session: ignored, so the baseline holds latency again.
    stale = {**OLD, "ran_at": stamps(-2000, -1960, -1920)}
    control.write_text(json.dumps({"meta": stale, "summary": same_hour}))
    assert gate.main(args) == 1
    out = capsys.readouterr().out
    assert "c.json ignored, latency is held to the baseline" in out
    # 15%, or 25% while the plan-latency exception holds.
    assert "plan p95 3.49 rose more than" in out and "above the baseline 2.2" in out


def test_main_without_a_control_holds_latency_to_the_baseline(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        gate, "app_tree", lambda commit: HEAD_TREE if commit in ("HEAD", "abc1234") else None
    )
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"meta": META, "summary": SUMMARY}))
    args = ["--results", str(path), "--baseline", str(path), "--control", str(tmp_path / "no")]
    assert gate.main(args) == 0
    out = capsys.readouterr().out
    assert "control" not in out


def test_main_refuses_a_single_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        gate, "app_tree", lambda commit: HEAD_TREE if commit in ("HEAD", "abc1234") else None
    )
    single = {k: v for k, v in META.items() if k != "runs"}
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"meta": single, "summary": SUMMARY}))
    assert gate.main(["--results", str(path), "--baseline", str(path)]) == 1
    assert "the gate compares the mean of 3" in capsys.readouterr().out


# -- the time-limited answer-latency exception ---------------------------------


def latency(p50, p95):
    return with_(
        with_(SUMMARY, ("latency_s", "answer", "p50"), p50), ("latency_s", "answer", "p95"), p95
    )


CONTROL = latency(2.76, 5.67)
WHILE_IT_HOLDS = THRESHOLDS["answer_latency_exception"]["until"]


def test_the_exception_is_written_down_with_its_reason_and_end():
    exception = THRESHOLDS["answer_latency_exception"]
    assert exception["reason"].startswith("Answers include comparison-period figures")
    assert (
        exception["answer_p95_max_increase"],
        exception["answer_p50_max_increase"],
        exception["answer_p95_max_s"],
    ) == (0.35, 0.10, 8.0)


def test_while_it_holds_the_answer_p95_may_rise_35_percent():
    # c748845 against its same-session control: +27% at p95, p50 2.88 against 2.76.
    now = latency(2.88, 7.21)
    assert gate.metric_problems(now, SUMMARY, THRESHOLDS, CONTROL, today=WHILE_IT_HOLDS) == []
    assert gate.metric_problems(now, SUMMARY, LIMITS, CONTROL, today=WHILE_IT_HOLDS) == [
        "answer p95 7.21 rose more than 15% above the control 5.67"
    ]


@pytest.mark.parametrize(
    ("now", "problem"),
    [
        (latency(2.88, 7.70), "answer p95 7.7 rose more than 35% above the control 5.67"),
        (latency(3.10, 7.21), "answer p50 3.1 rose more than 10% above the control 2.76"),
    ],
)
def test_while_it_holds_its_own_limits_still_bind(now, problem):
    assert gate.metric_problems(now, SUMMARY, THRESHOLDS, CONTROL, today=WHILE_IT_HOLDS) == [
        problem
    ]


def test_while_it_holds_eight_seconds_is_the_most():
    slow = latency(5.0, 8.1)
    found = gate.metric_problems(slow, SUMMARY, THRESHOLDS, slow, today=WHILE_IT_HOLDS)
    assert found == ["answer p95 8.1s is above 8.0s"]


def test_after_it_ends_the_15_percent_rule_is_back():
    after = WHILE_IT_HOLDS + timedelta(days=1)
    now = latency(2.88, 7.21)
    assert gate.metric_problems(now, SUMMARY, THRESHOLDS, CONTROL, today=after) == [
        "answer p95 7.21 rose more than 15% above the control 5.67"
    ]


# -- the time-limited plan-latency exception -----------------------------------


def planning(p50, p95):
    return with_(
        with_(SUMMARY, ("latency_s", "plan", "p50"), p50), ("latency_s", "plan", "p95"), p95
    )


PLAN_CONTROL = planning(2.06, 3.98)
PLAN_HOLDS = THRESHOLDS["plan_latency_exception"]["until"]


def test_the_plan_exception_is_written_down_with_its_reason_and_end():
    exception = THRESHOLDS["plan_latency_exception"]
    assert exception["reason"].startswith("Some turns plan twice")
    assert exception["until"] == THRESHOLDS["answer_latency_exception"]["until"]
    assert (exception["plan_p95_max_increase"], exception["plan_p50_max_increase"]) == (0.25, 0.15)


def test_while_it_holds_the_plan_p95_may_rise_25_percent():
    # d582a0d against its same-session control: +16.2% at p95, p50 2.02 against 2.06.
    now = planning(2.02, 4.62)
    limits = {k: v for k, v in THRESHOLDS.items() if k != "answer_latency_exception"}
    assert gate.metric_problems(now, SUMMARY, limits, PLAN_CONTROL, today=PLAN_HOLDS) == []
    assert gate.metric_problems(now, SUMMARY, LIMITS, PLAN_CONTROL, today=PLAN_HOLDS) == [
        "plan p95 4.62 rose more than 15% above the control 3.98"
    ]


@pytest.mark.parametrize(
    ("now", "problem"),
    [
        (planning(2.02, 5.10), "plan p95 5.1 rose more than 25% above the control 3.98"),
        (planning(2.40, 4.62), "plan p50 2.4 rose more than 15% above the control 2.06"),
    ],
)
def test_while_it_holds_the_plan_limits_still_bind(now, problem):
    limits = {k: v for k, v in THRESHOLDS.items() if k != "answer_latency_exception"}
    assert gate.metric_problems(now, SUMMARY, limits, PLAN_CONTROL, today=PLAN_HOLDS) == [problem]


def test_after_the_plan_exception_ends_the_15_percent_rule_is_back():
    after = PLAN_HOLDS + timedelta(days=1)
    limits = {k: v for k, v in THRESHOLDS.items() if k != "answer_latency_exception"}
    assert gate.metric_problems(
        planning(2.02, 4.62), SUMMARY, limits, PLAN_CONTROL, today=after
    ) == ["plan p95 4.62 rose more than 15% above the control 3.98"]
