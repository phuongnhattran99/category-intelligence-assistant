"""eval/latency.py: the plan mark split into steps from a turn's timeline."""

import json

from eval import latency
from eval.score import Turn

TIMELINE = [
    ["start", 0.40],
    ["start_turn", 0.45],
    ["classify_intent", 0.46],
    ["plan_tools", 2.10],
    ["plan", 2.10],
    ["answer", 4.0],
    ["done", 4.1],
]


def results(*turns):
    return {"results": [{"id": "A01", "turns": list(turns)}]}


def row(timeline=TIMELINE, t_plan=2.1, plan=None, kind="answer"):
    return {"turn": 1, "timeline": timeline, "t_plan": t_plan, "plan": plan or {}, "kind": kind}


def test_segments_add_up_to_the_plan_mark():
    (r,) = latency.plan_turns(results(row()))
    assert (r["first byte"], r["before graph"], r["classify"], r["planner"]) == (
        0.4,
        0.05,
        0.01,
        1.64,
    )
    assert round(sum(r[s[0]] for s in latency.SEGMENTS), 3) == r["t_plan"]


def test_turns_without_a_timeline_or_a_plan_are_left_out():
    refused = row(
        timeline=[["start", 0.3], ["start_turn", 0.32], ["classify_intent", 0.33]], t_plan=None
    )
    assert latency.plan_turns(results(row(timeline=None), refused)) == []


def test_turn_timeline_names_nodes_after_the_node():
    events = [
        {"event": "start", "at": 0.4, "data": {}},
        {"event": "node", "at": 0.45, "data": {"node": "start_turn"}},
        {"event": "plan", "at": 2.1004, "data": {}},
    ]
    assert Turn("q", events).timeline() == [["start", 0.4], ["start_turn", 0.45], ["plan", 2.1]]


def test_report_and_main(tmp_path, capsys):
    path = tmp_path / "r.json"
    search = row(plan={"searches": ["x"], "queries": []})
    path.write_text(json.dumps(results(row(), search)))
    assert latency.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "2 turns that planned" in out and "planner with a 10-K search: n=1" in out


def test_main_without_timelines(tmp_path, capsys):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(results(row(timeline=None))))
    assert latency.main([str(path)]) == 1


def test_a_merged_file_contributes_every_run():
    merged = {"runs": [results(row()), results(row())]}
    assert len(latency.plan_turns(merged)) == 2
