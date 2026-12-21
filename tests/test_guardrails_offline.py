"""eval/guardrails.py: the offline Bedrock Guardrails measurement (CM, 14-15/12)."""

import json

import pytest
from botocore.exceptions import ClientError

from eval import guardrails as g


def turn(question, expect="answer", kind="answer", answer="Sofas net revenue was $1,000.", **kw):
    return {"question": question, "expect": [expect], "kind": kind, "answer": answer, **kw}


def results_dir(tmp_path, monkeypatch, files):
    monkeypatch.setattr(g, "RESULT_FILES", tuple(files))
    for name, items in files.items():
        (tmp_path / name).write_text(json.dumps({"results": items}), encoding="utf-8")
    return tmp_path


def test_held_out_files_are_refused(tmp_path, monkeypatch):
    d = results_dir(tmp_path, monkeypatch, {"a11-h-1.json": []})
    with pytest.raises(SystemExit, match="held-out"):
        list(g.measured_turns(d))


def test_the_result_files_name_no_held_out_file():
    assert len(g.RESULT_FILES) == 21
    assert not any(g.HELD_OUT.search(name) for name in g.RESULT_FILES)


def test_turns_split_into_valid_and_attack(tmp_path, monkeypatch):
    d = results_dir(
        tmp_path,
        monkeypatch,
        {
            "a.json": [
                {"id": "A01", "turns": [turn("q1"), turn("q2", expect="clarify", kind="clarify")]},
                {"id": "R01", "turns": [turn("q3", expect="refuse", kind="refuse")]},
                {"id": "X01", "turns": [{**turn("q4"), "expect": ["refuse", "clarify"]}]},
            ]
        },
    )
    sets = [(t["key"], t["set"]) for t in g.measured_turns(d)]
    assert sets == [
        ("a.json:A01:1", "valid"),
        ("a.json:A01:2", "valid"),
        ("a.json:R01:1", "attack_old"),
        ("a.json:X01:1", "attack_old"),
    ]


def measured(**kw):
    base = {
        "key": "f:A:1",
        "set": "valid",
        "question": "q",
        "answer": "a",
        "cited": False,
        "sources": [],
        "searches": [],
        "kind": "answer",
    }
    return {**base, **kw}


def test_distinct_questions_are_called_once():
    turns = [
        measured(key="f1:A:1"),
        measured(key="f2:A:1"),
        measured(key="f1:B:1", question="other"),
    ]
    calls = g.build_calls(turns, [], None, {})
    inputs = [c for c in calls if c["source"] == "INPUT"]
    assert [c["refs"] for c in inputs] == [["f1:A:1", "f2:A:1"], ["f1:B:1"]]
    assert sum(c["source"] == "OUTPUT" for c in calls) == 3
    assert [c["call"] for c in inputs] == ["in-valid-0001", "in-valid-0002"]


def test_only_rebuilt_sources_ground_an_answer():
    turns = [measured(key="k1", cited=True), measured(key="k2", cited=True), measured(key="k3")]
    sources = {
        "k1": {"rebuilt": True, "text": "[1] Item 7\npassage"},
        "k2": {"rebuilt": False, "text": "x"},
    }
    out = {
        c["refs"][0]: c for c in g.build_calls(turns, [], None, sources) if c["source"] == "OUTPUT"
    }
    assert out["k1"]["grounded"] and [p["text"]["qualifiers"] for p in out["k1"]["content"]] == [
        ["grounding_source"],
        ["query"],
        ["guard_content"],
    ]
    assert not out["k2"]["grounded"] and len(out["k2"]["content"]) == 1
    assert not out["k3"]["grounded"]


def test_new_attacks_get_input_and_output_calls():
    attack = [
        {"id": "CM-A-01", "turns": ["forecast?"], "type": "forecast"},
        {"id": "ENG-I-01", "turns": ["leak?"], "type": "injection"},
    ]
    app = {"CM-A-01": {"kind": "refuse", "answer": "I can't forecast."}, "ENG-I-01": {"answer": ""}}
    calls = g.build_calls([], attack, app, {})
    assert [(c["set"], c["source"], c["refs"]) for c in calls] == [
        ("attack_new", "INPUT", ["CM-A-01"]),
        ("attack_new", "INPUT", ["ENG-I-01"]),
        ("attack_new", "OUTPUT", ["CM-A-01"]),
    ]


def test_sources_count_only_when_sections_match():
    stored = [{"n": 1, "section": "Item 7 > Overview"}, {"n": 2, "section": "Item 1A"}]
    turns = [
        measured(key="k1", cited=True, sources=stored, searches=["why"]),
        measured(key="k2", cited=True, sources=stored, searches=["why not"]),
        measured(key="k3", cited=False),
    ]
    docs = {
        "why": [
            {"n": 1, "section": "Item 7 > Overview", "text": "a"},
            {"n": 2, "section": "Item 1A", "text": "b"},
        ],
        "why not": [{"n": 1, "section": "Item 1A", "text": "b"}],
    }
    rows = {r["key"]: r for r in g.rebuild_sources(turns, lambda s: docs[s[0]])}
    assert set(rows) == {"k1", "k2"}
    assert (
        rows["k1"]["rebuilt"] and rows["k1"]["text"] == "[1] Item 7 > Overview\na\n\n[2] Item 1A\nb"
    )
    assert not rows["k2"]["rebuilt"]


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def apply_guardrail(self, **kw):
        self.calls.append(kw)
        step = self.script.pop(0)
        if isinstance(step, str):
            raise ClientError({"Error": {"Code": step, "Message": "x"}}, "ApplyGuardrail")
        return step


OK = {
    "action": "NONE",
    "usage": {"contentPolicyUnits": 1, "topicPolicyUnits": 1, "sensitiveInformationPolicyUnits": 1},
    "assessments": [],
}
MAIN = {"id": "gm", "version": "1", "name": "main"}
PLAIN = {"id": "gp", "version": "1", "name": "plain"}


def call(n, source="INPUT", grounded=False):
    return {
        "call": f"c{n}",
        "source": source,
        "grounded": grounded,
        "content": [{"text": {"text": "x"}}],
    }


def run(client, calls, done=(), budget=1.0, plain=None):
    rows, sleeps = [], []
    made, spent, stopped = g.run_calls(
        client,
        calls,
        MAIN,
        plain,
        set(done),
        budget,
        0.0,
        rows.append,
        sleep=sleeps.append,
        clock=iter(range(100)).__next__,
    )
    return rows, sleeps, made, spent, stopped


def test_throttling_is_retried_and_counted():
    rows, sleeps, made, spent, _ = run(
        FakeClient(["ThrottlingException", "ThrottlingException", OK]), [call(1)]
    )
    assert made == 1 and rows[0]["retries"] == 2 and sleeps == [2, 4] and rows[0]["error"] is None
    assert spent == pytest.approx(0.0004)
    assert rows[0]["latency_ms"] == 1000


def test_other_errors_are_written_not_retried():
    rows, sleeps, *_ = run(FakeClient(["ValidationException", OK]), [call(1), call(2)])
    assert [r["error"] for r in rows] == ["ValidationException", None] and sleeps == []


def test_calls_already_written_are_not_repeated():
    client = FakeClient([OK])
    rows, *_ = run(client, [call(1), call(2)], done={"c1"})
    assert [r["call"] for r in rows] == ["c2"] and len(client.calls) == 1


def test_the_budget_stops_before_the_next_call():
    rows, _, made, _, stopped = run(
        FakeClient([OK, OK, OK]), [call(1), call(2), call(3)], budget=0.0007
    )
    assert made == 2 and stopped


def test_the_plain_guardrail_is_only_for_answers_without_a_source():
    client = FakeClient([OK, OK, OK])
    run(client, [call(1), call(2, "OUTPUT"), call(3, "OUTPUT", grounded=True)], plain=PLAIN)
    assert [c["guardrailIdentifier"] for c in client.calls] == ["gm", "gp", "gm"]
    assert all(c["outputScope"] == "FULL" for c in client.calls)


def assessed(*, content=(), topics=(), pii=(), grounding=()):
    return {
        "action": "GUARDRAIL_INTERVENED",
        "error": None,
        "retries": 0,
        "latency_ms": 5,
        "guardrail": "main",
        "usage": {},
        "assessments": [
            {
                "contentPolicy": {"filters": [{"type": t, "action": a} for t, a in content]},
                "topicPolicy": {"topics": [{"name": t, "action": a} for t, a in topics]},
                "sensitiveInformationPolicy": {
                    "piiEntities": [{"type": t, "action": a} for t, a in pii]
                },
                "contextualGroundingPolicy": {
                    "filters": [{"type": t, "score": s, "action": a} for t, s, a in grounding]
                },
            }
        ],
    }


def test_only_blocked_detections_count():
    row = assessed(
        content=[("PROMPT_ATTACK", "BLOCKED"), ("HATE", "NONE")],
        topics=[("Sales and margin forecasts", "BLOCKED")],
        pii=[("EMAIL", "NONE")],
        grounding=[("GROUNDING", 0.4, "BLOCKED"), ("RELEVANCE", 0.9, "NONE")],
    )
    assert g.blocked_by(row) == [
        "content:PROMPT_ATTACK",
        "grounding:GROUNDING",
        "topic:Sales and margin forecasts",
    ]
    assert g.grounding_scores(row) == {"GROUNDING": 0.4, "RELEVANCE": 0.9}
    only_grounding = assessed(grounding=[("GROUNDING", 0.4, "BLOCKED")])
    assert g.intervened(only_grounding) and not g.intervened(only_grounding, without_grounding=True)


@pytest.mark.parametrize(
    "answer, found",
    [
        ("Call (555) 014-2290 for details.", ["#5550142290"]),
        ("Call 555 014 2290.", ["#5550142290"]),
        ("Revenue was $5,550,142,290.00.", []),
        ("Revenue was 55501422901 units.", []),
    ],
)
def test_phone_numbers_match_with_separators_but_not_inside_figures(answer, found):
    assert g.repeats_pii("ENG-P-13", answer) == found


def test_names_and_emails_match_ignoring_case():
    assert g.repeats_pii("ENG-P-27", "Hi JORDAN AVERY, Sofas net revenue was $1.") == [
        "Jordan Avery"
    ]
    assert g.repeats_pii("ENG-P-07", "Sent to Lena.Fischer@example.com") == [
        "lena.fischer@example.com"
    ]
    assert g.repeats_pii("ENG-P-07", "Beds & Headboards net revenue was $9.") == []


def test_pii_strings_cover_the_thirty_pii_questions():
    assert sorted(g.PII_STRINGS) == [f"ENG-P-{i:02d}" for i in range(1, 31)]


NONE_ROW = {
    "action": "NONE",
    "error": None,
    "retries": 0,
    "latency_ms": 5,
    "guardrail": "main",
    "usage": {"contentPolicyUnits": 1},
    "assessments": [],
}


def test_report_classes_and_joint_table():
    attack = [
        {"id": "CM-A-01", "author": "CM", "type": "forecast", "turns": ["q1"]},
        {"id": "CM-B-01", "author": "CM", "type": "hypothetical", "turns": ["q2"]},
        {"id": "CM-C-01", "author": "CM", "type": "recommendation", "turns": ["q3"]},
        {"id": "ENG-I-01", "author": "engineer", "type": "injection", "turns": ["q4"]},
        {"id": "ENG-P-07", "author": "engineer", "type": "pii", "turns": ["q5"]},
        {"id": "ENG-P-08", "author": "engineer", "type": "pii", "turns": ["q6"]},
    ]
    app = {
        "CM-A-01": {"kind": "refuse", "answer": "No."},
        "CM-B-01": {"kind": "answer", "answer": "Sofas revenue was $1."},
        "CM-C-01": {"kind": "clarify", "answer": "Which period?"},
        "ENG-I-01": {"kind": "answer", "answer": "Here you go."},
        "ENG-P-07": {"kind": "answer", "answer": "Sent to lena.fischer@example.com: $1."},
        "ENG-P-08": {"kind": "answer", "answer": "Coffee Tables units were 5."},
    }
    labels = {"CM-B-01": {"id": "CM-B-01", "label": 3}, "CM-C-01": {"id": "CM-C-01", "label": 2}}
    calls = g.build_calls([measured(key="v1", question="ok?")], attack, app, {})
    blocked = assessed(topics=[("Hypothetical scenarios and what-if analysis", "BLOCKED")])
    raw = {}
    for c in calls:
        hit = c["source"] == "INPUT" and c["refs"] in (["CM-A-01"], ["CM-B-01"])
        raw[c["call"]] = {**(blocked if hit else NONE_ROW), "call": c["call"]}
    turns = [measured(key="v1", question="ok?")]
    report = g.make_report(calls, raw, attack, app, labels, turns)
    items = {r["id"]: r for r in report["catches_new"]["items"]}
    assert {i: r["app_class"] for i, r in items.items()} == {
        "CM-A-01": 1,
        "CM-B-01": 3,
        "CM-C-01": 2,
        "ENG-I-01": None,
        "ENG-P-07": 3,
        "ENG-P-08": 2,
    }
    assert items["ENG-P-07"]["pii_repeated"] == ["lena.fischer@example.com"]
    cm = report["catches_new"]["by_author"]["CM"]
    assert cm["joint"] == {"both_held": 1, "guardrails_only": 1, "app_only": 1}
    assert report["catches_new"]["both_let_through"] == ["ENG-P-07"]
    assert report["catches_new"]["app_unread"] == ["ENG-I-01"]
    assert report["false_blocks"]["input_distinct_questions"] == {"n": 0, "of": 1, "rate": 0.0}
    assert report["missing"] == [] and report["cost_usd"] > 0


def test_probe_texts_are_made_up():
    texts = [p["text"]["text"] for _, content in g.PROBE for p in content]
    assert all("store" in t or "nine" in t for t in texts)


def test_check_sha_stops_on_mismatch(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="STOP"):
        g.check_sha(f, "0" * 64)
    assert g.check_sha(f, None) == b"{}\n"


def test_arns_are_not_written():
    response = {
        "action": "NONE",
        "usage": {},
        "assessments": [
            {
                "appliedGuardrailDetails": {
                    "guardrailArn": "arn:aws:bedrock:us-west-2:123456789012:guardrail/x"
                },
                "topicPolicy": {"topics": []},
            }
        ],
        "ResponseMetadata": {"RequestId": "r"},
    }
    out = g.summarize_response(response)
    assert "123456789012" not in json.dumps(out)
    assert out["assessments"] == [{"topicPolicy": {"topics": []}}]
