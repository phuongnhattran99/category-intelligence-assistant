"""The item-by-item diff, the naming counter, and what /chat sends and logs for them (A3)."""

import json

from app.agent.state import REFUSAL_REASONS, Intent
from app.main import NAMING_LOG_PREFIX, naming_record, update_events
from eval.diff_items import compare, out_of_scope_outside_r, parse_golden, passes
from scripts.count_naming import count, records

OOS = REFUSAL_REASONS[Intent.OUT_OF_SCOPE]


def run(results, head="abc1234"):
    return {"meta": {"head": head}, "results": results}


def item(item_id, ok, group="A", answers=("x",)):
    return {
        "id": item_id,
        "group": group,
        "ok": ok,
        "turns": [{"answer": a} for a in answers],
    }


class TestDiff:
    def test_passes_count_runs_of_a_merged_file_and_a_single_one(self):
        merged = {"runs": [run([item("A01", True)]), run([item("A01", False)])]}
        assert passes(merged) == {"A01": (1, 2)}
        assert passes(run([item("A01", True)])) == {"A01": (1, 1)}

    def test_expectation_changed_is_kept_apart_from_result_changed(self):
        then = {"A01": {"id": "A01", "expect": ["answer"]}, "A02": {"id": "A02", "expect": ["x"]}}
        now = {
            "A01": {"id": "A01", "expect": ["no_data"]},
            "A02": {"id": "A02", "expect": ["x"]},
            "S01": {"id": "S01"},
        }
        rows = compare(
            {"A01": (0, 3), "A02": (3, 3)},
            {"A01": (3, 3), "A02": (1, 3), "S01": (2, 3)},
            then,
            now,
        )
        assert [r["id"] for r in rows["expectation_changed"]] == ["A01"]
        assert [r["id"] for r in rows["worse"]] == ["A02"] and rows["better"] == []
        assert [r["id"] for r in rows["new"]] == ["S01"]

    def test_notes_and_manual_checks_are_not_an_expectation(self):
        a = parse_golden(json.dumps({"id": "A01", "expect": ["answer"], "note": "old"}))
        b = parse_golden(
            json.dumps({"id": "A01", "expect": ["answer"], "note": "new", "manual": [1]})
        )
        assert a == b

    def test_without_the_earlier_golden_set_nothing_is_called_an_expectation_change(self):
        rows = compare({"A01": (0, 3)}, {"A01": (3, 3)}, None, {"A01": {"id": "A01"}})
        assert [r["id"] for r in rows["better"]] == ["A01"]

    def test_out_of_scope_outside_group_r(self):
        merged = {
            "runs": [
                run([item("A01", False, answers=(OOS, "x")), item("R01", True, "R", (OOS,))]),
                run([item("A01", True, answers=("y", "x")), item("R01", True, "R", (OOS,))]),
            ]
        }
        got = out_of_scope_outside_r(merged)
        assert got["rate"] == 0.25
        assert [r["items"] for r in got["runs"]] == [["A01"], []]


class TestCountNaming:
    def line(self, record):
        return json.dumps({"ts": "t", "msg": NAMING_LOG_PREFIX + json.dumps(record)})

    def test_only_naming_lines_are_read(self):
        lines = [
            self.line({"labelled": True, "fixes_single": 1}),
            json.dumps({"msg": "chat stream failed"}),
            "START RequestId: x",
            self.line({"labelled": True, "small": 1}),
        ]
        found = records(lines)
        assert len(found) == 2
        got = count(found)
        assert got["labelled"] == 2 and got["turns_renamed"] == 1 and got["rename_rate"] == 0.5
        assert got["turns_small_warning"] == 1 and got["small_warning_rate"] == 0.5

    def test_no_answers(self):
        assert count([])["rename_rate"] is None


def test_the_answer_event_carries_the_period_and_the_not_found_names():
    update = {
        "answer": "Category: Sofas\nPeriod: 2025\n\nx",
        "category_label": "Category: Sofas",
        "period_label": "Period: 2025",
        "category_small": [],
        "not_found": [],
    }
    (chunk,) = [c for c in update_events("validate", update) if c.startswith("event: answer")]
    data = json.loads(chunk.split("data: ", 1)[1])
    assert data["period_label"] == "Period: 2025" and data["not_found"] == []


def test_the_naming_record_holds_counts_only():
    record = naming_record(
        {
            "answer": "Category: Sofas\n\nmy customer Jane Doe ...",
            "category_label": "Category: Sofas",
            "category_name_fixes": [
                {"name": "Beds", "to": "Beds & Headboards", "comparison": True},
                {"name": "Chairs", "to": "Office Chairs", "comparison": False},
            ],
            "category_name_unresolved": ["Chairs"],
            "category_small": ["Accent Chairs"],
            "period_label": "Period: 2025",
            "not_found": [],
        }
    )
    assert record == {
        "labelled": True,
        "fixes_single": 1,
        "fixes_comparison": 1,
        "unresolved": 1,
        "regenerated": False,
        "small": 1,
        "not_found": 0,
        "not_found_names": [],
        "period": True,
        "fy_removed": 0,
        "period_extended": 0,
        "periods_missing": 0,
        "replanned": 0,
        "advice_blocked": 0,
        "advice_rewritten": 0,
        "advice_kind": "",
        "point_widened": 0,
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
        "wording_fixed": 0,
        "tool_words_rewritten": 0,
        "tool_words_left": 0,
        "fixed_topic_removed": 0,
        "compare_rewritten": 0,
        "compare_left": 0,
        "cause_stripped": 0,
        "cause_trimmed": 0,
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
        "no_data_stripped": 0,
        "no_data_replanned": 0,
        "intent_checked": 0,
        "intent_refused": 0,
        "intent_error": 0,
        "intent_split": 0,
        "intent_type_mismatch": 0,
    }
    assert "Jane" not in json.dumps(record)


def test_chat_logs_one_naming_line_per_answer(capsys):
    from fastapi.testclient import TestClient

    from app.main import app

    def naming_lines():
        out = []
        for line in capsys.readouterr().out.splitlines():
            try:
                msg = json.loads(line).get("msg", "")
            except ValueError:
                continue
            if msg.startswith(NAMING_LOG_PREFIX):
                out.append(json.loads(msg.removeprefix(NAMING_LOG_PREFIX)))
        return out

    # The app's own JSON log handler writes to stdout (app/main.py).
    with TestClient(app) as client:
        naming_lines()
        client.post("/chat", json={"question": "Forecast Sofas revenue next quarter"})
        refused = naming_lines()
        client.post("/chat", json={"question": "How did Sofas do in Q4 2025?"})
        answered = naming_lines()
    # A refusal is answered by classify_intent, not counted as a named answer.
    assert refused == []
    (record,) = answered
    assert set(record) == {
        "labelled", "fixes_single", "fixes_comparison", "unresolved",
        "regenerated", "small", "not_found", "not_found_names", "period", "fy_removed", "period_extended", "periods_missing", "replanned", "advice_blocked",
        "advice_rewritten", "advice_kind",
        "point_widened", "going_into_shifted", "compare_unified", "previous_plan_rerun", "asked_again_replanned", "rerun_after_question_back", "arrow_rewritten", "short_windows", "empty_result", "empty_confirmed", "no_sales_line", "wording_fixed", "tool_words_rewritten", "tool_words_left", "fixed_topic_removed", "compare_rewritten", "compare_left", "cause_stripped", "cause_trimmed", "customer_data_refused", "concentration_stripped", "outside_window_dropped", "outside_period_answered", "change_rewritten", "change_stripped",
        "metric_not_held", "period_split", "split_suggested", "gross_profit_added", "thousands_joined", "thousands_left", "metric_name_mismatch", "no_data_stripped", "no_data_replanned",
        "intent_checked", "intent_refused", "intent_error", "intent_split", "intent_type_mismatch",
    }  # fmt: skip


def test_not_found_names_are_logged_plain_or_masked():
    record = naming_record({"not_found": ["Recliners", "Love Seats", "John's 4 chairs", "a b c d"]})
    assert record["not_found_names"] == ["Recliners", "Love Seats", "[masked]", "[masked]"]
    assert record["not_found"] == 4
