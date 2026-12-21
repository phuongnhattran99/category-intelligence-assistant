"""The Report endpoint (infra/report/report.py): checks a visitor's report, counts it
against the daily cap, mails it as plain text with the kind in the subject, and logs
no text the visitor wrote."""

import base64
import importlib.util
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("report", ROOT / "infra" / "report" / "report.py")
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)

NOW = datetime(2026, 12, 8, 4, 30, 0, tzinfo=UTC)
TOPIC = "arn:aws:sns:us-west-2:000000000000:ci-dev-reports"


class ConditionFailed(Exception):
    pass


class FakeDynamo:
    class exceptions:
        ConditionalCheckFailedException = ConditionFailed

    def __init__(self, cap_reached=False):
        self.cap_reached = cap_reached
        self.calls = []

    def update_item(self, **kwargs):
        self.calls.append(kwargs)
        if self.cap_reached:
            raise ConditionFailed()


class FakeSns:
    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail

    def publish(self, **kwargs):
        if self.fail:
            raise RuntimeError("Question: Sofas secret text")
        self.sent.append(kwargs)


def event(body, method="POST", b64=False):
    raw = json.dumps(body) if not isinstance(body, str) else body
    if b64:
        raw = base64.b64encode(raw.encode()).decode()
    return {"requestContext": {"http": {"method": method}}, "body": raw, "isBase64Encoded": b64}


GOOD = {
    "kind": "number",
    "note": "The Q4 2024 figure looks off.",
    "question": "How did Sofas net revenue in Q4 2025 compare with Q4 2024?",
    "answer": "Category: Sofas\n\nSofas net revenue fell **8.6%**.",
    "thread": "t-1",
    "request": "r-1",
    "time": "2026-12-08T04:24:51.567Z",
}


def run(body, dynamo=None, sns=None, cap=30, **kw):
    dynamo = dynamo or FakeDynamo()
    sns = sns or FakeSns()
    got = report.handle(
        event(body, **kw),
        dynamo,
        sns,
        table="ci-dev-public-sessions",
        topic=TOPIC,
        cap=cap,
        now=NOW,
    )
    return (*got, dynamo, sns)


def test_the_four_kinds_are_the_ones_cm_approved():
    assert list(report.KINDS.values()) == [
        "Wrong or unclear number",
        "Looks like a forecast or advice",
        "Didn't understand my question",
        "Other",
    ]


def test_a_good_report_is_mailed_with_its_kind_in_the_subject():
    status, body, log, dynamo, sns = run(GOOD)
    assert (status, body) == (200, {"ok": True})
    (sent,) = sns.sent
    assert sent["TopicArn"] == TOPIC
    assert sent["Subject"] == "[CI demo report] Wrong or unclear number"
    text = sent["Message"]
    assert "Kind: Wrong or unclear number" in text
    assert "Note: The Q4 2024 figure looks off." in text
    assert GOOD["question"] in text
    assert "Sofas net revenue fell **8.6%**." in text  # the whole answer, as text
    assert "Thread: t-1" in text and "Request: r-1" in text
    assert "Asked at: 2026-12-08 04:24:51 UTC (11:24:51 in Vietnam)" in text
    assert log["outcome"] == "sent"


@pytest.mark.parametrize("kind", list(report.KINDS))
def test_every_subject_is_one_ascii_line_sns_accepts(kind):
    s = report.subject({"kind": kind})
    assert s.isascii() and "\n" not in s and len(s) <= 100
    assert s.endswith(report.KINDS[kind])


def test_the_mail_is_plain_text_and_markup_stays_text():
    body = {**GOOD, "note": "<b>bold</b> <script>x</script>", "answer": "<img src=x>"}
    *_, sns = run(body)
    text = sns.sent[0]["Message"]
    assert "<b>bold</b> <script>x</script>" in text and "<img src=x>" in text
    assert "MessageStructure" not in sns.sent[0]


def test_the_log_line_holds_no_text_the_visitor_wrote():
    status, _, log, *_ = run(GOOD)
    assert status == 200
    dumped = json.dumps(log)
    for field in ("note", "question", "answer"):
        assert GOOD[field] not in dumped
    assert log == {
        "request_id": "r-1",
        "kind": "number",
        "note_len": len(GOOD["note"]),
        "question_len": len(GOOD["question"]),
        "answer_len": len(GOOD["answer"]),
        "outcome": "sent",
    }


def test_the_handler_logs_only_the_type_of_an_error(monkeypatch, capsys):
    monkeypatch.setenv("TABLE", "t")
    monkeypatch.setenv("TOPIC_ARN", TOPIC)
    monkeypatch.setattr(report, "_clients", {"dynamodb": FakeDynamo(), "sns": FakeSns(fail=True)})
    got = report.handler(event(GOOD), None)
    assert got["statusCode"] == 500
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "secret" not in out and "Sofas" not in out


def test_kind_is_required():
    for bad in (None, "", "wrong", 1):
        status, body, *_ = run({**GOOD, "kind": bad})
        assert (status, body["reason"]) == (400, "bad_kind")


def test_other_needs_a_note_of_ten_characters():
    status, body, *_ = run({**GOOD, "kind": "other", "note": "  too short  "})
    assert (status, body["reason"]) == (400, "note_required")
    status, *_ = run({**GOOD, "kind": "other", "note": "0123456789"})
    assert status == 200


def test_the_note_is_optional_for_the_other_kinds():
    status, _, log, _, sns = run({**GOOD, "note": ""})
    assert status == 200 and "Note: (none)" in sns.sent[0]["Message"]
    assert log["note_len"] == 0


@pytest.mark.parametrize(
    ("field", "limit"),
    [("note", 500), ("question", 2000), ("answer", 8000), ("thread", 100), ("request", 100)],
)
def test_over_long_fields_are_refused(field, limit):
    status, *_ = run({**GOOD, field: "x" * limit})
    assert status == 200
    status, body, *_ = run({**GOOD, field: "x" * (limit + 1)})
    assert (status, body["reason"]) == (400, f"long_{field}")


def test_control_characters_are_dropped_and_ids_stay_on_one_line():
    *_, sns = run({**GOOD, "note": "a\x00b\r\nc", "request": "r-1\nSubject: x"})
    text = sns.sent[0]["Message"]
    assert "Note: ab\nc" in text
    assert "Request: r-1Subject: x" in text


def test_the_daily_cap_refuses_and_mails_nothing():
    status, body, log, dynamo, sns = run(GOOD, dynamo=FakeDynamo(cap_reached=True))
    assert (status, body["reason"]) == (429, "daily_cap") and sns.sent == []
    assert log["outcome"] == "daily_cap"


def test_the_counter_is_one_item_per_utc_day_with_an_expiry():
    *_, dynamo, _ = run(GOOD, cap=30)
    (call,) = dynamo.calls
    assert call["Key"] == {"session_id": {"S": "report-count#2026-12-08"}}
    assert call["ExpressionAttributeValues"][":cap"] == {"N": "30"}
    assert "reports < :cap" in call["ConditionExpression"]
    expires = int(call["ExpressionAttributeValues"][":exp"]["N"])
    assert expires == int(NOW.timestamp()) + 2 * 86400


def test_only_post_and_only_json():
    assert run(GOOD, method="GET")[0] == 405
    assert run("not json")[:2] == (400, {"ok": False, "reason": "not_json"})
    assert run("[1, 2]")[0] == 400
    assert run("x" * 40_000)[:2] == (413, {"ok": False, "reason": "too_large"})
    assert run(GOOD, b64=True)[0] == 200


def test_a_question_is_required():
    status, body, *_ = run({**GOOD, "question": "  "})
    assert (status, body["reason"]) == (400, "bad_question")


def test_an_unreadable_time_is_passed_on_as_sent():
    *_, sns = run({**GOOD, "time": "yesterday"})
    assert "Asked at: yesterday" in sns.sent[0]["Message"]


def test_the_page_offers_the_same_kinds_and_the_notice_cm_approved():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    offered = re.findall(r'<input type="radio" name="kind" value="(\w+)"> ([^<]+)</label>', page)
    assert offered == list(report.KINDS.items())
    assert (
        "This sends the question, the answer and your note to the project owner by email "
        "for review. Please don't include personal or confidential information."
    ) in page
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "const OTHER_NOTE_MIN = 10;" in js and report.OTHER_NOTE_MIN == 10
    assert 'maxlength="500"' in page and report.NOTE_MAX == 500


def test_a_question_typed_over_several_lines_reads_as_one_paragraph():
    body = {**GOOD, "question": "How did Sofas\ndo in Q4 2025\n  vs Q4 2024?"}
    *_, sns = run(body)
    text = sns.sent[0]["Message"]
    assert "Question:\nHow did Sofas do in Q4 2025 vs Q4 2024?\n\nAnswer (as shown" in text


def test_a_blank_line_in_the_question_stays_a_paragraph_break():
    assert report.one_paragraph("First part\nstill first\n\nSecond part") == (
        "First part still first\n\nSecond part"
    )
    assert report.one_paragraph("One line") == "One line"


def test_only_the_question_is_joined():
    body = {**GOOD, "question": "a\nb", "answer": "line one\nline two"}
    *_, sns = run(body)
    assert "line one\nline two" in sns.sent[0]["Message"]


UUID = "3f9c1a2b-6d0e-4c1f-9b7a-2e5d8c4f1a90"


def test_the_subject_ends_with_the_reference_the_page_showed():
    assert report.subject({"kind": "number", "request": UUID}) == (
        "[CI demo report] Wrong or unclear number - 3f9c1a2b"
    )
    for request in ("", "r-1", None, "3F9C1A2", "zz9c1a2b-0000"):
        assert report.subject({"kind": "number", "request": request}) == (
            "[CI demo report] Wrong or unclear number"
        )


@pytest.mark.parametrize("kind", list(report.KINDS))
def test_a_subject_with_a_reference_is_still_one_ascii_line(kind):
    s = report.subject({"kind": kind, "request": UUID})
    assert s.isascii() and "\n" not in s and len(s) <= 100


TABLE_ANSWER = (
    "Category: Sofas\n\nSofas net revenue fell **8.6%**.\n\n"
    "| Metric | Q4 2025 | Q4 2024 | Change |\n|---|---|---|---|\n"
    "| Net revenue | $4,118,240 | $4,506,910 | −8.6% |\n| Units | 804 | 779 | +3.2% |"
)


def test_the_readable_answer_has_no_marks_and_one_line_per_row():
    assert report.readable(TABLE_ANSWER) == (
        "Category: Sofas\n\nSofas net revenue fell 8.6%.\n\n"
        "- Net revenue — Q4 2025 $4,118,240 · Q4 2024 $4,506,910 · Change −8.6%\n"
        "- Units — Q4 2025 804 · Q4 2024 779 · Change +3.2%"
    )
    assert report.readable("No table here.") == "No table here."


def test_the_mail_reads_first_and_keeps_the_exact_answer_last():
    *_, sns = run({**GOOD, "answer": TABLE_ANSWER, "request": UUID})
    sent = sns.sent[0]
    text = sent["Message"]
    assert sent["Subject"].endswith(" - 3f9c1a2b")
    shown = text.index("Answer (as shown on the page):")
    ids = text.index("Request: " + UUID)
    exact = text.index("Answer (exact text from the model):")
    assert shown < ids < exact
    assert text[exact:].endswith(TABLE_ANSWER)
    assert "- Units — Q4 2025 804" in text[shown:ids]
