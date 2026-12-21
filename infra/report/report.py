"""The Report button's endpoint: one visitor report, mailed to the project owner.

Reached through CloudFront at /report (infra/report.tf). The page sends what the
visitor saw - the question, the answer, the thread and request ids, the time -
with the kind of problem they chose and an optional note. This function checks
the shape, counts the report against a daily cap in the public sessions table,
and publishes one plain-text message to an SNS topic whose only subscriber is
the owner's address. The subject line names the kind, so reports can be
filtered in the mailbox.

Nothing a visitor wrote is logged: a log line carries the request id, the kind,
the lengths and the outcome. No HTML is built from the report; SNS mails the
text as it is.

Runs in its own small Lambda with boto3 from the runtime; no dependencies.
"""

from __future__ import annotations

import base64
import json
import os
import re
from datetime import UTC, datetime, timedelta
from typing import Any

# The four kinds the page offers, in its order (CM, 08/12). The keys travel on
# the wire; the labels are what the owner reads.
KINDS = {
    "number": "Wrong or unclear number",
    "advice": "Looks like a forecast or advice",
    "understanding": "Didn't understand my question",
    "other": "Other",
}

NOTE_MAX = 500
OTHER_NOTE_MIN = 10
QUESTION_MAX = 2000  # the page's textarea maxlength
ANSWER_MAX = 8000
ID_MAX = 100
TIME_MAX = 40
BODY_MAX = 32_000
DAY_SECONDS = 86_400
VIETNAM = timedelta(hours=7)

SUBJECT_PREFIX = "[CI demo report]"

# Control characters other than tab and newline; carriage returns go too, so a
# report is one kind of line ending.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ONE_LINE = re.compile(r"[\x00-\x1f\x7f]")


class Rejected(Exception):
    """A report the function will not send; `reason` goes back to the page."""

    def __init__(self, reason: str, status: int = 400):
        super().__init__(reason)
        self.reason = reason
        self.status = status


def _text(value: Any, limit: int, *, one_line: bool = False, field: str) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise Rejected(f"bad_{field}")
    value = (_ONE_LINE if one_line else _CONTROL).sub("", value.replace("\r\n", "\n")).strip()
    if len(value) > limit:
        raise Rejected(f"long_{field}")
    return value


def parse(body: str) -> dict:
    """The report as the page sent it, checked; raises Rejected otherwise."""
    if len(body) > BODY_MAX:
        raise Rejected("too_large", 413)
    try:
        data = json.loads(body)
    except ValueError:
        raise Rejected("not_json") from None
    if not isinstance(data, dict):
        raise Rejected("not_json")
    kind = data.get("kind")
    if kind not in KINDS:
        raise Rejected("bad_kind")
    report = {
        "kind": kind,
        "note": _text(data.get("note"), NOTE_MAX, field="note"),
        "question": _text(data.get("question"), QUESTION_MAX, field="question"),
        "answer": _text(data.get("answer"), ANSWER_MAX, field="answer"),
        "thread": _text(data.get("thread"), ID_MAX, one_line=True, field="thread"),
        "request": _text(data.get("request"), ID_MAX, one_line=True, field="request"),
        "time": _text(data.get("time"), TIME_MAX, one_line=True, field="time"),
    }
    if kind == "other" and len(report["note"]) < OTHER_NOTE_MIN:
        raise Rejected("note_required")
    if not report["question"]:
        raise Rejected("bad_question")
    return report


def _times(asked: str) -> str:
    """'2026-12-08 04:24:51 UTC (11:24:51 in Vietnam)', or the text as sent."""
    try:
        at = datetime.fromisoformat(asked.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return asked or "-"
    return f"{at:%Y-%m-%d %H:%M:%S} UTC ({at + VIETNAM:%H:%M:%S} in Vietnam)"


REFERENCE = re.compile(r"[0-9a-f]{8}")


def reference(report: dict) -> str:
    """The reference the page shows after a send: the request ID's first eight
    hex characters, or "" when the request ID does not start with them."""
    found = REFERENCE.match(str(report.get("request") or "").lower())
    return found.group(0) if found else ""


def subject(report: dict) -> str:
    """ASCII, one line, under SNS's 100 characters; ends with the reference, so
    a visitor who quotes it finds the mail from the inbox list."""
    ref = reference(report)
    return f"{SUBJECT_PREFIX} {KINDS[report['kind']]}" + (f" - {ref}" if ref else "")


TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_RULE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def readable(answer: str) -> str:
    """The answer as the page shows it, in plain text: no ** marks, and each
    table row on one line, "Name - Column value · Column value", which reads on
    a phone where a pipe table wraps out of line. The exact text follows at the
    end of the mail."""
    lines = answer.replace("\r", "").split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if TABLE_ROW.match(lines[i]) and i + 1 < len(lines) and TABLE_RULE.match(lines[i + 1]):
            head = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            i += 2
            while i < len(lines) and TABLE_ROW.match(lines[i]):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rest = " · ".join(
                    f"{h} {v}" for h, v in zip(head[1:], cells[1:], strict=False) if v
                )
                out.append(f"- {cells[0]} — {rest}" if rest else f"- {cells[0]}")
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return re.sub(r"\*\*(.+?)\*\*", r"\1", "\n".join(out))


def one_paragraph(text: str) -> str:
    """The question as one paragraph: single line breaks become spaces, blank
    lines stay, so a question typed over several lines reads as one in the mail.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    return "\n\n".join(" ".join(p.split()) for p in paragraphs if p.strip())


def message(report: dict, received: datetime) -> str:
    return "\n".join(
        [
            "A visitor reported an answer of the Category Intelligence demo.",
            "",
            f"Kind: {KINDS[report['kind']]}",
            f"Note: {report['note'] or '(none)'}",
            "",
            "Question:",
            one_paragraph(report["question"]),
            "",
            "Answer (as shown on the page):",
            readable(report["answer"]) if report["answer"] else "(none)",
            "",
            f"Thread: {report['thread'] or '-'}",
            f"Request: {report['request'] or '-'}",
            f"Asked at: {_times(report['time'])}",
            f"Received: {_times(received.isoformat())}",
            "",
            "Answer (exact text from the model):",
            report["answer"] or "(none)",
        ]
    )


def count(dynamodb: Any, table: str, cap: int, now: datetime) -> bool:
    """Count one report against today's cap (UTC day); False when it is full."""
    day = now.strftime("%Y-%m-%d")
    try:
        dynamodb.update_item(
            TableName=table,
            Key={"session_id": {"S": f"report-count#{day}"}},
            UpdateExpression="ADD reports :one SET expires_at = if_not_exists(expires_at, :exp)",
            ConditionExpression="attribute_not_exists(reports) OR reports < :cap",
            ExpressionAttributeValues={
                ":one": {"N": "1"},
                ":cap": {"N": str(cap)},
                ":exp": {"N": str(int(now.timestamp()) + 2 * DAY_SECONDS)},
            },
        )
    except dynamodb.exceptions.ConditionalCheckFailedException:
        return False
    return True


def handle(
    event: dict, dynamodb: Any, sns: Any, *, table: str, topic: str, cap: int, now: datetime
) -> tuple[int, dict, dict]:
    """(status, body for the page, log line). Never raises on a visitor's input."""
    method = event.get("requestContext", {}).get("http", {}).get("method", "")
    if method != "POST":
        return 405, {"ok": False, "reason": "method"}, {"outcome": "method"}
    raw = event.get("body") or ""
    try:
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw).decode("utf-8")
        report = parse(raw)
    except Rejected as exc:
        return exc.status, {"ok": False, "reason": exc.reason}, {"outcome": exc.reason}
    except (ValueError, UnicodeDecodeError):
        return 400, {"ok": False, "reason": "not_json"}, {"outcome": "not_json"}
    log = {
        "request_id": report["request"],
        "kind": report["kind"],
        "note_len": len(report["note"]),
        "question_len": len(report["question"]),
        "answer_len": len(report["answer"]),
    }
    if not count(dynamodb, table, cap, now):
        return 429, {"ok": False, "reason": "daily_cap"}, {**log, "outcome": "daily_cap"}
    sns.publish(TopicArn=topic, Subject=subject(report), Message=message(report, now))
    return 200, {"ok": True}, {**log, "outcome": "sent"}


_clients: dict[str, Any] = {}


def handler(event, _context):
    import boto3

    if not _clients:
        _clients["dynamodb"] = boto3.client("dynamodb")
        _clients["sns"] = boto3.client("sns")
    try:
        status, body, log = handle(
            event,
            _clients["dynamodb"],
            _clients["sns"],
            table=os.environ["TABLE"],
            topic=os.environ["TOPIC_ARN"],
            cap=int(os.environ.get("DAILY_CAP", "30")),
            now=datetime.now(UTC),
        )
    except Exception as exc:  # noqa: BLE001 - the type only: a message could hold report text
        status, body, log = 500, {"ok": False, "reason": "error"}, {"outcome": type(exc).__name__}
    print(json.dumps({"msg": "report", **log}))
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json", "cache-control": "no-store"},
        "body": json.dumps(body),
    }
