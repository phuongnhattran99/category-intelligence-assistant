"""The intent check's counts reach CloudWatch as a field of the log line, which the
alarm's metric filters read (infra/alarms.tf)."""

import json
import logging
import re
from pathlib import Path

from app.main import INTENT_LOG_PREFIX, JsonFormatter, intent_record

ALARMS = (Path(__file__).resolve().parents[1] / "infra" / "alarms.tf").read_text(encoding="utf-8")


def _line(**extra):
    record = logging.LogRecord("app.main", logging.INFO, __file__, 1, "msg", None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    return json.loads(JsonFormatter().format(record))


def test_the_counts_are_a_field_of_their_own():
    counts = intent_record({"intent_checked": 1, "intent_error": 1})
    line = _line(request_id="r", intent=counts)
    assert line["intent"] == {
        "checked": 1,
        "refused": 0,
        "error": 1,
        "split": 0,
        "type_mismatch": 0,
    }


def test_other_lines_have_no_intent_field():
    assert "intent" not in _line(request_id="r")


def test_the_filters_read_fields_the_line_has():
    fields = set(re.findall(r"\$\.intent\.(\w+) = 1", ALARMS))
    assert fields == {"checked", "error"} and fields <= set(intent_record({}))


def test_the_alarm_is_the_one_agreed():
    assert "threshold           = 2" in ALARMS and "checked >= 20" in ALARMS
    assert 'treat_missing_data = "notBreaching"' in ALARMS
    assert "period      = 86400" in ALARMS
    assert "endpoint  = var.alert_email" in ALARMS and "@" not in ALARMS


def test_every_turn_logs_its_line_with_the_field(capsys):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        capsys.readouterr()
        client.post("/chat", json={"question": "Forecast Sofas revenue next quarter"})
        client.post("/chat", json={"question": "How did Sofas do in Q4 2025?"})
        lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    intent = [x for x in lines if x.get("msg", "").startswith(INTENT_LOG_PREFIX)]
    assert len(intent) == 2 and all(x["intent"]["checked"] == 0 for x in intent)
