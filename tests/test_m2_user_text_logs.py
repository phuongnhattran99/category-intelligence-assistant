"""On the public function no word a visitor typed reaches the logs: not as a
category name not found, not in the message of an error that ends the turn."""

import json
import traceback
from pathlib import Path

import pytest

from app.config import get_settings
from app.main import JsonFormatter, error_place, naming_record

ROOT = Path(__file__).resolve().parents[1]
NAME, PHONE = "Jonathan Quillfeather", "555-0142"
QUESTION = f"My customer {NAME}, phone {PHONE}, asked about Sofas. How did Sofas do in Q4 2025?"


class FailingGraph:
    """A graph that fails in the middle of a turn, with the question in its message,
    as a library error that quotes its input would."""

    def astream(self, state, *args, **kwargs):
        async def gen():
            yield {"classify_intent": {"intent": "data"}}
            raise ValueError(f"could not read input: {state['question']}")

        return gen()


@pytest.fixture
def public_client(monkeypatch, capsys):
    # capsys first: the app's log handler writes to the stdout it finds at start.
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setenv("LOG_USER_TEXT", "false")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            client.app.state.graph = FailingGraph()
            yield client
    finally:
        get_settings.cache_clear()


def test_a_failed_turn_on_the_public_function_logs_no_name_or_number(public_client, capsys, caplog):
    capsys.readouterr()
    with pytest.raises(RuntimeError) as raised:
        public_client.post("/chat", json={"question": QUESTION})
    out = capsys.readouterr()
    assert NAME not in out.out + out.err and PHONE not in out.out + out.err
    (record,) = [r for r in caplog.records if r.getMessage() == "chat stream failed"]
    line = json.loads(JsonFormatter().format(record))
    assert line["error"].startswith("ValueError at app/main.py:")
    assert NAME not in json.dumps(line) and PHONE not in json.dumps(line)
    assert record.exc_info is None
    # What the server prints for the error it receives has neither either.
    printed = "".join(traceback.format_exception(raised.value))
    assert NAME not in printed and PHONE not in printed
    assert raised.value.__cause__ is None


def test_the_place_names_the_type_and_the_line_never_the_message():
    try:
        raise ValueError(f"quoting {NAME}")
    except ValueError as exc:
        place = error_place(exc)
    assert place.startswith("ValueError at ") and NAME not in place


def test_names_not_found_are_counted_only_when_user_text_is_off():
    update = {"not_found": ["Recliners", "Love Seats"]}
    assert naming_record(update, names=False)["not_found_names"] == []
    assert naming_record(update, names=False)["not_found"] == 2
    assert naming_record(update)["not_found_names"] == ["Recliners", "Love Seats"]


def test_off_on_the_public_function_only():
    public = (ROOT / "infra" / "lambda.tf").read_text(encoding="utf-8")
    private = (ROOT / "infra" / "lambda_private.tf").read_text(encoding="utf-8")
    assert 'LOG_USER_TEXT = "false"' in public
    assert "LOG_USER_TEXT" not in private
    assert get_settings().log_user_text is True
