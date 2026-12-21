"""API surface tests, including the streaming contract.

The streaming assertions matter beyond correctness: hosting for this project is
unsettled, and these tests are what will tell us whether a candidate platform
buffers Server-Sent Events.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        name, payload = None, {}
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: "))
        if name:
            events.append((name, payload))
    return events


class TestSpikeProbe:
    """The transport probe that the hosting decision rests on.

    These tests pin the two properties that make it useful: it emits the
    events it promises, and it is not reachable in production.
    """

    def test_emits_the_requested_number_of_events(self, client):
        with client.stream("GET", "/spike?events=3&delay_ms=0") as response:
            body = "".join(response.iter_text())
        assert body.count("event: tick") == 3
        assert "event: done" in body

    def test_each_tick_reports_its_own_elapsed_time(self, client):
        # Without elapsed_ms in the payload a buffered stream is unreadable
        # after the fact: the client timestamps would all be identical.
        with client.stream("GET", "/spike?events=2&delay_ms=0") as response:
            body = "".join(response.iter_text())
        assert body.count("elapsed_ms") == 2

    def test_event_count_is_capped(self, client):
        with client.stream("GET", "/spike?events=9999&delay_ms=0") as response:
            body = "".join(response.iter_text())
        assert body.count("event: tick") == 60

    def test_absent_in_production(self, client):
        client.app.state.settings.environment = "prod"
        try:
            assert client.get("/spike").status_code == 404
        finally:
            client.app.state.settings.environment = "dev"


class TestProbes:
    def test_health_is_up(self, client):
        assert client.get("/health").json() == {"status": "ok"}

    def test_ready_reports_provider(self, client):
        body = client.get("/ready").json()
        assert body["status"] == "ready"
        assert body["provider"] == "fake"

    def test_request_id_is_echoed(self, client):
        r = client.get("/health", headers={"X-Request-ID": "abc-123"})
        assert r.headers["X-Request-ID"] == "abc-123"

    def test_request_id_is_generated_when_absent(self, client):
        assert client.get("/health").headers.get("X-Request-ID")


class TestValidation:
    def test_empty_question_rejected(self, client):
        assert client.post("/chat", json={"question": ""}).status_code == 422

    def test_oversized_question_rejected(self, client):
        assert client.post("/chat", json={"question": "x" * 2001}).status_code == 422

    def test_missing_field_rejected(self, client):
        assert client.post("/chat", json={}).status_code == 422


class TestStreaming:
    def test_start_event_precedes_work(self, client):
        r = client.post("/chat", json={"question": "Why did revenue decline?"})
        events = parse_sse(r.text)
        assert events[0][0] == "start"
        assert "thread_id" in events[0][1]

    def test_content_type_is_event_stream(self, client):
        r = client.post("/chat", json={"question": "Why did revenue decline?"})
        assert r.headers["content-type"].startswith("text/event-stream")

    def test_buffering_hint_header_present(self, client):
        r = client.post("/chat", json={"question": "Why did revenue decline?"})
        assert r.headers.get("X-Accel-Buffering") == "no"

    def test_node_events_expose_the_graph_path(self, client):
        # The trace view is built from these, so the node names are a contract.
        r = client.post("/chat", json={"question": "Why did revenue decline?"})
        nodes = [p["node"] for name, p in parse_sse(r.text) if name == "node"]
        assert "classify_intent" in nodes
        assert "validate" in nodes

    def test_refusal_short_circuits_the_graph(self, client):
        r = client.post("/chat", json={"question": "What will revenue be next quarter?"})
        events = parse_sse(r.text)
        nodes = [p["node"] for name, p in events if name == "node"]
        # Every turn starts with start_turn and ends with finalize (week3-plan §6);
        # a refusal runs nothing between them but the classifier.
        assert nodes == ["start_turn", "classify_intent", "finalize"], (
            "refusal must not reach generation"
        )

        answers = [p for name, p in events if name == "answer"]
        assert answers and "does not forecast" in answers[0]["text"]

    def test_stream_always_terminates_with_done(self, client):
        r = client.post("/chat", json={"question": "Why did revenue decline?"})
        assert parse_sse(r.text)[-1][0] == "done"

    def test_thread_id_is_honoured_when_supplied(self, client):
        r = client.post(
            "/chat", json={"question": "Why did revenue decline?", "thread_id": "fixed-1"}
        )
        assert parse_sse(r.text)[0][1]["thread_id"] == "fixed-1"
