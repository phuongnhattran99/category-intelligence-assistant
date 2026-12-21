"""The demo's daily spend cap (week5-plan D4): refused before the model, counted after it."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import boto3
import pytest
from botocore import UNSIGNED
from botocore.config import Config
from botocore.stub import Stubber
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app import main
from app.agent.graph import build_graph
from app.config import Settings
from app.llm.provider import EventType
from app.llm.providers.fake import FakeProvider
from app.sessions import DAILY_TTL_SECONDS, DynamoDBSessions, MemorySessions, daily_key

NOW = 1_800_000_000
TODAY = datetime.now(UTC).date().isoformat()


class Counting(FakeProvider):
    def __init__(self):
        super().__init__(scripted="No data available.")
        self.streams = 0

    async def stream(self, messages, **kwargs):
        self.streams += 1
        async for event in super().stream(messages, **kwargs):
            if event.type is EventType.USAGE:
                event.data["cost_usd"] = 0.001  # the fake costs nothing; the cap needs a cost
            yield event


@pytest.fixture
def chat(monkeypatch):
    provider = Counting()
    graph = build_graph(provider).compile(checkpointer=InMemorySaver())
    sessions = MemorySessions(max_turns=5, ttl_seconds=3600)
    state = main.app.state
    monkeypatch.setattr(state, "graph", graph, raising=False)
    monkeypatch.setattr(state, "sessions", sessions, raising=False)
    monkeypatch.setattr(state, "settings", SimpleNamespace(daily_cost_cap_usd=1.0), raising=False)
    client = TestClient(main.app)

    def post(question="Why did revenue decline?", thread_id="t"):
        body = client.post("/chat", json={"question": question, "thread_id": thread_id}).text
        return [
            (c.split("\n")[0].removeprefix("event: "), json.loads(c.split("data: ", 1)[1]))
            for c in body.strip().split("\n\n")
        ]

    return post, provider, sessions, state


def names(events):
    return [n for n, _ in events if n != "node"]


def test_under_the_cap_the_turn_runs_and_its_cost_is_counted(chat):
    post, provider, sessions, _ = chat
    sessions.daily[TODAY] = 0.5
    events = post()
    assert "answer" in names(events) and provider.streams == 1
    assert dict(events)["usage"]["cost_usd"] == pytest.approx(0.001)
    assert sessions.daily[TODAY] == pytest.approx(0.501)


def test_at_the_cap_no_model_is_called_and_no_turn_is_used(chat):
    post, provider, sessions, _ = chat
    sessions.daily[TODAY] = 1.0
    events = post()
    assert names(events) == ["start", "limit", "done"]
    limit = dict(events)["limit"]
    assert limit["reason"] == "daily_budget" and limit["message"] == main.BUDGET_MESSAGE
    assert provider.streams == 0
    assert "t" not in sessions.items  # the session's questions are untouched


def test_the_budget_message_word_for_word():
    assert main.BUDGET_MESSAGE == (
        "The demo has used today's budget for model calls. It resets at 00:00 UTC "
        "(07:00 in Vietnam); please come back after that."
    )


def test_an_unreadable_spend_refuses_the_turn(chat):
    post, provider, sessions, _ = chat

    async def broken(day):
        raise RuntimeError("DynamoDB is down")

    sessions.daily_spend = broken
    assert names(post()) == ["start", "limit", "done"]
    assert provider.streams == 0


def test_without_a_cap_nothing_is_read_or_counted(chat):
    post, provider, sessions, state = chat
    state.settings = SimpleNamespace(daily_cost_cap_usd=None)
    sessions.daily[TODAY] = 99.0
    assert "answer" in names(post())
    assert sessions.daily == {TODAY: 99.0}


def test_the_turn_cap_says_which_limit(chat):
    post, _, sessions, _ = chat
    sessions.max_turns = 1
    post()
    assert dict(post())["limit"]["reason"] == "turns"


def test_the_setting_reads_the_environment(monkeypatch):
    monkeypatch.setenv("DAILY_COST_CAP_USD", "0.000001")
    assert Settings(_env_file=None).daily_cost_cap_usd == pytest.approx(1e-6)
    monkeypatch.delenv("DAILY_COST_CAP_USD")
    assert Settings(_env_file=None).daily_cost_cap_usd is None


@pytest.mark.asyncio
async def test_dynamodb_reads_and_adds_with_update_item_only():
    client = boto3.client(
        "dynamodb", region_name="us-west-2", config=Config(signature_version=UNSIGNED)
    )
    sessions = DynamoDBSessions(client, "ci-dev-sessions", 10, 7 * 86_400, clock=lambda: NOW)
    stub = Stubber(client)

    def expected(cost):
        return {
            "TableName": "ci-dev-sessions",
            "Key": {"session_id": {"S": "daily-spend#2026-11-27"}},
            "UpdateExpression": "ADD #cost :cost SET #expires = if_not_exists(#expires, :expires)",
            "ExpressionAttributeNames": {"#cost": "cost_usd", "#expires": "expires_at"},
            "ExpressionAttributeValues": {
                ":cost": {"N": cost},
                ":expires": {"N": str(NOW + DAILY_TTL_SECONDS)},
            },
            "ReturnValues": "UPDATED_NEW",
        }

    stub.add_response(
        "update_item", {"Attributes": {"cost_usd": {"N": "0.42"}}}, expected("0.00000000")
    )
    stub.add_response(
        "update_item", {"Attributes": {"cost_usd": {"N": "0.43"}}}, expected("0.01000000")
    )
    with stub:
        assert await sessions.daily_spend("2026-11-27") == pytest.approx(0.42)
        await sessions.add_daily_spend("2026-11-27", 0.01)
    stub.assert_no_pending_responses()


def test_the_daily_key_can_never_be_a_thread_id():
    with pytest.raises(ValueError):
        main.ChatRequest(question="Why?", thread_id=daily_key("2026-11-27"))
