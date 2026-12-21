"""/chat with a checkpointer and a session store: one thread, several turns.

The app is set up by hand rather than through lifespan, so a local .env that
names a real provider can never make this test call a model.
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app import main
from app.agent.graph import build_graph
from app.llm.providers.fake import FakeProvider
from app.sessions import MemorySessions


class CountingSaver(InMemorySaver):
    def __init__(self):
        super().__init__()
        self.checkpoints = 0

    async def aput(self, *args, **kwargs):
        self.checkpoints += 1
        return await super().aput(*args, **kwargs)


@pytest.fixture
def chat(monkeypatch):
    graph = build_graph(FakeProvider(scripted="No data available.")).compile(
        checkpointer=CountingSaver()
    )
    sessions = MemorySessions(max_turns=2, ttl_seconds=3600)
    monkeypatch.setattr(main.app.state, "graph", graph, raising=False)
    monkeypatch.setattr(main.app.state, "sessions", sessions, raising=False)
    client = TestClient(main.app)

    def post(question, thread_id="t"):
        body = client.post("/chat", json={"question": question, "thread_id": thread_id}).text
        return [
            (
                chunk.split("\n")[0].removeprefix("event: "),
                json.loads(chunk.split("data: ", 1)[1]),
            )
            for chunk in body.strip().split("\n\n")
        ]

    return post, graph, sessions


def names(events):
    return [name for name, _ in events if name != "node"]


def test_a_turn_sends_one_answer_then_its_usage(chat):
    post, _, _ = chat
    events = post("Why did revenue decline?")
    assert names(events) == ["start", "answer", "usage", "done"]
    usage = dict(events)["usage"]
    assert usage["model_calls"] == 1 and usage["input_tokens"] > 0


def test_a_turn_is_checkpointed_once(chat):
    # /chat runs the graph with durability "exit" (app/config.py): one write
    # as the turn ends, not one per step.
    post, graph, _ = chat
    post("Why did revenue decline?")
    assert graph.checkpointer.checkpoints == 1


def test_the_thread_is_a_conversation(chat):
    post, graph, _ = chat
    post("Why did revenue decline?")
    post("What about pricing?")
    state = asyncio.run(graph.aget_state({"configurable": {"thread_id": "t"}}))
    assert [m.type for m in state.values["messages"]] == ["human", "ai", "human", "ai"]


def test_the_turn_after_the_cap_never_reaches_the_graph(chat):
    post, graph, sessions = chat
    post("Why did revenue decline?")
    post("Why did revenue decline?")
    events = post("Why did revenue decline?")
    assert names(events) == ["start", "limit", "done"]
    assert dict(events)["limit"]["turns"] == 2
    state = asyncio.run(graph.aget_state({"configurable": {"thread_id": "t"}}))
    assert len(state.values["messages"]) == 4  # two turns, not three
    assert sessions.items["t"]["tokens_in"] > 0


@pytest.mark.parametrize("thread_id", ["x" * 129, "a b", "../t", ""])
def test_thread_ids_are_kept_to_safe_keys(thread_id):
    client = TestClient(main.app)
    response = client.post("/chat", json={"question": "Why?", "thread_id": thread_id})
    assert response.status_code == 422


def test_a_new_thread_is_a_new_session(chat):
    post, _, _ = chat
    for _ in range(2):
        post("Why did revenue decline?", thread_id="a")
    assert "answer" in names(post("Why did revenue decline?", thread_id="b"))


def test_ready_names_the_process_so_a_restart_can_be_seen():
    seen = []
    for _ in range(2):
        with TestClient(main.app) as client:
            seen.append(client.get("/ready").json()["instance"])
    assert seen[0] and seen[1] and seen[0] != seen[1]
