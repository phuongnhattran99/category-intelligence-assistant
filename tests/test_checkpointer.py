"""The DynamoDB checkpointer as main.py builds it: D5's two settings, seen in
the requests the saver sends. No AWS: a recording client stands in for boto3.

Without ttl_seconds the saver writes no `ttl` attribute, and the table's TTL
setting silently has nothing to act on - the same kind of trap as the
`expires_at` name in week 2. This test is what notices if it comes back.
"""

import time

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.config import Settings
from app.llm.providers.fake import FakeProvider
from app.main import build_checkpointer

WEEK = 604_800


class RecordingClient:
    """Answers the five calls the saver makes as if the table were empty."""

    def __init__(self):
        self.calls = []

    def _record(self, name, kwargs, response):
        self.calls.append((name, kwargs))
        return response

    def query(self, **kwargs):
        return self._record("query", kwargs, {"Items": [], "Count": 0})

    def get_item(self, **kwargs):
        return self._record("get_item", kwargs, {})

    def put_item(self, **kwargs):
        return self._record("put_item", kwargs, {})

    def batch_get_item(self, **kwargs):
        return self._record("batch_get_item", kwargs, {"Responses": {}, "UnprocessedKeys": {}})

    def batch_write_item(self, **kwargs):
        return self._record("batch_write_item", kwargs, {"UnprocessedItems": {}})


class Session:
    def __init__(self, client):
        self._client = client
        self.asked = []

    def client(self, service, **kwargs):
        self.asked.append((service, kwargs))
        return self._client


def written_items(calls):
    for name, kwargs in calls:
        if name == "put_item":
            yield kwargs["Item"]
        if name == "batch_write_item":
            for requests in kwargs["RequestItems"].values():
                for request in requests:
                    if "PutRequest" in request:
                        yield request["PutRequest"]["Item"]


SETTINGS = Settings(_env_file=None, state_backend="dynamodb")


async def one_turn(durability=SETTINGS.checkpoint_durability):
    client = RecordingClient()
    session = Session(client)
    saver = build_checkpointer(SETTINGS, session=session)
    app = build_graph(FakeProvider(scripted="No data available.")).compile(checkpointer=saver)
    started = int(time.time())
    await app.ainvoke(
        {"question": "Why did revenue decline?"},
        {"configurable": {"thread_id": "t"}},
        durability=durability,
    )
    return started, client.calls, session.asked


@pytest.fixture
def turn():
    return one_turn


@pytest.mark.asyncio
async def test_every_item_written_carries_a_numeric_ttl_a_week_ahead(turn):
    started, calls, _ = await turn()
    items = list(written_items(calls))
    assert items, "the turn wrote nothing"
    for item in items:
        ttl = int(item["ttl"]["N"])
        assert started + WEEK <= ttl <= int(time.time()) + WEEK


@pytest.mark.asyncio
async def test_every_read_is_strongly_consistent(turn):
    _, calls, _ = await turn()
    reads = [kwargs for name, kwargs in calls if name in ("query", "get_item")]
    assert reads and all(r.get("ConsistentRead") is True for r in reads)


@pytest.mark.asyncio
async def test_the_table_and_region_come_from_settings(turn):
    _, calls, asked = await turn()
    assert {kwargs["TableName"] for name, kwargs in calls if "TableName" in kwargs} == {
        "ci-dev-checkpoints"
    }
    assert [service for service, _ in asked] == ["dynamodb"]
    assert asked[0][1]["region_name"] == "us-west-2"


@pytest.mark.asyncio
async def test_a_turn_is_written_once_as_it_ends():
    # The reason for durability="exit": LangGraph's default writes a checkpoint
    # after every step - nine for this turn, 96 items in all.
    def checkpoints(calls):
        return [
            kwargs
            for name, kwargs in calls
            if name == "put_item" and kwargs["Item"]["PK"]["S"].startswith("CHECKPOINT_")
        ]

    _, calls, _ = await one_turn()
    _, every_step, _ = await one_turn("async")
    assert len(checkpoints(calls)) == 1
    assert len(checkpoints(every_step)) > 5


def test_memory_is_the_default():
    assert isinstance(build_checkpointer(Settings(_env_file=None)), InMemorySaver)
