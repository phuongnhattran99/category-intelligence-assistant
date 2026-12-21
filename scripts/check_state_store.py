"""Check the two state tables on DynamoDB: checkpoints and sessions.

What the offline tests cannot show, because DynamoDB itself evaluates it:

  checkpoints  a thread written by one saver is read back by a new one (a
               restart, or another Lambda instance); every item carries `ttl`
               as a Number about a week ahead - milestone check 5 of
               week3-plan §2; durability "exit" against LangGraph's default,
               timed per turn.
  sessions     the conditional update caps turns; an expired item that TTL
               has not deleted yet starts over; usage adds up; `expires_at` is
               a Number.

No model: FakeProvider answers. A few hundred DynamoDB requests, fractions of a
cent. Every item it writes is deleted at the end. Runs with your credentials,
not the role's: scripts/check_role_policy.py covers the role.

    uv run python scripts/check_state_store.py
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
import uuid
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.graph import build_graph  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.providers.fake import FakeProvider  # noqa: E402
from app.main import build_checkpointer  # noqa: E402
from app.sessions import DynamoDBSessions  # noqa: E402

QUESTIONS = ["Why did Sofas revenue decline?", "What about pricing?", "And inventory?"]
TIMED_TURNS = 5


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.failures += not ok
        print(f"  [{'ok' if ok else 'FAIL'}] {name}{f' - {detail}' if detail else ''}")


def compile_app(settings):
    saver = build_checkpointer(settings)
    graph = build_graph(FakeProvider(scripted="No data available."))
    return saver, graph.compile(checkpointer=saver)


async def checkpoints(settings, client, report: Report) -> list[str]:
    print(f"\ncheckpoints: {settings.checkpoint_table}")
    thread = f"check-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread}}
    _, app = compile_app(settings)
    for question in QUESTIONS[:2]:
        await app.ainvoke({"question": question}, config, durability="exit")

    # A new saver and a new compiled graph: what a restarted process sees.
    _, fresh = compile_app(settings)
    state = await fresh.aget_state(config)
    kinds = [m.type for m in state.values.get("messages", [])]
    report.check(
        "a new saver reads the thread back", kinds == ["human", "ai"] * 2, f"messages {kinds}"
    )
    await fresh.ainvoke({"question": QUESTIONS[2]}, config, durability="exit")
    after = await fresh.aget_state(config)
    report.check(
        "and continues it",
        len(after.values["messages"]) == 6,
        f"{len(after.values['messages'])} messages",
    )

    now = time.time()
    items = client.query(
        TableName=settings.checkpoint_table,
        KeyConditionExpression="PK = :pk",
        ExpressionAttributeValues={":pk": {"S": f"CHECKPOINT_{thread}"}},
        ConsistentRead=True,
    )["Items"]
    ttls = [item.get("ttl", {}) for item in items]
    report.check(
        "every checkpoint item has ttl as a Number",
        bool(items) and all(set(t) == {"N"} for t in ttls),
        f"{len(items)} items, types {sorted({next(iter(t), 'missing') for t in ttls})}",
    )
    ahead = [(float(t["N"]) - now) / 86_400 for t in ttls if "N" in t]
    week = settings.state_ttl_seconds / 86_400
    report.check(
        "about a week ahead",
        bool(ahead) and all(week - 0.01 <= days <= week + 0.01 for days in ahead),
        f"{min(ahead, default=0):.3f} to {max(ahead, default=0):.3f} days",
    )
    return [thread]


async def durability(settings) -> list[str]:
    print(f"\ndurability: {TIMED_TURNS} turns each, one thread per mode, timed from here")
    threads = []
    for mode in ("exit", "async"):
        thread = f"check-{mode}-{uuid.uuid4().hex[:8]}"
        threads.append(thread)
        _, app = compile_app(settings)
        config = {"configurable": {"thread_id": thread}}
        seconds = []
        for i in range(TIMED_TURNS):
            started = time.perf_counter()
            await app.ainvoke({"question": QUESTIONS[i % 3]}, config, durability=mode)
            seconds.append(time.perf_counter() - started)
        print(
            f"  {mode:5s}  median {statistics.median(seconds) * 1000:.0f} ms per turn, "
            f"max {max(seconds) * 1000:.0f} ms"
        )
    return threads


async def sessions(settings, client, report: Report) -> list[str]:
    print(f"\nsessions: {settings.session_table}")
    store = DynamoDBSessions(client, settings.session_table, 2, settings.state_ttl_seconds)
    sid = f"check-{uuid.uuid4().hex[:8]}"
    grants, seconds = [], []
    for _ in range(3):
        started = time.perf_counter()
        grants.append(await store.begin_turn(sid))
        seconds.append(time.perf_counter() - started)
    got = [(g.allowed, g.turns) for g in grants]
    report.check(
        "cap of 2: allowed, allowed, refused",
        got == [(True, 1), (True, 2), (False, 2)],
        f"{got}; median {statistics.median(seconds) * 1000:.0f} ms per call from here",
    )

    await store.record_usage(sid, {"input_tokens": 1500, "output_tokens": 200, "cost_usd": 3e-4})
    await store.record_usage(sid, {"input_tokens": 1500, "output_tokens": 200, "cost_usd": 3e-4})
    item = client.get_item(
        TableName=settings.session_table, Key={"session_id": {"S": sid}}, ConsistentRead=True
    )["Item"]
    report.check(
        "usage adds up",
        (item["tokens_in"]["N"], item["tokens_out"]["N"]) == ("3000", "400")
        and abs(float(item["cost_usd"]["N"]) - 6e-4) < 1e-9,
        f"tokens {item['tokens_in']['N']}/{item['tokens_out']['N']}, cost {item['cost_usd']['N']}",
    )
    ahead = (float(item["expires_at"]["N"]) - time.time()) / 86_400
    report.check(
        "expires_at is a Number about a week ahead",
        set(item["expires_at"]) == {"N"}
        and abs(ahead - settings.state_ttl_seconds / 86_400) < 0.01,
        f"{ahead:.3f} days",
    )

    # As TTL leaves it: past its time, not yet deleted.
    expired = f"check-{uuid.uuid4().hex[:8]}"
    client.put_item(
        TableName=settings.session_table,
        Item={
            "session_id": {"S": expired},
            "turns": {"N": "9"},
            "expires_at": {"N": str(int(time.time()) - 10)},
        },
    )
    grant = await store.begin_turn(expired)
    report.check(
        "an expired item starts over", (grant.allowed, grant.turns) == (True, 1), str(grant)
    )
    return [sid, expired]


async def main() -> int:
    settings = get_settings().model_copy(update={"state_backend": "dynamodb"})
    client = boto3.client("dynamodb", region_name=settings.aws_region)
    report = Report()
    threads, session_ids = [], []
    try:
        threads += await checkpoints(settings, client, report)
        threads += await durability(settings)
        session_ids += await sessions(settings, client, report)
    finally:
        saver = build_checkpointer(settings)
        for thread in threads:
            await saver.adelete_thread(thread)
        for sid in session_ids:
            client.delete_item(TableName=settings.session_table, Key={"session_id": {"S": sid}})
        print(f"\ncleaned up {len(threads)} threads and {len(session_ids)} sessions")
    print(f"\n{'PASS' if report.failures == 0 else f'{report.failures} check(s) failed'}")
    return 0 if report.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
