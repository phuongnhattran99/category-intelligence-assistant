"""Per-session turn cap and token counters (week3-plan §6).

A session is a thread: one item per thread_id in the sessions table, holding
turns, tokens_in, tokens_out, cost_usd, created_at and expires_at. The spend
circuit breaker of week 5 reads the counters; the turn cap works now.

The daily spend cap (week5-plan D4) is one more item in the same table, keyed
"daily-spend#<UTC date>" - "#" cannot appear in a thread id, so the keys never
meet - and only ever written with UpdateItem ADD, the action the app's role
already has: reading it is an ADD of 0 that returns the new value. It expires
three days after it is first written.

The cap is one conditional UpdateItem, so two instances serving the same thread
cannot both take its last turn. expires_at is a Number of epoch seconds - the
table's TTL attribute - and slides forward with every turn, like the
checkpoints' own `ttl`. TTL deletion is best-effort and can lag by days, so an
expired item that is still there counts as absent: the session starts over.

botocore is imported inside the DynamoDB methods only: the memory backend, the
default, never loads it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnGrant:
    """Whether a turn may run. `turns` counts this one when it is allowed."""

    allowed: bool
    turns: int
    max_turns: int


DAILY_TTL_SECONDS = 3 * 86_400


def daily_key(day: str) -> str:
    return f"daily-spend#{day}"


class Sessions(Protocol):
    async def begin_turn(self, session_id: str) -> TurnGrant: ...

    async def record_usage(self, session_id: str, usage: dict[str, Any]) -> None: ...

    async def daily_spend(self, day: str) -> float: ...

    async def add_daily_spend(self, day: str, cost_usd: float) -> None: ...


class MemorySessions:
    """The same rules in one process: tests, CI and local runs."""

    def __init__(
        self, max_turns: int, ttl_seconds: int, clock: Callable[[], float] = time.time
    ) -> None:
        self.max_turns, self.ttl_seconds, self._clock = max_turns, ttl_seconds, clock
        self.items: dict[str, dict[str, Any]] = {}
        self.daily: dict[str, float] = {}

    async def begin_turn(self, session_id: str) -> TurnGrant:
        now = int(self._clock())
        item = self.items.get(session_id)
        if item is None or item["expires_at"] <= now:
            item = {"turns": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
            item["created_at"], item["expires_at"] = now, now
        if item["turns"] >= self.max_turns:
            return TurnGrant(False, item["turns"], self.max_turns)
        item["turns"] += 1
        item["expires_at"] = now + self.ttl_seconds
        self.items[session_id] = item
        return TurnGrant(True, item["turns"], self.max_turns)

    async def record_usage(self, session_id: str, usage: dict[str, Any]) -> None:
        item = self.items.get(session_id)
        if item is None:
            return
        item["tokens_in"] += int(usage.get("input_tokens", 0))
        item["tokens_out"] += int(usage.get("output_tokens", 0))
        item["cost_usd"] += float(usage.get("cost_usd", 0.0))

    async def daily_spend(self, day: str) -> float:
        return self.daily.get(day, 0.0)

    async def add_daily_spend(self, day: str, cost_usd: float) -> None:
        self.daily[day] = self.daily.get(day, 0.0) + cost_usd


def _n(value: float | int) -> dict[str, str]:
    # Fixed-point text: str(7e-05) is exponent notation, which a DynamoDB
    # Number is not documented to accept.
    return {"N": f"{value:.8f}" if isinstance(value, float) else str(value)}


def _number(item: dict[str, Any], name: str) -> float:
    return float(item.get(name, {}).get("N", "0"))


def _condition_failed(exc: Exception) -> bool:
    return getattr(exc, "response", {}).get("Error", {}).get("Code") == (
        "ConditionalCheckFailedException"
    )


class DynamoDBSessions:
    """The sessions table Terraform creates (`ci-dev-sessions`, key session_id)."""

    def __init__(
        self,
        client: Any,
        table: str,
        max_turns: int,
        ttl_seconds: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._client, self.table = client, table
        self.max_turns, self.ttl_seconds, self._clock = max_turns, ttl_seconds, clock

    @classmethod
    def from_settings(cls, settings: Any) -> DynamoDBSessions:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "dynamodb",
            region_name=settings.aws_region,
            # On the request path of every turn: fail in seconds, not minutes.
            # total_max_attempts counts the first request (decisions log 16/11).
            config=Config(
                retries={"mode": "standard", "total_max_attempts": 3},
                connect_timeout=2,
                read_timeout=3,
            ),
        )
        return cls(
            client,
            settings.session_table,
            settings.max_turns_per_session,
            settings.state_ttl_seconds,
        )

    async def begin_turn(self, session_id: str) -> TurnGrant:
        return await asyncio.to_thread(self._begin, session_id, True)

    async def record_usage(self, session_id: str, usage: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record, session_id, usage)

    async def daily_spend(self, day: str) -> float:
        return await asyncio.to_thread(self._add_daily, day, 0.0)

    async def add_daily_spend(self, day: str, cost_usd: float) -> None:
        await asyncio.to_thread(self._add_daily, day, cost_usd)

    def _add_daily(self, day: str, cost_usd: float) -> float:
        response = self._client.update_item(
            TableName=self.table,
            Key={"session_id": {"S": daily_key(day)}},
            UpdateExpression="ADD #cost :cost SET #expires = if_not_exists(#expires, :expires)",
            ExpressionAttributeNames={"#cost": "cost_usd", "#expires": "expires_at"},
            ExpressionAttributeValues={
                ":cost": _n(float(cost_usd)),
                ":expires": _n(int(self._clock()) + DAILY_TTL_SECONDS),
            },
            ReturnValues="UPDATED_NEW",
        )
        return _number(response["Attributes"], "cost_usd")

    def _begin(self, session_id: str, retry: bool) -> TurnGrant:
        from botocore.exceptions import ClientError

        now = int(self._clock())
        key = {"session_id": {"S": session_id}}
        try:
            response = self._client.update_item(
                TableName=self.table,
                Key=key,
                UpdateExpression=(
                    "SET #turns = if_not_exists(#turns, :zero) + :one, #expires = :expires, "
                    "#created = if_not_exists(#created, :now)"
                ),
                # A new session, or a live one under the cap. An expired item
                # fails the condition too, and is started over below.
                ConditionExpression=(
                    "attribute_not_exists(#id) OR (#turns < :max AND #expires > :now)"
                ),
                ExpressionAttributeNames={
                    "#id": "session_id",
                    "#turns": "turns",
                    "#expires": "expires_at",
                    "#created": "created_at",
                },
                ExpressionAttributeValues={
                    ":zero": _n(0),
                    ":one": _n(1),
                    ":max": _n(self.max_turns),
                    ":now": _n(now),
                    ":expires": _n(now + self.ttl_seconds),
                },
                ReturnValues="UPDATED_NEW",
                # The item as it was, in the error: no second read to learn why.
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
            return TurnGrant(True, int(_number(response["Attributes"], "turns")), self.max_turns)
        except ClientError as exc:
            if not _condition_failed(exc):
                raise
            old = exc.response.get("Item", {})

        if _number(old, "expires_at") > now:
            return TurnGrant(False, int(_number(old, "turns")), self.max_turns)

        # Expired, and not yet deleted by TTL: start the session over - unless
        # another instance has just done so, in which case count against that.
        try:
            self._client.put_item(
                TableName=self.table,
                Item={
                    **key,
                    "turns": _n(1),
                    "tokens_in": _n(0),
                    "tokens_out": _n(0),
                    "cost_usd": _n(0),
                    "created_at": _n(now),
                    "expires_at": _n(now + self.ttl_seconds),
                },
                ConditionExpression="attribute_not_exists(#id) OR #expires <= :now",
                ExpressionAttributeNames={"#id": "session_id", "#expires": "expires_at"},
                ExpressionAttributeValues={":now": _n(now)},
            )
            return TurnGrant(True, 1, self.max_turns)
        except ClientError as exc:
            if not _condition_failed(exc) or not retry:
                raise
        return self._begin(session_id, retry=False)

    def _record(self, session_id: str, usage: dict[str, Any]) -> None:
        from botocore.exceptions import ClientError

        try:
            self._client.update_item(
                TableName=self.table,
                Key={"session_id": {"S": session_id}},
                UpdateExpression="ADD #in :in, #out :out, #cost :cost",
                # ADD on a missing item would create one with no expires_at,
                # which TTL would never delete.
                ConditionExpression="attribute_exists(#id)",
                ExpressionAttributeNames={
                    "#id": "session_id",
                    "#in": "tokens_in",
                    "#out": "tokens_out",
                    "#cost": "cost_usd",
                },
                ExpressionAttributeValues={
                    ":in": _n(int(usage.get("input_tokens", 0))),
                    ":out": _n(int(usage.get("output_tokens", 0))),
                    ":cost": _n(float(usage.get("cost_usd", 0.0))),
                },
            )
        except ClientError as exc:
            if not _condition_failed(exc):
                raise
            logger.warning(f"session {session_id} expired before its usage was recorded")
