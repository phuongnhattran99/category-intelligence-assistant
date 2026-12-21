"""Run one parameterised Athena query from inside a request.

Unlike the ingest helper, which polls once a second and suits batch jobs, this
polls every 100 ms and backs off to 500 ms: at one second a poll could add up
to a second to every answer (week3-plan.md §3.2). Result reuse is on, keyed by
the query text and its parameter values (measured 16/11), so a carried-over
query from the previous turn costs no scan.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config

logger = logging.getLogger(__name__)

DONE = ("SUCCEEDED", "FAILED", "CANCELLED")


class AthenaQueryError(RuntimeError):
    def __init__(self, query_id: str | None, state: str, reason: str) -> None:
        super().__init__(f"{query_id or 'not started'} {state}: {reason}")
        self.query_id, self.state, self.reason = query_id, state, reason


@dataclass
class AthenaResult:
    query_id: str
    columns: list[str]
    rows: list[list[str | None]]
    scanned_bytes: int
    reused: bool
    engine_ms: int | None
    wall_s: float

    def records(self) -> list[dict[str, str | None]]:
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


def strip_comments(sql: str) -> str:
    """Drop whole-line comments, so a `?` in prose is never counted as a parameter."""
    return "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))


def make_athena_client(region: str):
    # Athena calls are control-plane requests, safe to retry; three attempts in
    # total (`total_max_attempts`, not `max_attempts`: decisions log, 16/11).
    config = Config(
        connect_timeout=3,
        read_timeout=10,
        retries={"mode": "standard", "total_max_attempts": 3},
    )
    return boto3.session.Session().client("athena", region_name=region, config=config)


class AthenaRunner:
    def __init__(
        self,
        client: Any,
        *,
        database: str,
        workgroup: str,
        reuse_minutes: int = 60,
        timeout_s: float = 30.0,
        first_poll_s: float = 0.1,
        max_poll_s: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self.database, self.workgroup = database, workgroup
        self.reuse_minutes = reuse_minutes
        self.timeout_s = timeout_s
        self._first_poll_s, self._max_poll_s = first_poll_s, max_poll_s
        self._sleep, self._clock = sleep, clock

    async def run(self, sql: str, params: list[str]) -> AthenaResult:
        sql = strip_comments(sql).strip()
        if sql.count("?") != len(params):
            # Fail before Athena does: a shifted parameter would bind a date
            # where a category belongs and return a plausible wrong answer.
            raise ValueError(f"{sql.count('?')} placeholders, {len(params)} parameters")
        request: dict[str, Any] = {
            "QueryString": sql,
            "QueryExecutionContext": {"Database": self.database},
            "WorkGroup": self.workgroup,
        }
        if params:
            request["ExecutionParameters"] = params
        if self.reuse_minutes:
            request["ResultReuseConfiguration"] = {
                "ResultReuseByAgeConfiguration": {
                    "Enabled": True,
                    "MaxAgeInMinutes": self.reuse_minutes,
                }
            }

        started = self._clock()
        response = await asyncio.to_thread(self._client.start_query_execution, **request)
        query_id = response["QueryExecutionId"]
        delay = self._first_poll_s
        while True:
            execution = (
                await asyncio.to_thread(self._client.get_query_execution, QueryExecutionId=query_id)
            )["QueryExecution"]
            state = execution["Status"]["State"]
            if state in DONE:
                break
            if self._clock() - started > self.timeout_s:
                await self._stop(query_id)
                raise AthenaQueryError(
                    query_id, "TIMEOUT", f"still {state} after {self.timeout_s}s"
                )
            await self._sleep(delay)
            delay = min(delay * 1.5, self._max_poll_s)

        if state != "SUCCEEDED":
            reason = execution["Status"].get("StateChangeReason", "no reason given")
            raise AthenaQueryError(query_id, state, reason)

        columns, rows = await asyncio.to_thread(self._fetch, query_id)
        stats = execution.get("Statistics", {})
        return AthenaResult(
            query_id=query_id,
            columns=columns,
            rows=rows,
            scanned_bytes=int(stats.get("DataScannedInBytes", 0)),
            reused=bool(stats.get("ResultReuseInformation", {}).get("ReusedPreviousResult")),
            engine_ms=stats.get("EngineExecutionTimeInMillis"),
            wall_s=self._clock() - started,
        )

    def _fetch(self, query_id: str) -> tuple[list[str], list[list[str | None]]]:
        columns: list[str] = []
        rows: list[list[str | None]] = []
        paginator = self._client.get_paginator("get_query_results")
        for page in paginator.paginate(QueryExecutionId=query_id):
            result_set = page["ResultSet"]
            if not columns:
                columns = [
                    c["Name"] for c in result_set.get("ResultSetMetadata", {}).get("ColumnInfo", [])
                ]
            rows.extend([d.get("VarCharValue") for d in r["Data"]] for r in result_set["Rows"])
        if columns and rows and rows[0] == columns:
            rows = rows[1:]  # a SELECT repeats its header as the first row
        return columns, rows

    async def _stop(self, query_id: str) -> None:
        try:
            await asyncio.to_thread(self._client.stop_query_execution, QueryExecutionId=query_id)
        except Exception:  # noqa: BLE001 - the timeout is the error worth reporting
            logger.warning(f"could not stop Athena query {query_id}", exc_info=True)
