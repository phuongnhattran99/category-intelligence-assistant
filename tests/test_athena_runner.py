"""AthenaRunner against a stub client: polling, reuse, failures. No AWS."""

import pytest

from app.tools.athena import AthenaQueryError, AthenaRunner

SQL = "-- a comment with a ? in it\nSELECT a FROM t WHERE b = ? AND c = ?"


class StubAthena:
    def __init__(self, states, pages=None, stats=None):
        self._states = list(states)
        self._pages = pages or [
            {
                "ResultSet": {
                    "ResultSetMetadata": {"ColumnInfo": [{"Name": "a"}]},
                    "Rows": [{"Data": [{"VarCharValue": "a"}]}, {"Data": [{"VarCharValue": "1"}]}],
                }
            }
        ]
        self._stats = stats or {"DataScannedInBytes": 2_300_000, "EngineExecutionTimeInMillis": 900}
        self.started, self.polls, self.stopped = [], 0, []

    def start_query_execution(self, **request):
        self.started.append(request)
        return {"QueryExecutionId": "qid-1"}

    def get_query_execution(self, QueryExecutionId):
        self.polls += 1
        state = self._states.pop(0) if len(self._states) > 1 else self._states[0]
        status = {"State": state}
        if state == "FAILED":
            status["StateChangeReason"] = "TYPE_MISMATCH: varchar(5)"
        return {"QueryExecution": {"Status": status, "Statistics": self._stats}}

    def get_paginator(self, name):
        assert name == "get_query_results"
        pages = self._pages

        class Paginator:
            def paginate(self, QueryExecutionId):
                return iter(pages)

        return Paginator()

    def stop_query_execution(self, QueryExecutionId):
        self.stopped.append(QueryExecutionId)


def runner(client, **kwargs):
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    made = AthenaRunner(client, database="db", workgroup="wg", sleep=sleep, **kwargs)
    made.sleeps = sleeps
    return made


@pytest.mark.asyncio
class TestRunner:
    async def test_request_binds_values_and_asks_for_reuse(self):
        client = StubAthena(["SUCCEEDED"])
        await runner(client).run(SQL, ["'Sofas'", "3"])
        request = client.started[0]
        assert request["QueryString"] == "SELECT a FROM t WHERE b = ? AND c = ?"
        assert request["ExecutionParameters"] == ["'Sofas'", "3"]
        assert request["QueryExecutionContext"] == {"Database": "db"}
        assert request["WorkGroup"] == "wg"
        assert request["ResultReuseConfiguration"] == {
            "ResultReuseByAgeConfiguration": {"Enabled": True, "MaxAgeInMinutes": 60}
        }

    async def test_no_parameters_sends_no_parameter_list(self):
        client = StubAthena(["SUCCEEDED"])
        await runner(client).run("SELECT 1", [])
        assert "ExecutionParameters" not in client.started[0]

    async def test_polls_fast_then_backs_off(self):
        client = StubAthena(["QUEUED"] + ["RUNNING"] * 5 + ["SUCCEEDED"])
        made = runner(client)
        await made.run("SELECT 1", [])
        assert made.sleeps[0] == pytest.approx(0.1)
        assert made.sleeps[1] == pytest.approx(0.15)
        assert max(made.sleeps) == pytest.approx(0.5)

    async def test_reads_rows_without_the_header_and_reports_reuse(self):
        stats = {"DataScannedInBytes": 0, "ResultReuseInformation": {"ReusedPreviousResult": True}}
        result = await runner(StubAthena(["SUCCEEDED"], stats=stats)).run("SELECT 1", [])
        assert result.columns == ["a"] and result.rows == [["1"]]
        assert result.reused is True and result.scanned_bytes == 0
        assert result.records() == [{"a": "1"}]

    async def test_reads_every_page(self):
        pages = [
            {
                "ResultSet": {
                    "ResultSetMetadata": {"ColumnInfo": [{"Name": "a"}]},
                    "Rows": [{"Data": [{"VarCharValue": "a"}]}, {"Data": [{"VarCharValue": "1"}]}],
                }
            },
            {"ResultSet": {"Rows": [{"Data": [{"VarCharValue": "2"}]}]}},
        ]
        result = await runner(StubAthena(["SUCCEEDED"], pages=pages)).run("SELECT 1", [])
        assert result.rows == [["1"], ["2"]]

    async def test_a_failed_query_raises_with_athena_s_reason(self):
        with pytest.raises(AthenaQueryError, match="TYPE_MISMATCH"):
            await runner(StubAthena(["FAILED"])).run("SELECT 1", [])

    async def test_a_slow_query_is_stopped(self):
        ticks = iter(range(100))
        client = StubAthena(["RUNNING"])
        made = runner(client, timeout_s=3, clock=lambda: next(ticks))
        with pytest.raises(AthenaQueryError, match="TIMEOUT"):
            await made.run("SELECT 1", [])
        assert client.stopped == ["qid-1"]

    async def test_a_parameter_count_mismatch_never_reaches_athena(self):
        client = StubAthena(["SUCCEEDED"])
        with pytest.raises(ValueError, match="2 placeholders, 1 parameters"):
            await runner(client).run(SQL, ["'Sofas'"])
        assert client.started == []

    async def test_reuse_can_be_turned_off(self):
        client = StubAthena(["SUCCEEDED"])
        await runner(client, reuse_minutes=0).run("SELECT 1", [])
        assert "ResultReuseConfiguration" not in client.started[0]
