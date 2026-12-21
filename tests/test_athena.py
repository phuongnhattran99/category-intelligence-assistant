"""Tests for the Athena runner and the table definitions it runs."""

from __future__ import annotations

import re

import pytest

from ingest import assumptions as A
from ingest.athena import (
    BENCHMARKS,
    TABLES,
    QueryFailed,
    compare,
    create_tables,
    execute,
    main,
    render,
)


class FakeAthena:
    """Answers every query with the next scripted outcome."""

    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [])
        self.queries = []

    def start_query_execution(self, QueryString, QueryExecutionContext, WorkGroup):
        self.queries.append((QueryString, QueryExecutionContext["Database"], WorkGroup))
        return {"QueryExecutionId": f"q{len(self.queries)}"}

    def _outcome(self):
        return self.outcomes[len(self.queries) - 1] if self.outcomes else ("SUCCEEDED", [], [])

    def get_query_execution(self, QueryExecutionId):
        state, _, _ = self._outcome()
        status = {"State": state}
        if state == "FAILED":
            status["StateChangeReason"] = "SYNTAX_ERROR: line 1:1"
        return {
            "QueryExecution": {"Status": status, "Statistics": {"DataScannedInBytes": 2_000_000}}
        }

    def get_paginator(self, name):
        _, columns, rows = self._outcome()

        class Pages:
            def paginate(self, QueryExecutionId):
                data = [columns, *rows] if columns else rows
                yield {
                    "ResultSet": {
                        "ResultSetMetadata": {"ColumnInfo": [{"Name": c} for c in columns]},
                        "Rows": [{"Data": [{"VarCharValue": v} for v in r]} for r in data],
                    }
                }

        return Pages()


def test_render_drops_comment_lines_and_fills_the_bucket():
    sql = "-- note {{bucket}}\nCREATE TABLE x LOCATION 's3://{{bucket}}/x/';\n"
    assert render(sql, "b-123") == "CREATE TABLE x LOCATION 's3://b-123/x/'"
    with pytest.raises(ValueError, match="--bucket"):
        render(sql, None)


def test_a_select_drops_the_header_row_and_reports_the_scan():
    client = FakeAthena([("SUCCEEDED", ["year", "aov"], [["2025", "312.0"]])])
    result = execute(client, "SELECT 1", "db", "wg")
    assert result.columns == ["year", "aov"] and result.rows == [["2025", "312.0"]]
    assert result.scanned_bytes == 2_000_000
    assert client.queries == [("SELECT 1", "db", "wg")]


def test_a_failed_query_raises_with_athenas_reason():
    with pytest.raises(QueryFailed, match="SYNTAX_ERROR"):
        execute(FakeAthena([("FAILED", [], [])]), "SELEC 1", "db", "wg")


def test_a_query_that_never_finishes_times_out():
    ticks = iter(range(0, 1000, 10))
    with pytest.raises(QueryFailed, match="still RUNNING"):
        execute(
            FakeAthena([("RUNNING", [], [])]),
            "SELECT 1",
            "db",
            "wg",
            sleep=lambda _: None,
            clock=lambda: next(ticks),
        )


def test_create_replaces_each_table_and_leaves_no_placeholder():
    client = FakeAthena()
    create_tables(client, "ci-dev-data-1", "db", "wg", replace=True, log=lambda _: None)
    statements = [q for q, _, _ in client.queries]
    tables = sorted(p.stem for p in TABLES.glob("*.sql"))
    assert tables == ["dim_product", "fact_inventory", "fact_sales"]
    assert statements[0::2] == [f"DROP TABLE IF EXISTS `{t}`" for t in tables]
    assert all(
        "{{bucket}}" not in s and "s3://ci-dev-data-1/curated/" in s for s in statements[1::2]
    )


def ddl_columns(table: str) -> list[str]:
    body = render((TABLES / f"{table}.sql").read_text(), "b")
    columns = body.split("(", 1)[1].split("\n)", 1)[0]
    return [line.split()[0] for line in columns.strip().splitlines()]


@pytest.mark.parametrize(
    ("table", "parquet_columns"),
    [
        (
            "fact_sales",
            [
                "order_id",
                "order_date",
                "product_id",
                "store_id",
                "units",
                "revenue",
                "cost",
                "promo_flag",
            ],
        ),
        ("fact_inventory", ["product_id", "snapshot_date", "units_on_hand", "units_on_order"]),
        (
            "dim_product",
            [
                "product_id",
                "product_name",
                "product_class",
                "category_path",
                "category_l1",
                "category_l2",
                "category_l3",
                "list_price",
                "unit_cost",
                "average_rating",
                "review_count",
            ],
        ),
    ],
)
def test_ddl_columns_match_the_files_the_generator_writes(table, parquet_columns):
    # Parquet columns are matched by name, so a renamed column reads as NULL
    # without any error. The generator's column lists are repeated here on
    # purpose: a change on either side fails this test.
    assert ddl_columns(table) == parquet_columns


def test_partition_projection_covers_every_target_year():
    for table in ("fact_sales", "fact_inventory"):
        sql = (TABLES / f"{table}.sql").read_text()
        low, high = map(int, re.search(r"'projection\.year\.range' = '(\d+),(\d+)'", sql).groups())
        assert (low, high) == (min(A.TARGETS), max(A.TARGETS))


def benchmark_row(year, **overrides):
    target = A.TARGETS[year]
    row = {
        "year": year,
        "lines": 100.0,
        "orders": 90.0,
        "revenue": 1000.0,
        "cost": 0.0,
        "gross_margin": target.gross_margin,
        "aov": float(target.average_order_value),
        "q4_share": 0.266,
    }
    row.update(overrides)
    return row


def test_compare_accepts_matching_numbers_and_names_each_miss():
    rows = [benchmark_row(2024), benchmark_row(2025)]
    manifest = {"measured": {"2024": {"lines": 100, "orders": 90, "revenue": 1000.0}}}
    assert compare(rows, manifest) == []

    problems = compare([benchmark_row(2024, gross_margin=0.25, lines=99.0)], manifest)
    assert any("gross margin" in p for p in problems)
    assert any("the generator wrote 100" in p for p in problems)
    assert any("no rows for [2025]" in p for p in problems)


def test_check_exits_zero_when_athena_reads_the_benchmarks(tmp_path, capsys):
    columns = ["year", "lines", "orders", "revenue", "cost", "gross_margin", "aov", "q4_share"]
    rows = [[str(v) for v in benchmark_row(y).values()] for y in (2024, 2025)]
    client = FakeAthena([("SUCCEEDED", columns, rows)])
    code = main(["check", "--manifest", str(tmp_path / "absent.json")], client=client)
    assert code == 0
    assert "BENCHMARKS MET in Athena" in capsys.readouterr().out
    assert client.queries[0][0].startswith("SELECT")
    assert BENCHMARKS.exists()
