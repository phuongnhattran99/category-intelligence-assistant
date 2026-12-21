"""Create the Athena tables and check the 10-K benchmarks against them.

Table definitions live in sql/athena/tables/<table>.sql, one statement per
file, versioned with the generator that writes the data. Terraform owns the
database and the workgroup; it does not own table schemas, which change with
the generator.

Commands:

    create   run every file in sql/athena/tables. --replace drops each table
             first: needed when a schema changes, because CREATE ... IF NOT
             EXISTS leaves an existing table alone. Dropping an external table
             deletes only its definition, never the data in S3.
    check    run sql/athena/checks/benchmarks.sql and compare each year with
             the 10-K targets and with the generator's manifest.json. Exits 1
             on any miss.
    run      run one .sql file and print the result.

Queries go through the project workgroup, which enforces its own result
location, encryption and a per-query scan ceiling. Each query prints the bytes
it scanned; Athena bills by scan.

Permissions (admin credentials, as for the other ingest jobs): athena:Start/
GetQueryExecution and GetQueryResults on the workgroup, glue table actions on
the database, S3 read on the data and write on athena-results/.

Usage:
    uv run --group ingest python -m ingest.athena create --bucket <data bucket>
    uv run --group ingest python -m ingest.athena check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ingest import assumptions as A

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "sql/athena/tables"
BENCHMARKS = ROOT / "sql/athena/checks/benchmarks.sql"
DEFAULT_MANIFEST = ROOT / "data/curated/manifest.json"
DEFAULT_DATABASE = "ci_dev_catalog"
DEFAULT_WORKGROUP = "ci-dev"
TIMEOUT_SECONDS = 120
DONE = ("SUCCEEDED", "FAILED", "CANCELLED")

TOLERANCE = {"gross_margin": 0.005, "aov_ratio": 0.02, "q4_share": 0.01}


class QueryFailed(RuntimeError):
    pass


@dataclass
class Result:
    columns: list[str]
    rows: list[list[str | None]]
    scanned_bytes: int


def render(sql: str, bucket: str | None) -> str:
    """Drop whole-line comments and fill in {{bucket}}."""
    body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    if "{{bucket}}" in body:
        if not bucket:
            raise ValueError("this statement needs --bucket")
        body = body.replace("{{bucket}}", bucket)
    return body.strip().rstrip(";")


def execute(
    client,
    sql: str,
    database: str,
    workgroup: str,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Result:
    started = client.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={"Database": database},
        WorkGroup=workgroup,
    )
    query_id = started["QueryExecutionId"]
    deadline = clock() + TIMEOUT_SECONDS
    while True:
        execution = client.get_query_execution(QueryExecutionId=query_id)["QueryExecution"]
        state = execution["Status"]["State"]
        if state in DONE:
            break
        if clock() > deadline:
            raise QueryFailed(f"{query_id} still {state} after {TIMEOUT_SECONDS}s")
        sleep(1.0)
    if state != "SUCCEEDED":
        reason = execution["Status"].get("StateChangeReason", "no reason given")
        raise QueryFailed(f"{query_id} {state}: {reason}")

    scanned = int(execution.get("Statistics", {}).get("DataScannedInBytes", 0))
    columns: list[str] = []
    rows: list[list[str | None]] = []
    paginator = client.get_paginator("get_query_results")
    for page in paginator.paginate(QueryExecutionId=query_id):
        result_set = page["ResultSet"]
        if not columns:
            columns = [
                c["Name"] for c in result_set.get("ResultSetMetadata", {}).get("ColumnInfo", [])
            ]
        for row in result_set.get("Rows", []):
            rows.append([d.get("VarCharValue") for d in row["Data"]])
    if columns and rows and rows[0] == columns:
        rows = rows[1:]  # SELECT results repeat the header as the first row
    return Result(columns, rows, scanned)


def create_tables(
    client, bucket: str, database: str, workgroup: str, replace: bool, log=print
) -> None:
    files = sorted(TABLES.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"no table definitions in {TABLES}")
    for path in files:
        table = path.stem
        if replace:
            execute(client, f"DROP TABLE IF EXISTS `{table}`", database, workgroup)
            log(f"dropped {table} (definition only; data in S3 is untouched)")
        execute(client, render(path.read_text(encoding="utf-8"), bucket), database, workgroup)
        log(f"created {table}")


def compare(rows: list[dict[str, float]], manifest: dict | None) -> list[str]:
    """Problems found in the benchmark rows; empty when everything matches."""
    problems = []
    seen = set()
    for row in rows:
        year = int(row["year"])
        seen.add(year)
        target = A.TARGETS.get(year)
        if target is None:
            problems.append(f"{year}: no 10-K target for this year")
            continue
        if abs(row["gross_margin"] - target.gross_margin) > TOLERANCE["gross_margin"]:
            problems.append(
                f"{year}: gross margin {row['gross_margin']:.4f}, 10-K {target.gross_margin:.4f}"
            )
        if abs(row["aov"] / target.average_order_value - 1) > TOLERANCE["aov_ratio"]:
            problems.append(f"{year}: AOV {row['aov']:.2f}, 10-K {target.average_order_value}")
        if abs(row["q4_share"] - A.Q4_SHARE_WAYFAIR) > TOLERANCE["q4_share"]:
            problems.append(
                f"{year}: Q4 share {row['q4_share']:.4f}, Wayfair ~{A.Q4_SHARE_WAYFAIR}"
            )
        written = (manifest or {}).get("measured", {}).get(str(year))
        if written:
            # The generator measured the same files before upload; Athena must
            # read every row and every cent of them.
            if int(row["lines"]) != written["lines"] or int(row["orders"]) != written["orders"]:
                problems.append(
                    f"{year}: Athena reads {int(row['lines'])} lines / {int(row['orders'])} orders, "
                    f"the generator wrote {written['lines']} / {written['orders']}"
                )
            if abs(row["revenue"] - written["revenue"]) > 0.005:
                problems.append(
                    f"{year}: Athena revenue {row['revenue']:.2f}, written {written['revenue']:.2f}"
                )
    missing = set(A.TARGETS) - seen
    if missing:
        problems.append(
            f"no rows for {sorted(missing)}: partitions missing or projection range too narrow"
        )
    return problems


def _numbers(result: Result) -> list[dict[str, float]]:
    return [
        {
            c: float(v) if v is not None else float("nan")
            for c, v in zip(result.columns, row, strict=True)
        }
        for row in result.rows
    ]


def main(argv: list[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Athena tables and benchmark check")
    parser.add_argument("command", choices=("create", "check", "run"))
    parser.add_argument("file", nargs="?", type=Path, help="for run: the .sql file")
    parser.add_argument("--bucket", help="the data bucket, for create")
    parser.add_argument("--replace", action="store_true", help="for create: drop each table first")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    parser.add_argument("--workgroup", default=DEFAULT_WORKGROUP)
    parser.add_argument("--region", default="us-west-2")
    args = parser.parse_args(argv)

    if client is None:
        import boto3

        client = boto3.client("athena", region_name=args.region)

    try:
        if args.command == "create":
            if not args.bucket:
                parser.error("create needs --bucket")
            create_tables(client, args.bucket, args.database, args.workgroup, args.replace)
            return 0

        path = BENCHMARKS if args.command == "check" else args.file
        if path is None:
            parser.error("run needs a .sql file")
        result = execute(
            client,
            render(path.read_text(encoding="utf-8"), args.bucket),
            args.database,
            args.workgroup,
        )
    except QueryFailed as e:
        print(f"QUERY FAILED: {e}", file=sys.stderr)
        return 1

    print("\t".join(result.columns))
    for row in result.rows:
        print("\t".join("" if v is None else v for v in row))
    print(f"scanned {result.scanned_bytes / 1e6:.1f} MB")
    if args.command == "run":
        return 0

    manifest = (
        json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.exists() else None
    )
    if manifest is None:
        print(f"no manifest at {args.manifest}: checking against the 10-K only")
    problems = compare(_numbers(result), manifest)
    if problems:
        print("BENCHMARKS MISSED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(
        "BENCHMARKS MET in Athena"
        + (", and every row the generator wrote is read" if manifest else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
