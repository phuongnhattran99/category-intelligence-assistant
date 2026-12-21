"""Build the category allow-list for `query_sales` from dim_product (D8).

The list is committed and ships in the image: the catalog is fixed data, and
reading it from Athena on every cold start would add a query and an IAM
permission for nothing. Rebuild it whenever dim_product changes.

    uv run --group ingest python -m ingest.category_list
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from ingest.athena import DEFAULT_DATABASE, DEFAULT_WORKGROUP, QueryFailed, execute

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "app" / "tools" / "data" / "categories.json"
PLACEHOLDERS = ("Unspecified", "Uncategorized")

SQL = """
SELECT 1 AS level, category_l1 AS name, COUNT(*) AS products
FROM dim_product GROUP BY category_l1
UNION ALL
SELECT 2, category_l2, COUNT(*) FROM dim_product GROUP BY category_l2
UNION ALL
SELECT 3, category_l3, COUNT(*) FROM dim_product GROUP BY category_l3
ORDER BY 1, 2
"""


def build(rows: list[list[str | None]]) -> list[dict]:
    categories = [
        {"level": int(level), "name": name, "products": int(products)}
        for level, name, products in rows
        if name and name not in PLACEHOLDERS
    ]
    if not categories:
        raise ValueError("dim_product returned no categories")
    return categories


def main(argv: list[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Build app/tools/data/categories.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    parser.add_argument("--workgroup", default=DEFAULT_WORKGROUP)
    parser.add_argument("--region", default="us-west-2")
    args = parser.parse_args(argv)

    if client is None:
        import boto3

        client = boto3.client("athena", region_name=args.region)
    try:
        result = execute(client, SQL.strip(), args.database, args.workgroup)
    except QueryFailed as e:
        print(f"QUERY FAILED: {e}", file=sys.stderr)
        return 1

    categories = build(result.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "source": f"{args.database}.dim_product",
                "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "categories": categories,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    per_level = {level: sum(1 for c in categories if c["level"] == level) for level in (1, 2, 3)}
    print(
        f"wrote {len(categories)} categories to {args.out} "
        f"(levels 1/2/3: {per_level[1]}/{per_level[2]}/{per_level[3]}); "
        f"scanned {result.scanned_bytes / 1e6:.1f} MB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
