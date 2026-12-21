"""Answer key for the week-4 golden set: run the SQL checks, write the figures.

Every figure a golden answer must contain has an id in eval/golden/week4.jsonl,
such as "Sofas|2025Q4|net_revenue" or, for a change, "Sofas|2025Q4~2024Q4|
net_revenue|pct". Base figures come from four constant SQL files in
sql/athena/checks (golden_week4_summary, _inventory, _supply, _gmroi), written
apart from app/tools/sql so the key cannot agree with the tool by sharing its
code. Changes are derived here from two base figures:

    pct    relative change of an amount, in percent: (now / before - 1) * 100
    pts    change of a share, in percentage points: now - before
    bps    the same change in basis points: (now - before) * 100
    weeks  days of supply / 7

Figures measured in week 3 carry a "known" value in the golden set; a run that
disagrees with one of them by more than half a cent or half a hundredth of a
point fails, because the key would then disagree with the week-3 key.

Usage:
    uv run --group ingest python -m eval.golden_answers            # Athena, writes the answers
    uv run --group ingest python -m eval.golden_answers --dry-run  # no AWS: cases only
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden" / "week4.jsonl"
PHRASES = ROOT / "eval" / "golden" / "week4_phrases.json"
ANSWERS = ROOT / "eval" / "golden" / "week4_answers.json"
CHECKS = ROOT / "sql" / "athena" / "checks"

FAMILIES = ("summary", "inventory", "supply", "gmroi")
MEASURES = {
    "net_revenue": "summary",
    "units": "summary",
    "orders": "summary",
    "gross_margin_pct": "summary",
    "best_sellers_oos_pct": "inventory",
    "other_oos_pct": "inventory",
    "days_of_supply": "supply",
    "gmroi": "gmroi",
}
SHARES = {"gross_margin_pct", "best_sellers_oos_pct", "other_oos_pct"}
KINDS = {"pct", "pts", "bps", "weeks"}
KNOWN_TOLERANCE = 0.006

PERIOD = re.compile(r"^(?P<year>\d{4})(?:(?P<q>Q[1-4])|(?P<h>H[12])|-(?P<m>\d{2}))?$")
DAY = r"DATE '(\d{4}-\d{2}-\d{2})'"
CASE_ROW = re.compile(rf"\('([^']+)',\s*(\d),\s*'([^']+)',\s*{DAY},\s*{DAY}\)")


class GoldenError(ValueError):
    """A golden figure id or an answer-key row that does not make sense."""


def period_range(code: str) -> tuple[date, date]:
    """'2025Q4', '2025H1', '2025-11' or '2025' as a first and last day."""
    m = PERIOD.match(code)
    if not m:
        raise GoldenError(f"not a period: {code!r}")
    year = int(m["year"])
    if m["q"]:
        first_month = (int(m["q"][1]) - 1) * 3 + 1
        months = 3
    elif m["h"]:
        first_month = 1 if m["h"] == "H1" else 7
        months = 6
    elif m["m"]:
        first_month = int(m["m"])
        if not 1 <= first_month <= 12:
            raise GoldenError(f"not a month: {code!r}")
        months = 1
    else:
        first_month, months = 1, 12
    start = date(year, first_month, 1)
    index = year * 12 + first_month - 1 + months
    end = date(index // 12, index % 12 + 1, 1) - timedelta(days=1)
    return start, end


@dataclass(frozen=True)
class FigureId:
    category: str
    period: str
    measure: str
    base: str | None = None
    kind: str | None = None

    @classmethod
    def parse(cls, text: str) -> FigureId:
        parts = text.split("|")
        if len(parts) not in (3, 4):
            raise GoldenError(f"figure id needs 3 or 4 parts: {text!r}")
        category, periods, measure = parts[:3]
        kind = parts[3] if len(parts) == 4 else None
        period, _, base = periods.partition("~")
        if measure not in MEASURES:
            raise GoldenError(f"unknown measure in {text!r}")
        if kind is not None and kind not in KINDS:
            raise GoldenError(f"unknown kind in {text!r}")
        if bool(base) != (kind in {"pct", "pts", "bps"}):
            raise GoldenError(f"a change needs both a base period and pct, pts or bps: {text!r}")
        if kind == "weeks" and measure != "days_of_supply":
            raise GoldenError(f"weeks apply to days_of_supply only: {text!r}")
        if kind in {"pts", "bps"} and measure not in SHARES:
            raise GoldenError(f"points apply to shares only: {text!r}")
        if kind == "pct" and measure in SHARES:
            raise GoldenError(f"a share changes in points, not percent: {text!r}")
        period_range(period)
        if base:
            period_range(base)
        return cls(category, period, measure, base or None, kind)

    @property
    def family(self) -> str:
        return MEASURES[self.measure]

    def bases(self) -> list[tuple[str, str, str]]:
        """The (category, period, measure) base figures this one is made from."""
        periods = [self.period] + ([self.base] if self.base else [])
        return [(self.category, p, self.measure) for p in periods]


def load_golden(path: Path = GOLDEN) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def figure_ids(items: Iterable[Mapping]) -> list[FigureId]:
    return [FigureId.parse(f["id"]) for item in items for f in item.get("key_figures", [])]


def required_cases(items: Iterable[Mapping]) -> dict[str, set[tuple[str, str]]]:
    """For each SQL file, the (category, period) rows the golden set needs."""
    need: dict[str, set[tuple[str, str]]] = {f: set() for f in FAMILIES}
    for figure in figure_ids(items):
        for category, period, _ in figure.bases():
            need[figure.family].add((category, period))
    return need


def sql_path(family: str) -> Path:
    return CHECKS / f"golden_week4_{family}.sql"


def sql_cases(text: str) -> dict[tuple[str, str], tuple[int, date, date]]:
    """The VALUES rows of one answer-key file: (category, period) -> level, start, end."""
    out = {}
    for category, level, period, start, end in CASE_ROW.findall(text):
        key = (category, period)
        if key in out:
            raise GoldenError(f"case listed twice: {key}")
        out[key] = (int(level), date.fromisoformat(start), date.fromisoformat(end))
    return out


def derive(base: Mapping[tuple[str, str, str], float], figure: FigureId) -> float:
    now = base[(figure.category, figure.period, figure.measure)]
    if figure.kind == "weeks":
        return now / 7
    if figure.kind is None:
        return now
    before = base[(figure.category, figure.base, figure.measure)]
    if figure.kind == "pct":
        if before == 0:
            raise GoldenError(f"no percent change from zero: {figure}")
        return (now / before - 1) * 100
    if figure.kind == "pts":
        return now - before
    return (now - before) * 100


def base_figures(
    columns: list[str], rows: Iterable[list[str | None]]
) -> dict[tuple[str, str, str], float]:
    """Answer-key rows (category, period, measure, value) as base figures."""
    expected = ["category", "period", "measure", "value"]
    if columns != expected:
        raise GoldenError(f"answer-key columns {columns}, expected {expected}")
    out = {}
    for category, period, measure, value in rows:
        if value is None:
            raise GoldenError(f"no value for {category} {period} {measure}")
        out[(category, period, measure)] = float(value)
    return out


def answers_for(
    items: list[Mapping], base: Mapping[tuple[str, str, str], float]
) -> tuple[dict[str, float], list[str]]:
    """Every golden figure's value, and the problems: missing bases, known values missed."""
    values: dict[str, float] = {}
    problems: list[str] = []
    for item in items:
        for entry in item.get("key_figures", []):
            figure = FigureId.parse(entry["id"])
            try:
                value = derive(base, figure)
            except KeyError:
                problems.append(f"{item['id']}: no answer-key row for {entry['id']}")
                continue
            except GoldenError as e:
                problems.append(f"{item['id']}: {e}")
                continue
            values[entry["id"]] = round(value, 6)
            known = entry.get("known")
            if known is not None and abs(value - known) > KNOWN_TOLERANCE:
                problems.append(
                    f"{item['id']}: {entry['id']} = {value:.4f}, week 3 measured {known}"
                )
    return values, problems


def main(argv: list[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    parser.add_argument("--out", type=Path, default=ANSWERS)
    parser.add_argument("--dry-run", action="store_true", help="list the cases; no AWS")
    parser.add_argument("--region", default="us-west-2")
    args = parser.parse_args(argv)

    items = load_golden(args.golden)
    need = required_cases(items)
    for family in FAMILIES:
        have = sql_cases(sql_path(family).read_text(encoding="utf-8"))
        missing = sorted(need[family] - set(have))
        print(f"{family}: {len(need[family])} cases needed, {len(have)} in {sql_path(family).name}")
        if missing:
            print(f"  missing from the SQL: {missing}", file=sys.stderr)
            return 1
    if args.dry_run:
        return 0

    from ingest.athena import DEFAULT_DATABASE, DEFAULT_WORKGROUP, QueryFailed, execute, render

    if client is None:
        import boto3

        client = boto3.client("athena", region_name=args.region)
    base: dict[tuple[str, str, str], float] = {}
    scanned = 0
    factors = {}
    try:
        for family in FAMILIES:
            result = execute(
                client,
                render(sql_path(family).read_text(encoding="utf-8"), None),
                DEFAULT_DATABASE,
                DEFAULT_WORKGROUP,
            )
            scanned += result.scanned_bytes
            rows = base_figures(result.columns, result.rows)
            factors.update({p: v for (c, p, m), v in rows.items() if m == "cost_factor"})
            base.update({k: v for k, v in rows.items() if k[2] != "cost_factor"})
            print(f"{family}: {len(rows)} rows, {result.scanned_bytes / 1e6:.1f} MB scanned")
    except QueryFailed as e:
        print(f"QUERY FAILED: {e}", file=sys.stderr)
        return 1

    values, problems = answers_for(items, base)
    if factors:
        print(
            "unit-cost factor by year (fact_sales.cost / units x dim_product.unit_cost):",
            ", ".join(f"{y} {f:.4f}" for y, f in sorted(factors.items())),
        )
    args.out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "scanned_mb": round(scanned / 1e6, 1),
                "cost_factor_by_year": factors,
                "figures": dict(sorted(values.items())),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(values)} figures -> {args.out}")
    if problems:
        print("ANSWER KEY PROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print("every figure has a value, and the week-3 figures match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
