"""Check query_sales against the milestone answer key, on Athena, twice.

Runs the three queries the milestone plans need through the real SalesTools -
templates, bindings, category catalog, shaping - and then the answer key in
sql/athena/checks/milestone_week3.sql, which shares no SQL with them. Every
figure the model is shown for the milestone must match: since 17/11 that
includes orders, gross margin and days of supply, not only the figures the
answers were expected to rest on. A second pass repeats the three queries:
same figures, and Athena should report reused results.

Then GMROI (week 4): six queries through the gmroi template, checked against
the week-4 golden answers in eval/golden/week4_answers.json, which
sql/athena/checks/golden_week4_gmroi.sql computed on Athena on 20/11 with SQL
that shares nothing with the template - including the cost factor of each year.

About sixteen queries, a few tens of MB scanned in the first pass.

    uv run python scripts/check_query_sales.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.plan import SalesQuery  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.tools.query_sales import SalesTools  # noqa: E402

KEY = ROOT / "sql" / "athena" / "checks" / "milestone_week3.sql"
GOLDEN_ANSWERS = ROOT / "eval" / "golden" / "week4_answers.json"
Q4_2025 = {"period_start": date(2025, 10, 1), "period_end": date(2025, 12, 31)}
QUERIES = {
    "q1 Sofas summary": SalesQuery(
        analysis="category_summary",
        categories=["Sofas"],
        compare_to="same_period_last_year",
        **Q4_2025,
    ),
    "q2 Sofas inventory": SalesQuery(
        analysis="inventory_health",
        categories=["Sofas"],
        compare_to="same_period_last_year",
        **Q4_2025,
    ),
    "q3 Area Rugs inventory": SalesQuery(
        analysis="inventory_health",
        categories=["Area Rugs"],
        compare_to="same_period_last_year",
        **Q4_2025,
    ),
}
# GMROI cases: (golden period code, comparison code or None) -> query. Levels 2
# and 3, a year, a half and quarters, a quarter compared across a year end.
GMROI = {
    ("Sofas", "2025Q4", "2024Q4"): SalesQuery(
        analysis="gmroi", categories=["Sofas"], compare_to="same_period_last_year", **Q4_2025
    ),
    ("Sofas", "2025", "2024"): SalesQuery(
        analysis="gmroi",
        categories=["Sofas"],
        compare_to="same_period_last_year",
        period_start=date(2025, 1, 1),
        period_end=date(2025, 12, 31),
    ),
    ("Area Rugs", "2025", "2024"): SalesQuery(
        analysis="gmroi",
        categories=["Area Rugs"],
        compare_to="same_period_last_year",
        period_start=date(2025, 1, 1),
        period_end=date(2025, 12, 31),
    ),
    ("Dining Tables & Seating", "2025", "2024"): SalesQuery(
        analysis="gmroi",
        categories=["Dining Tables & Seating"],
        compare_to="same_period_last_year",
        period_start=date(2025, 1, 1),
        period_end=date(2025, 12, 31),
    ),
    ("Bedding", "2025H2", None): SalesQuery(
        analysis="gmroi",
        categories=["Bedding"],
        compare_to="none",
        period_start=date(2025, 7, 1),
        period_end=date(2025, 12, 31),
    ),
    ("Office Chairs", "2025Q2", "2025Q1"): SalesQuery(
        analysis="gmroi",
        categories=["Office Chairs"],
        compare_to="previous_period",
        period_start=date(2025, 4, 1),
        period_end=date(2025, 6, 30),
    ),
}


def gmroi_checks(outcomes, golden: dict[str, float]) -> list[tuple[str, float | None, float, bool]]:
    """(figure id, tool, golden, match): the ratio to 2 decimals, the change in percent to 1."""
    checks = []
    for (category, period, base), outcome in zip(GMROI, outcomes, strict=True):
        data = outcome.data
        if "error" in data:
            raise SystemExit(f"query_sales gmroi failed: {data} / {outcome.source}")
        pairs = [(f"{category}|{period}|gmroi", data["current"]["gmroi"], 0.005)]
        if base:
            pairs.append((f"{category}|{base}|gmroi", data["comparison"]["gmroi"], 0.005))
            pct_id = f"{category}|{period}~{base}|gmroi|pct"
            pairs.append((pct_id, data["change"]["gmroi_pct"], 0.05))
        for figure, tool, step in pairs:
            want = golden.get(figure)
            if want is None:
                continue  # Office Chairs Q2 vs Q1 in percent: not a golden figure
            ok = tool is not None and abs(tool - want) <= step + 1e-9
            checks.append((figure, tool, want, ok))
    return checks


# The figures week3-plan.md section 2 recorded on 15-16/11, shown for a human
# to compare; the pass/fail test is against the answer key run now.
RECORDED = {
    ("net_revenue", "Sofas", "all"): (838616.01, 917292.99),
    ("units", "Sofas", "all"): (804, 904),
    ("out_of_stock_pct", "Sofas", "top_tenth"): (30.1, 14.3),
    ("out_of_stock_pct", "Sofas", "rest"): (17.1, 15.3),
    ("out_of_stock_pct", "Area Rugs", "top_tenth"): (1.0, 0.1),
    ("out_of_stock_pct", "Area Rugs", "rest"): (15.4, 13.4),
}


def tool_figures(outcomes) -> dict[tuple[str, str, str], tuple[float, float]]:
    """The tool's figures, keyed like the answer key: (measure, category, group)."""
    figures = {}
    for outcome in outcomes:
        data = outcome.data
        if "error" in data:
            raise SystemExit(f"query_sales failed: {data} / {outcome.source}")
        now, before, category = data["current"], data["comparison"], data["category"]
        if data["analysis"] == "category_summary":
            for measure in ("net_revenue", "units", "orders", "gross_margin_pct"):
                figures[(measure, category, "all")] = (now[measure], before[measure])
        else:
            for group, key in (
                ("top_tenth", "best_sellers_out_of_stock_pct"),
                ("rest", "other_products_out_of_stock_pct"),
            ):
                figures[("out_of_stock_pct", category, group)] = (now[key], before[key])
            figures[("days_of_supply", category, "all")] = (
                now["days_of_supply"],
                before["days_of_supply"],
            )
    return figures


def key_figures(records) -> dict[tuple[str, str, str], tuple[float, float]]:
    """The answer key, unrounded; shares become percentages like the tool's."""
    raw = {
        (r["measure"], r["category"], r["product_group"], int(r["year"])): float(r["value"])
        for r in records
    }
    figures = {}
    for measure, category, group, _year in raw:
        scale, name = (
            (100, measure.replace("_share", "_pct")) if measure.endswith("_share") else (1, measure)
        )
        figures[(name, category, group)] = tuple(
            raw[(measure, category, group, y)] * scale for y in (2025, 2024)
        )
    return figures


def tolerance(measure: str) -> float:
    """How far the tool's figure may sit from the unrounded key."""
    if measure == "net_revenue":
        return 0.005  # rounded to cents
    if measure in ("units", "orders"):
        return 1e-9  # counts: exact
    return 0.05 + 1e-9  # one decimal place: at most half a step away


async def run_pass(tools: SalesTools, label: str):
    started = time.perf_counter()
    outcomes = await tools.run(list(QUERIES.values()))
    wall = time.perf_counter() - started
    print(f"\n{label}: {len(outcomes)} outcomes in {wall:.2f}s (all queries in parallel)")
    for name, outcome in zip(QUERIES, outcomes, strict=True):
        src = outcome.source
        print(
            f"  {name:24s} reused={src.get('reused')} "
            f"scanned={src.get('scanned_bytes', 0) / 1e6:.1f} MB  query_ids={src.get('query_ids')}"
        )
    return outcomes


async def main() -> int:
    settings = get_settings()
    tools = SalesTools.from_settings(settings)
    print(
        f"Athena {settings.athena_database} / {settings.athena_workgroup}, {len(tools.catalog)} categories"
    )

    first = await run_pass(tools, "pass 1")
    key = await tools.runner.run(KEY.read_text(encoding="utf-8"), [])
    print(f"\nanswer key: {len(key.rows)} rows, scanned {key.scanned_bytes / 1e6:.1f} MB")

    got, want = tool_figures(first), key_figures(key.records())
    failures = 0
    print("\n| figure | tool (2025 / 2024) | answer key | recorded in the plan | match |")
    print("|---|---|---|---|---|")
    for name in sorted(want):
        tool, expected = got.get(name), want[name]
        ok = tool is not None and all(
            a is not None and abs(a - b) <= tolerance(name[0])
            for a, b in zip(tool, expected, strict=True)
        )
        failures += not ok
        shown = tuple(round(v, 3) for v in expected)
        print(
            f"| {' / '.join(name)} | {tool} | {shown} | {RECORDED.get(name)} | {'yes' if ok else 'NO'} |"
        )
    missing = set(got) - set(want)
    if missing:
        failures += len(missing)
        print(f"tool figures with no answer key: {sorted(missing)}")

    golden = json.loads(GOLDEN_ANSWERS.read_text(encoding="utf-8"))["figures"]
    gmroi = await tools.run(list(GMROI.values()))
    scanned = sum(o.source.get("scanned_bytes", 0) for o in gmroi)
    print(f"\ngmroi: {len(gmroi)} queries, scanned {scanned / 1e6:.1f} MB")
    print("| figure | tool | golden answer (Athena, 20/11) | match |")
    print("|---|---|---|---|")
    results = gmroi_checks(gmroi, golden)
    for figure, tool, want, ok in results:
        failures += not ok
        print(f"| {figure} | {tool} | {round(want, 4)} | {'yes' if ok else 'NO'} |")
    if len(results) != 15:
        failures += 1
        print(f"{len(results)} GMROI figures found in the golden answers; expected 15")

    second = await run_pass(tools, "pass 2 (same queries: reuse)")
    same = [a.data == b.data for a, b in zip(first, second, strict=True)]
    reused = [all(o.source.get("reused") or []) for o in second]
    print(f"  same figures as pass 1: {same}; all reused: {reused}")
    failures += not all(same)

    print("\nwhat the model sees for q1:")
    print(json.dumps(first[0].data, indent=1))
    print(f"\n{'PASS' if failures == 0 else f'{failures} check(s) failed'}")
    if not all(reused):
        print("note: reuse did not apply on every query; not a failure, but latency will show it")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
