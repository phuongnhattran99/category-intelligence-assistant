"""`query_sales`: the planner's queries, run on Athena, shaped for the answer step.

Three rules carry the design (week3-plan.md §5.1, ADR 0010, D7, D8):

1. **Fixed SQL, bound values.** The templates in app/tools/sql never change
   with the question. Athena parses an execution parameter as an SQL
   expression, not as text (measured 16/11), so every value is also rendered
   as a literal here: strings quoted with their quotes doubled, dates as
   CAST('...' AS DATE), integers from int(). Category names come from the catalog, so
   model text never reaches a query, escaped or not.
2. **The tool computes the changes.** Each result carries the comparison and
   the change, absolute and in percent, so the answer quotes a figure instead
   of deriving one - and the validator grounds it directly.
3. **What the model sees holds only figures worth stating.** Query ids, levels
   and ISO dates would put stray digits into the grounding set (a "3" from
   level 3, a "10" from 2025-10-01); they go to `source`, for citations.
   Periods are named the way people say them ("Q4 2025").
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.agent.plan import SalesQuery
from app.tools.athena import AthenaQueryError, AthenaResult, AthenaRunner, make_athena_client
from app.tools.catalog import Category, CategoryCatalog

logger = logging.getLogger(__name__)

SQL_DIR = Path(__file__).parent / "sql"
TEMPLATES = {
    name: (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
    for name in ("category_summary", "inventory_health", "days_of_supply", "gmroi")
}
# D7: the templates fetch ROW_LIMIT + 1 rows (LIMIT 201, a constant in the SQL:
# Athena's guide does not say a `?` may stand in LIMIT). More than ROW_LIMIT and
# the tool asks to narrow the question instead of stuffing the prompt.
ROW_LIMIT = 200
# The first year of simulated data (the partition projection range starts here).
# Best sellers are ranked on the year before the current period, but never on
# a year with no sales.
FIRST_DATA_YEAR = 2024
MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


# -- literals: what Athena substitutes for each `?` --------------------------


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_date(value: date) -> str:
    # The form Athena's guide documents for a date parameter.
    return f"CAST('{value.isoformat()}' AS DATE)"


def sql_int(value: int) -> str:
    return str(int(value))


# -- periods -----------------------------------------------------------------

Period = tuple[date, date]


def _add_months(first_of_month: date, months: int) -> date:
    index = first_of_month.year * 12 + first_of_month.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def _is_quarter(start: date, end: date) -> bool:
    return (
        start.day == 1
        and start.month in (1, 4, 7, 10)
        and end == _add_months(start, 3) - timedelta(days=1)
    )


def _shift_year(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year - 1, day=28)


def _month_end(d: date) -> bool:
    return (d + timedelta(days=1)).day == 1


def _whole_months(start: date, end: date) -> int | None:
    """How many calendar months start..end covers, or None when it is not whole months."""
    if start.day != 1 or not _month_end(end):
        return None
    return (end.year - start.year) * 12 + end.month - start.month + 1


def comparison_period(start: date, end: date, compare_to: str) -> Period | None:
    """The period a query is compared with, by the calendar (CM 28/11, 5i).

    Same period last year: a month end stays a month end, so February 2025 is
    compared with 1-29 February 2024, not 1-28. Previous period: whole months
    (a month, quarter, half, year or run of months) step back by as many
    months; February 2025 against January 2025, H1 2025 against H2 2024. Until
    28/11 they stepped back by days: 4-31 January, and 4 July-31 December 2024.
    Any other range still steps back by its length in days.
    """
    if compare_to == "same_period_last_year":
        shifted_end = _shift_year(end)
        if _month_end(end):
            shifted_end = _add_months(date(end.year - 1, end.month, 1), 1) - timedelta(days=1)
        return _shift_year(start), shifted_end
    if compare_to == "previous_period":
        months = _whole_months(start, end)
        if months is not None:
            return _add_months(start, -months), start - timedelta(days=1)
        length = end - start + timedelta(days=1)
        return start - length, start - timedelta(days=1)
    return None


def period_label(start: date, end: date) -> str:
    if _is_quarter(start, end):
        return f"Q{(start.month - 1) // 3 + 1} {start.year}"
    if (start.month, start.day, end.month, end.day) == (1, 1, 12, 31) and start.year == end.year:
        return str(start.year)
    if start.day == 1 and end == _add_months(start, 1) - timedelta(days=1):
        return f"{MONTH_NAMES[start.month - 1]} {start.year}"
    return f"{start.isoformat()} to {end.isoformat()}"


def partition_bounds(*periods: Period) -> tuple[int, int, int, int]:
    """Year and month ranges covering every period, to prune partitions.

    A superset only: the date ranges in each template decide what counts. A
    period that crosses a year end opens the month range to the whole year.
    """
    years = [d.year for p in periods for d in p]
    if any(start.year != end.year for start, end in periods):
        return min(years), max(years), 1, 12
    months = [d.month for p in periods for d in p]
    return min(years), max(years), min(months), max(months)


# -- results -----------------------------------------------------------------


@dataclass
class ToolOutcome:
    data: dict[str, Any]  # what the model sees and the validator grounds against
    source: dict[str, Any] = field(default_factory=dict)  # for citations and the trace


def _num(value: str | None) -> Decimal:
    return Decimal(value) if value not in (None, "") else Decimal(0)


def _money(value: Decimal) -> float:
    return float(round(value, 2))


def _pct(part: Decimal, whole: Decimal) -> float | None:
    return float(round(part / whole * 100, 1)) if whole else None


def _change_pct(current: float | None, previous: float | None) -> float | None:
    if current is None or not previous:
        return None
    return round((current - previous) / previous * 100, 1)


def _diff(current: float | None, previous: float | None, digits: int = 2) -> float | None:
    if current is None or previous is None:
        return None
    return round(current - previous, digits)


class SalesTools:
    """Runs the planner's `query_sales` queries; one outcome per (query, category)."""

    def __init__(
        self, runner: AthenaRunner, catalog: CategoryCatalog, *, row_limit: int = ROW_LIMIT
    ):
        self.runner, self.catalog, self.row_limit = runner, catalog, row_limit

    @classmethod
    def from_settings(cls, settings) -> SalesTools:
        runner = AthenaRunner(
            make_athena_client(settings.aws_region),
            database=settings.athena_database,
            workgroup=settings.athena_workgroup,
            reuse_minutes=settings.athena_result_reuse_minutes,
            timeout_s=settings.athena_timeout_seconds,
        )
        catalog = CategoryCatalog.load(settings.category_list_path)
        return cls(runner, catalog)

    async def run(self, queries: list[SalesQuery]) -> list[ToolOutcome]:
        jobs = [self._one(query, name) for query in queries for name in query.categories]
        return list(await asyncio.gather(*jobs))

    # -- one category ----------------------------------------------------

    async def _one(self, query: SalesQuery, name: str) -> ToolOutcome:
        base = {"tool": "query_sales", "analysis": query.analysis}
        category = self.catalog.resolve(name)
        if category is None:
            return ToolOutcome(
                {
                    **base,
                    "category": name,
                    "error": "unknown category",
                    "did_you_mean": self.catalog.suggest(name),
                },
                {**base, "category": name, "error": "unknown category"},
            )

        current: Period = (query.period_start, query.period_end)
        comparison = comparison_period(*current, query.compare_to)
        source: dict[str, Any] = {
            **base,
            "category": category.name,
            "level": category.level,
            "period": [d.isoformat() for d in current],
            "comparison_period": [d.isoformat() for d in comparison] if comparison else None,
            "is_synthetic": True,
        }
        try:
            if query.analysis == "category_summary":
                results = [await self._run("category_summary", category, current, comparison)]
                data = self._summary(category, current, comparison, results[0])
            elif query.analysis == "gmroi":
                results = [await self._run("gmroi", category, current, comparison)]
                data = self._gmroi(category, current, comparison, results[0])
            else:
                results = list(
                    await asyncio.gather(
                        self._run("inventory_health", category, current, comparison),
                        self._run("days_of_supply", category, current, comparison),
                    )
                )
                data = self._inventory(category, current, comparison, *results)
        except AthenaQueryError as exc:
            logger.warning(f"query_sales failed for {category.name}: {exc}")
            return ToolOutcome(
                {**base, "category": category.name, "error": "the query failed"},
                {**source, "error": str(exc), "query_id": exc.query_id},
            )
        source.update(
            templates=[f"{name}.sql" for name in self._templates(query.analysis)],
            query_ids=[r.query_id for r in results],
            reused=[r.reused for r in results],
            scanned_bytes=sum(r.scanned_bytes for r in results),
        )
        if any(len(r.rows) > self.row_limit for r in results):
            # D7: more rows than an answer can use. Say so; do not stuff the prompt.
            return ToolOutcome(
                {
                    **base,
                    "category": category.name,
                    "requires_confirmation": True,
                    "error": "too many rows for one answer; narrow the question",
                },
                source,
            )
        return ToolOutcome({**base, **data, "simulated": True}, source)

    @staticmethod
    def _templates(analysis: str) -> list[str]:
        if analysis in ("category_summary", "gmroi"):
            return [analysis]
        return ["inventory_health", "days_of_supply"]

    async def _run(
        self, template: str, category: Category, current: Period, comparison: Period | None
    ) -> AthenaResult:
        return await self.runner.run(
            TEMPLATES[template], self.parameters(template, category, current, comparison)
        )

    def parameters(
        self, template: str, category: Category, current: Period, comparison: Period | None
    ) -> list[str]:
        """The literals for one template, in the order its comments list them."""
        other = comparison or current  # no comparison: both ranges are the current period
        what = [sql_int(category.level), sql_string(category.name)]
        labels = [sql_date(current[0]), sql_date(current[1])]
        pruning = [sql_int(v) for v in partition_bounds(current, other)]
        ranges = [sql_date(d) for d in (*current, *other)]
        if template == "category_summary":
            return [*labels, *what, *pruning, *ranges]
        if template == "inventory_health":
            ranking = [sql_int(max(FIRST_DATA_YEAR, current[0].year - 1))]
            return [*what, *ranking, *labels, *pruning, *ranges]
        if template == "days_of_supply":
            return [*what, *labels, *pruning, *ranges, *labels, *pruning, *ranges]
        if template == "gmroi":
            years = pruning[:2]
            return [*what, *labels, *pruning, *ranges, *labels, *pruning, *ranges, *years]
        raise ValueError(f"unknown template {template!r}")

    # -- shaping ---------------------------------------------------------

    @staticmethod
    def _labels(current: Period, comparison: Period | None) -> dict[str, Any]:
        return {
            "period": period_label(*current),
            "comparison_period": period_label(*comparison) if comparison else None,
        }

    def _summary(
        self,
        category: Category,
        current: Period,
        comparison: Period | None,
        result: AthenaResult,
    ) -> dict[str, Any]:
        by_period = {r["period"]: r for r in result.records()}

        def figures(period: str) -> dict[str, Any]:
            row = by_period.get(period, {})
            revenue, profit = _num(row.get("net_revenue")), _num(row.get("gross_profit"))
            return {
                "net_revenue": _money(revenue),
                "units": int(_num(row.get("units"))),
                "orders": int(_num(row.get("orders"))),
                "gross_margin_pct": _pct(profit, revenue),
            }

        now = figures("current")
        data: dict[str, Any] = {
            "category": category.name,
            **self._labels(current, comparison),
            "current": now,
            "comparison": None,
            "change": None,
        }
        if comparison:
            before = figures("comparison")
            data["comparison"] = before
            data["change"] = {
                "net_revenue": _diff(now["net_revenue"], before["net_revenue"]),
                "net_revenue_pct": _change_pct(now["net_revenue"], before["net_revenue"]),
                "units": now["units"] - before["units"],
                "units_pct": _change_pct(now["units"], before["units"]),
                "orders": now["orders"] - before["orders"],
                "gross_margin_pts": _diff(now["gross_margin_pct"], before["gross_margin_pct"], 1),
            }
        return data

    def _inventory(
        self,
        category: Category,
        current: Period,
        comparison: Period | None,
        health: AthenaResult,
        supply: AthenaResult,
    ) -> dict[str, Any]:
        groups = {(r["period"], r["product_group"]): r for r in health.records()}
        stock = {r["period"]: r for r in supply.records()}
        ranking_year = max(FIRST_DATA_YEAR, current[0].year - 1)
        # Windows with a snapshot but no unit sold: days of supply divides by
        # zero. Said by the code in a fixed line, never left to the writer.
        no_sales: list[str] = []

        def figures(period: str, span: Period) -> dict[str, Any]:
            def share(group: str) -> float | None:
                row = groups.get((period, group), {})
                return _pct(_num(row.get("out_of_stock")), _num(row.get("snapshots")))

            row = stock.get(period, {})
            days = (span[1] - span[0]).days + 1
            sold = _num(row.get("units_sold"))
            on_hand = _num(row.get("units_on_hand"))
            if period in stock and not sold:
                no_sales.append(period)
            return {
                "best_sellers_out_of_stock_pct": share("top_tenth"),
                "other_products_out_of_stock_pct": share("rest"),
                "days_of_supply": float(round(on_hand / (sold / days), 1)) if sold else None,
            }

        now = figures("current", current)
        data: dict[str, Any] = {
            "category": category.name,
            **self._labels(current, comparison),
            "best_sellers": (
                f"the top tenth of {category.name} products by {ranking_year} revenue, "
                "followed in both periods"
            ),
            "current": now,
            "comparison": None,
            "change": None,
        }
        if comparison:
            before = figures("comparison", comparison)
            data["comparison"] = before
            data["change"] = {
                key.replace("_pct", "_pts"): _diff(now[key], before[key], 1)
                for key in ("best_sellers_out_of_stock_pct", "other_products_out_of_stock_pct")
            } | {"days_of_supply": _diff(now["days_of_supply"], before["days_of_supply"], 1)}
        if no_sales:
            data["no_sales_windows"] = no_sales
        return data

    def _gmroi(
        self,
        category: Category,
        current: Period,
        comparison: Period | None,
        result: AthenaResult,
    ) -> dict[str, Any]:
        rows = {r["period"]: r for r in result.records()}

        def ratio(period: str) -> float | None:
            row = rows.get(period, {})
            stock = _num(row.get("average_inventory_at_cost"))
            return float(_num(row.get("gross_profit")) / stock) if stock else None

        def figures(period: str) -> dict[str, Any]:
            row, value = rows.get(period, {}), ratio(period)
            return {
                "gmroi": round(value, 2) if value is not None else None,
                "gross_profit": _money(_num(row.get("gross_profit"))),
                "average_inventory_at_cost": _money(_num(row.get("average_inventory_at_cost"))),
            }

        data: dict[str, Any] = {
            "category": category.name,
            **self._labels(current, comparison),
            "definition": (
                "gross profit over the average inventory at cost across the period's "
                "weekly snapshots, not annualized; inventory at the unit cost of its year"
            ),
            "current": figures("current"),
            "comparison": None,
            "change": None,
        }
        if comparison:
            data["comparison"] = figures("comparison")
            # From the unrounded ratios, so the percent does not compound rounding.
            now, before = ratio("current"), ratio("comparison")
            data["change"] = {
                "gmroi": _diff(now, before),
                "gmroi_pct": _change_pct(now, before),
            }
        return data
