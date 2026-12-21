"""Generate fact_sales, fact_inventory and dim_product on the real WANDS catalog.

No retailer publishes transactions against its catalog, so the transactions
are simulated and say so. The products, names and hierarchy are real
(WANDS); prices, costs, sales and stock are not. Every number that shapes
them is in ingest.assumptions, marked SOURCED or ASSUMED.

What the output is held to, per fiscal year (Wayfair 10-K FY2025, at 1:100):

- net revenue: $118.5M in 2024, $124.6M in 2025
- gross margin: 30.2% both years
- average order value: $300 in 2024, $312 in 2025
- the monthly shape of the Census furniture-store series, which puts ~26.6%
  of the year in Q4 (Wayfair: ~26.5%)

How it is built:

1. Popularity: each product's share of demand follows its WANDS review count
   (a real, heavy-tailed signal: the top 1% of products hold 38% of reviews),
   with noise.
2. A day-by-day simulation, vectorised over the 42,994 products: demand is
   Poisson around popularity x season x weekday x promotion effects, and a
   sale needs stock. Stock is replenished weekly toward a target, with lead
   times and occasional supplier delays, so items run out.
3. Promotions: five sitewide events a year (Way Day on its real dates, US
   holidays) and monthly category promotions. A discount lifts demand,
   takes some from full-price items in the same level-3 category, and is
   followed by a dip while customers who bought early stay away.
4. Calibration: the simulation runs three times. After each of the first two,
   every (year, month) is rescaled so revenue matches its target; the third
   run is kept. Costs are then scaled once per year so the margin matches,
   which changes nothing else because cost does not drive demand.
5. Orders: each day's lines are grouped into orders so that revenue / orders
   lands on the year's AOV, give or take a daily spread. A small share of
   orders goes through the 12 physical stores.

Two scenarios are planted so the agent has something real to find
(ingest.assumptions, S1 and S2): Q4-2025 stockouts on the best-selling sofas,
and harder area-rug promotions in 2025.

Output (Hive-style partitions that the Athena DDL in sql/athena expects):

    <out>/dim_product/part-0.parquet
    <out>/fact_sales/year=2024/month=01/part-0.parquet ...
    <out>/fact_inventory/year=2024/month=01/part-0.parquet ...
    <out>/manifest.json      seed, targets, measured benchmarks, scenarios

Money is kept in integer cents until it is written as decimal(12,2), so sums
are exact.

Usage:
    uv run --group ingest python -m ingest.synth \\
        --wands data/raw/wands/dataset/product.csv \\
        --census data/raw/census/MRTSSM442USN.csv \\
        --out data/curated
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ingest import assumptions as A
from ingest.catalog import Product, read_catalog
from ingest.seasonality import q4_share, read_index

DEFAULT_SEED = 2025
CALIBRATION_PASSES = 2

TOLERANCE = {"gross_margin": 0.005, "aov_ratio": 0.02, "q4_share": 0.01}


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------


def cents_to_decimal(cents: np.ndarray, precision: int) -> pa.Array:
    """Integer cents to an Arrow decimal(precision, 2), exactly.

    Arrow stores a decimal128 as its unscaled integer in 16 little-endian
    bytes; at scale 2 the unscaled integer is the amount in cents.
    """
    values = np.asarray(cents, dtype=np.int64)
    if values.size and int(np.abs(values).max()) >= 10**precision:
        raise ValueError(f"amount too large for decimal({precision},2)")
    words = np.empty((values.size, 2), dtype="<i8")
    words[:, 0] = values
    words[:, 1] = np.where(values < 0, -1, 0)
    return pa.Array.from_buffers(
        pa.decimal128(precision, 2), values.size, [None, pa.py_buffer(words.tobytes())]
    )


# ---------------------------------------------------------------------------
# Catalog with its simulated attributes
# ---------------------------------------------------------------------------


@dataclass
class Catalog:
    products: list[Product]
    l2: np.ndarray  # level-2 index per product
    l3: np.ndarray  # level-3 index per product, the cannibalisation group
    l2_names: list[str]
    share: np.ndarray  # share of company demand, sums to 1
    units_per_line: np.ndarray
    list_cents: dict[int, np.ndarray]  # list price by year
    cost_cents: dict[int, np.ndarray]  # unit cost by year, before calibration
    lead_time: np.ndarray
    log_growth: np.ndarray  # yearly unit growth of the product's level-2 category
    s1: np.ndarray  # planted scenario S1
    s2_l2: int  # level-2 index of S2, -1 if absent

    @property
    def size(self) -> int:
        return len(self.products)


def _index(values: list[str]) -> tuple[np.ndarray, list[str]]:
    names = sorted(set(values))
    position = {name: i for i, name in enumerate(names)}
    return np.array([position[v] for v in values], dtype=np.int32), names


def _price_cents(median: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    dollars = median * np.exp(rng.normal(0.0, A.PRICE_SIGMA, median.size))
    # Shelf prices end in .99, and nothing costs less than $4.99.
    return np.maximum(np.round(dollars), 5).astype(np.int64) * 100 - 1


def build_catalog(products: list[Product], rng: np.random.Generator) -> Catalog:
    n = len(products)
    l1 = [p.category_l1 for p in products]
    l2_idx, l2_names = _index([f"{p.category_l1} / {p.category_l2}" for p in products])
    l3_idx, _ = _index([f"{p.category_l1} / {p.category_l2} / {p.category_l3}" for p in products])

    reviews = np.array(
        [p.review_count if p.review_count else A.MISSING_REVIEWS_WEIGHT for p in products],
        dtype=float,
    )
    noise = np.exp(rng.normal(0.0, A.DEMAND_NOISE_SIGMA, n) - A.DEMAND_NOISE_SIGMA**2 / 2)
    boost = np.array([A.DEMAND_MULTIPLIER_BY_L1.get(c, 1.0) for c in l1])
    weight = reviews * noise * boost
    share = weight / weight.sum()

    median = np.array(
        [
            A.PRICE_BY_CLASS.get(p.primary_class, A.PRICE_BY_L1.get(c, A.PRICE_DEFAULT))
            for p, c in zip(products, l1, strict=True)
        ],
        dtype=float,
    )
    list_2025 = _price_cents(median, rng)
    increase = np.array([A.PRICE_INCREASE_2025.get(c, A.PRICE_INCREASE_DEFAULT) for c in l1])
    list_2024 = np.round(list_2025 / (1 + increase)).astype(np.int64)

    margin = np.array([A.MARGIN_BY_L1.get(c, A.MARGIN_DEFAULT) for c in l1])
    margin = np.clip(margin + rng.normal(0.0, A.MARGIN_SPREAD, n), 0.05, 0.65)
    cost = {
        y: np.round(lp * (1 - margin)).astype(np.int64)
        for y, lp in ((2024, list_2024), (2025, list_2025))
    }

    units = np.array(
        [A.UNITS_PER_LINE_BY_CLASS.get(p.primary_class, 1) for p in products], dtype=np.int64
    )
    lead = np.array(
        [A.LEAD_TIME_DAYS_BY_L1.get(c, A.LEAD_TIME_DEFAULT) for c in l1], dtype=np.int64
    )
    growth_by_l2 = rng.normal(0.0, A.CATEGORY_GROWTH_SPREAD, len(l2_names))
    log_growth = np.log1p(np.clip(growth_by_l2, -0.5, 1.0))[l2_idx]

    sofas = np.array([p.category_l3 == A.S1_CATEGORY_L3 for p in products])
    s1 = np.zeros(n, dtype=bool)
    if sofas.any():
        cutoff = np.quantile(share[sofas], 1 - A.S1_TOP_SHARE)
        s1 = sofas & (share >= cutoff)
    s2_names = [i for i, name in enumerate(l2_names) if name.endswith(f" / {A.S2_CATEGORY_L2}")]

    return Catalog(
        products=products,
        l2=l2_idx,
        l3=l3_idx,
        l2_names=l2_names,
        share=share,
        units_per_line=units,
        list_cents={2024: list_2024, 2025: list_2025},
        cost_cents=cost,
        lead_time=lead,
        log_growth=log_growth,
        s1=s1,
        s2_l2=s2_names[0] if s2_names else -1,
    )


# ---------------------------------------------------------------------------
# Calendar and promotions
# ---------------------------------------------------------------------------


@dataclass
class Calendar:
    dates: list[dt.date]
    year: np.ndarray
    month: np.ndarray
    weekday: np.ndarray

    @classmethod
    def between(cls, first: dt.date, last: dt.date) -> Calendar:
        dates = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
        return cls(
            dates=dates,
            year=np.array([d.year for d in dates]),
            month=np.array([d.month for d in dates]),
            weekday=np.array([d.weekday() for d in dates]),
        )

    @property
    def days(self) -> int:
        return len(self.dates)

    def day(self, date: dt.date) -> int:
        return (date - self.dates[0]).days


@dataclass
class Promo:
    start: int
    end: int  # inclusive day index
    products: np.ndarray
    discount: np.ndarray
    name: str


def _discounts(rng: np.random.Generator, size: int, low: float, high: float) -> np.ndarray:
    return np.round(rng.uniform(low, high, size) * 20) / 20  # in steps of 5%


def build_promotions(catalog: Catalog, calendar: Calendar, rng: np.random.Generator) -> list[Promo]:
    promos: list[Promo] = []
    n = catalog.size
    for year in sorted(set(calendar.year.tolist())):
        for event in A.events(year):
            chosen = np.flatnonzero(rng.random(n) < event.product_share)
            promos.append(
                Promo(
                    calendar.day(event.start),
                    calendar.day(event.end),
                    chosen,
                    _discounts(rng, chosen.size, *event.discount),
                    event.name,
                )
            )

    members = defaultdict(list)
    for i, g in enumerate(catalog.l2.tolist()):
        members[g].append(i)
    months = sorted({(int(y), int(m)) for y, m in zip(calendar.year, calendar.month, strict=True)})
    for g, idx in sorted(members.items()):
        idx = np.array(idx)
        for year, month in months:
            harder = g == catalog.s2_l2 and year == A.S2_YEAR
            probability = A.S2_PROMO_PROBABILITY if harder else A.CATEGORY_PROMO_PROBABILITY
            if rng.random() >= probability:
                continue
            share = A.S2_PROMO_SHARE if harder else A.CATEGORY_PROMO_SHARE
            low, high = A.S2_PROMO_DISCOUNT if harder else A.CATEGORY_PROMO_DISCOUNT
            chosen = idx[rng.random(idx.size) < share]
            if chosen.size == 0:
                continue
            first = calendar.day(dt.date(year, month, 1))
            month_days = int(np.sum((calendar.year == year) & (calendar.month == month)))
            start = first + int(rng.integers(0, month_days))
            length = int(rng.integers(A.CATEGORY_PROMO_DAYS[0], A.CATEGORY_PROMO_DAYS[1] + 1))
            end = min(start + length - 1, calendar.days - 1)
            promos.append(
                Promo(start, end, chosen, _discounts(rng, chosen.size, low, high), "category")
            )
    return promos


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass
class Run:
    revenue_by_month: dict[tuple[int, int], float]
    lines: dict[str, np.ndarray] = field(default_factory=dict)
    inventory: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)
    lost_lines: int = 0
    demanded_lines: int = 0
    s1_stockout_days: dict[int, int] = field(default_factory=dict)  # Q4 product-days, by year


def initial_rates(
    catalog: Catalog, calendar: Calendar, index: tuple[float, ...]
) -> dict[tuple[int, int], float]:
    """Company-wide demand, in order lines per day, for each (year, month)."""
    rates = {}
    for year, target in A.TARGETS.items():
        line_value = (
            float(np.sum(catalog.share * catalog.units_per_line * catalog.list_cents[year])) / 100
        )
        for month in range(1, 13):
            days = int(np.sum((calendar.year == year) & (calendar.month == month)))
            if days:
                rates[(year, month)] = target.revenue * index[month - 1] / 12 / days / line_value
    return rates


def simulate(
    catalog: Catalog,
    calendar: Calendar,
    promos: list[Promo],
    rates: dict[tuple[int, int], float],
    rng: np.random.Generator,
    collect: bool,
) -> Run:
    n = catalog.size
    units = catalog.units_per_line
    weekday = np.array(A.WEEKDAY) / np.mean(A.WEEKDAY)
    l3_size = np.bincount(catalog.l3).astype(float)
    mid_2024 = calendar.day(dt.date(2024, 7, 1))
    s1_first, s1_last = (calendar.day(d) for d in A.S1_ORDER_WINDOW)
    delivery_days = A.REVIEW_PERIOD_DAYS + A.SAFETY_STOCK_DAYS

    def daily_units(t: int) -> np.ndarray:
        y, m = int(calendar.year[t]), int(calendar.month[t])
        growth = np.exp(catalog.log_growth * (t - mid_2024) / 365)
        return catalog.share * rates[(y, m)] * growth * units

    def target_stock(t: int) -> np.ndarray:
        wanted = daily_units(t) * (catalog.lead_time + delivery_days)
        return np.maximum(np.ceil(wanted / units), 1) * units

    start = target_stock(0)
    start = start * rng.uniform(0.6, 1.2, n)
    overstock = rng.random(n) < A.OVERSTOCK_SHARE
    start[overstock] *= rng.uniform(3, 6, int(overstock.sum()))
    on_hand = (np.ceil(start / units) * units).astype(np.int64)
    on_order = np.zeros(n, dtype=np.int64)
    arrivals: dict[int, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    by_start = defaultdict(list)
    for p in promos:
        by_start[p.start].append(p)
    active: list[Promo] = []
    was_promoted = np.zeros(n, dtype=bool)
    dip_until = np.full(n, -1)

    run = Run(revenue_by_month=defaultdict(float), s1_stockout_days=defaultdict(int))
    parts: dict[str, list[np.ndarray]] = defaultdict(list)

    for t in range(calendar.days):
        y, m = int(calendar.year[t]), int(calendar.month[t])
        for idx, qty in arrivals.pop(t, []):
            np.add.at(on_hand, idx, qty)
            np.subtract.at(on_order, idx, qty)

        active = [p for p in active if p.end >= t] + by_start.get(t, [])
        discount = np.zeros(n)
        for p in active:
            discount[p.products] = np.maximum(discount[p.products], p.discount)
        promoted = discount > 0
        dip_until[was_promoted & ~promoted] = t + A.PULL_FORWARD_DAYS
        was_promoted = promoted

        promoted_share = (
            np.bincount(catalog.l3, weights=promoted.astype(float), minlength=l3_size.size)
            / l3_size
        )
        effect = np.where(
            promoted,
            (1 - discount) ** -A.ELASTICITY,
            1 - A.CANNIBALISATION * promoted_share[catalog.l3],
        )
        effect = np.where(~promoted & (dip_until >= t), effect * A.PULL_FORWARD_FACTOR, effect)

        rate = daily_units(t) / units * weekday[calendar.weekday[t]] * effect
        demanded = rng.poisson(rate)
        sold = np.minimum(demanded, on_hand // units)
        on_hand -= sold * units
        run.demanded_lines += int(demanded.sum())
        run.lost_lines += int((demanded - sold).sum())

        price = np.round(catalog.list_cents[y] * (1 - discount)).astype(np.int64)
        run.revenue_by_month[(y, m)] += float(np.sum(sold * units * price)) / 100

        if m >= 10 and catalog.s1.any():
            run.s1_stockout_days[y] += int(np.sum(catalog.s1 & (on_hand < units)))

        if collect:
            selling = np.flatnonzero(sold)
            count = sold[selling]
            parts["day"].append(np.full(int(count.sum()), t, dtype=np.int32))
            parts["product"].append(np.repeat(selling, count))
            parts["price"].append(np.repeat(price[selling], count))
            parts["promo"].append(np.repeat(promoted[selling], count))

        if calendar.weekday[t] == 0:  # Monday: replenish toward the target
            gap = target_stock(t) - on_hand - on_order
            ordering = np.flatnonzero(gap > 0)
            quantity = (np.ceil(gap[ordering] / units[ordering]) * units[ordering]).astype(np.int64)
            lead = catalog.lead_time[ordering].copy()
            lead[rng.random(ordering.size) < A.SUPPLIER_DELAY_PROBABILITY] *= 3
            if s1_first <= t <= s1_last:
                lead[catalog.s1[ordering]] += A.S1_EXTRA_LEAD_DAYS
            on_order[ordering] += quantity
            for days in np.unique(lead):
                chosen = lead == days
                arrivals[t + int(days)].append((ordering[chosen], quantity[chosen]))

        if collect and calendar.weekday[t] == 6:  # Sunday: weekly stock snapshot
            run.inventory.append((t, on_hand.copy(), on_order.copy()))

    if collect:
        run.lines = {k: np.concatenate(v) for k, v in parts.items()}
    run.revenue_by_month = dict(run.revenue_by_month)
    run.s1_stockout_days = dict(run.s1_stockout_days)
    return run


def calibrate(
    catalog: Catalog,
    calendar: Calendar,
    promos: list[Promo],
    index: tuple[float, ...],
    seed: int,
    passes: int = CALIBRATION_PASSES,
    log: Callable[[str], None] = print,
) -> tuple[Run, dict[tuple[int, int], float]]:
    rates = initial_rates(catalog, calendar, index)
    for i in range(passes):
        run = simulate(
            catalog, calendar, promos, rates, np.random.default_rng([seed, i]), collect=False
        )
        worst = 0.0
        for (y, m), revenue in run.revenue_by_month.items():
            target = A.TARGETS[y].revenue * index[m - 1] / 12
            rates[(y, m)] *= target / revenue
            worst = max(worst, abs(revenue / target - 1))
        log(f"calibration pass {i + 1}: largest monthly revenue gap {worst:.1%}")
    run = simulate(
        catalog, calendar, promos, rates, np.random.default_rng([seed, passes]), collect=True
    )
    return run, rates


# ---------------------------------------------------------------------------
# Orders, costs, tables
# ---------------------------------------------------------------------------


def group_into_orders(
    calendar: Calendar, lines: dict[str, np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Order id and store for every line. Lines must be sorted by day."""
    order_id = np.empty(lines["day"].size, dtype=np.int64)
    store = np.empty(lines["day"].size, dtype=object)
    stores = sorted(A.STORE_OPENINGS)
    next_id = 1
    bounds = np.flatnonzero(np.diff(lines["day"])) + 1
    for begin, end in zip(np.r_[0, bounds], np.r_[bounds, lines["day"].size], strict=True):
        if begin == end:
            continue
        t = int(lines["day"][begin])
        y = int(calendar.year[t])
        count = end - begin
        revenue = float(np.sum(lines["price"][begin:end] * lines["units"][begin:end])) / 100
        spread = A.DAILY_AOV_SPREAD
        aov = A.TARGETS[y].average_order_value * math.exp(rng.normal(0, spread) - spread**2 / 2)
        orders = int(np.clip(round(revenue / aov), 1, count))
        cuts = (
            np.sort(rng.choice(np.arange(1, count), orders - 1, replace=False))
            if orders > 1
            else []
        )
        position = np.searchsorted(cuts, np.arange(count), side="right")
        order_of_line = np.empty(count, dtype=np.int64)
        order_of_line[rng.permutation(count)] = position
        order_id[begin:end] = next_id + order_of_line

        date = calendar.dates[t]
        open_stores = [s for s in stores if A.STORE_OPENINGS[s] <= date]
        in_store = rng.random(orders) < A.STORE_SHARE_PER_STORE * len(open_stores)
        channel = np.full(orders, A.ONLINE, dtype=object)
        if open_stores and in_store.any():
            channel[in_store] = rng.choice(open_stores, int(in_store.sum()))
        store[begin:end] = channel[order_of_line]
        next_id += orders
    return order_id, store


def calibrate_costs(
    catalog: Catalog, calendar: Calendar, lines: dict[str, np.ndarray]
) -> dict[int, np.ndarray]:
    """Scale each year's unit costs by one factor so its margin hits the 10-K figure."""
    year = calendar.year[lines["day"]]
    calibrated = {}
    for y, target in A.TARGETS.items():
        mine = year == y
        revenue = float(np.sum(lines["price"][mine] * lines["units"][mine]))
        cost = float(np.sum(catalog.cost_cents[y][lines["product"][mine]] * lines["units"][mine]))
        factor = (1 - target.gross_margin) * revenue / cost
        calibrated[y] = np.round(catalog.cost_cents[y] * factor).astype(np.int64)
    return calibrated


def measure(calendar: Calendar, sales: dict[str, np.ndarray]) -> dict[int, dict[str, float]]:
    year = calendar.year[sales["day"]]
    month = calendar.month[sales["day"]]
    result = {}
    for y in sorted(set(year.tolist())):
        mine = year == y
        revenue = float(np.sum(sales["revenue"][mine])) / 100
        cost = float(np.sum(sales["cost"][mine])) / 100
        q4 = float(np.sum(sales["revenue"][mine & (month >= 10)])) / 100
        orders = int(np.unique(sales["order_id"][mine]).size)
        result[y] = {
            "revenue": round(revenue, 2),
            "gross_margin": round(1 - cost / revenue, 4),
            "orders": orders,
            "lines": int(mine.sum()),
            "aov": round(revenue / orders, 2),
            "line_value": round(revenue / int(mine.sum()), 2),
            "q4_share": round(q4 / revenue, 4),
        }
    return result


def check(measured: dict[int, dict[str, float]], index: tuple[float, ...]) -> list[str]:
    failures = []
    for y, m in measured.items():
        target = A.TARGETS[y]
        if abs(m["gross_margin"] - target.gross_margin) > TOLERANCE["gross_margin"]:
            failures.append(
                f"{y} gross margin {m['gross_margin']:.4f} vs {target.gross_margin:.4f}"
            )
        if abs(m["aov"] / target.average_order_value - 1) > TOLERANCE["aov_ratio"]:
            hint = ""
            if m["line_value"] > target.average_order_value * (1 - TOLERANCE["aov_ratio"]):
                hint = (
                    f" (an order holds at least one line, so AOV cannot fall below the"
                    f" average line value, ${m['line_value']}: prices are too high for this target)"
                )
            failures.append(f"{y} AOV {m['aov']} vs {target.average_order_value}{hint}")
        if abs(m["q4_share"] - q4_share(index)) > TOLERANCE["q4_share"]:
            failures.append(f"{y} Q4 share {m['q4_share']:.4f} vs {q4_share(index):.4f}")
    return failures


def scenario_report(
    catalog: Catalog, calendar: Calendar, sales: dict[str, np.ndarray], run: Run
) -> dict[str, dict[str, float]]:
    year = calendar.year[sales["day"]]
    month = calendar.month[sales["day"]]
    product = sales["product"]
    sofas = np.array([p.category_l3 == A.S1_CATEGORY_L3 for p in catalog.products])[product]

    def total(mask: np.ndarray, column: str = "revenue") -> float:
        return float(np.sum(sales[column][mask])) / (100 if column != "units" else 1)

    q4 = month >= 10
    s1_before, s1_after = total(sofas & q4 & (year == 2024)), total(sofas & q4 & (year == 2025))
    flagged = int(catalog.s1.sum())
    q4_days = {y: int(np.sum((calendar.year == y) & (calendar.month >= 10))) for y in (2024, 2025)}

    rugs = catalog.l2[product] == catalog.s2_l2

    def margin(mask: np.ndarray) -> float:
        revenue = total(mask)
        return 1 - total(mask, "cost") / revenue if revenue else float("nan")

    return {
        "S1_sofas_q4": {
            "revenue_q4_2024": round(s1_before, 2),
            "revenue_q4_2025": round(s1_after, 2),
            "change": round(s1_after / s1_before - 1, 4) if s1_before else float("nan"),
            "top_sofas_out_of_stock_share_q4_2024": round(
                run.s1_stockout_days.get(2024, 0) / max(flagged * q4_days[2024], 1), 4
            ),
            "top_sofas_out_of_stock_share_q4_2025": round(
                run.s1_stockout_days.get(2025, 0) / max(flagged * q4_days[2025], 1), 4
            ),
        },
        "S2_area_rugs": {
            "margin_2024": round(margin(rugs & (year == 2024)), 4),
            "margin_2025": round(margin(rugs & (year == 2025)), 4),
            "units_2024": total(rugs & (year == 2024), "units"),
            "units_2025": total(rugs & (year == 2025), "units"),
        },
    }


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="snappy")
    tmp.replace(path)


def write_dim_product(catalog: Catalog, unit_cost: np.ndarray, out: Path) -> None:
    p = catalog.products
    table = pa.table(
        {
            "product_id": pa.array([x.product_id for x in p], pa.string()),
            "product_name": pa.array([x.product_name for x in p], pa.string()),
            "product_class": pa.array([x.product_class for x in p], pa.string()),
            "category_path": pa.array([x.category_path for x in p], pa.string()),
            "category_l1": pa.array([x.category_l1 for x in p], pa.string()),
            "category_l2": pa.array([x.category_l2 for x in p], pa.string()),
            "category_l3": pa.array([x.category_l3 for x in p], pa.string()),
            "list_price": cents_to_decimal(catalog.list_cents[2025], 10),
            "unit_cost": cents_to_decimal(unit_cost, 10),
            "average_rating": pa.array([x.average_rating for x in p], pa.float64()),
            "review_count": pa.array([x.review_count for x in p], pa.int32()),
        }
    )
    _write(table, out / "dim_product" / "part-0.parquet")


def _partitions(calendar: Calendar, days: np.ndarray):
    year, month = calendar.year[days], calendar.month[days]
    for y, m in sorted({(int(a), int(b)) for a, b in zip(year, month, strict=True)}):
        yield y, m, np.flatnonzero((year == y) & (month == m))


def write_fact_sales(
    catalog: Catalog, calendar: Calendar, sales: dict[str, np.ndarray], out: Path
) -> None:
    ids = np.array([p.product_id for p in catalog.products], dtype=object)
    dates = np.array(calendar.dates, dtype="datetime64[D]")
    for y, m, rows in _partitions(calendar, sales["day"]):
        rows = rows[np.lexsort((sales["order_id"][rows], sales["day"][rows]))]
        table = pa.table(
            {
                "order_id": pa.array(sales["order_id"][rows], pa.int64()),
                "order_date": pa.array(dates[sales["day"][rows]], pa.date32()),
                "product_id": pa.array(ids[sales["product"][rows]], pa.string()),
                "store_id": pa.array(sales["store"][rows], pa.string()),
                "units": pa.array(sales["units"][rows], pa.int32()),
                "revenue": cents_to_decimal(sales["revenue"][rows], 12),
                "cost": cents_to_decimal(sales["cost"][rows], 12),
                "promo_flag": pa.array(sales["promo"][rows], pa.bool_()),
            }
        )
        _write(table, out / "fact_sales" / f"year={y}" / f"month={m:02d}" / "part-0.parquet")


def write_fact_inventory(catalog: Catalog, calendar: Calendar, run: Run, out: Path) -> int:
    ids = pa.array([p.product_id for p in catalog.products], pa.string())
    by_month: dict[tuple[int, int], list[pa.Table]] = defaultdict(list)
    for t, on_hand, on_order in run.inventory:
        date = calendar.dates[t]
        by_month[(date.year, date.month)].append(
            pa.table(
                {
                    "product_id": ids,
                    "snapshot_date": pa.array([date] * len(ids), pa.date32()),
                    "units_on_hand": pa.array(on_hand, pa.int32()),
                    "units_on_order": pa.array(on_order, pa.int32()),
                }
            )
        )
    rows = 0
    for (y, m), tables in sorted(by_month.items()):
        table = pa.concat_tables(tables)
        rows += table.num_rows
        _write(table, out / "fact_inventory" / f"year={y}" / f"month={m:02d}" / "part-0.parquet")
    return rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def generate(
    products: list[Product],
    index: tuple[float, ...],
    out: Path,
    seed: int = DEFAULT_SEED,
    first: dt.date = A.FIRST_DAY,
    last: dt.date = A.LAST_DAY,
    log: Callable[[str], None] = print,
) -> dict:
    rng = np.random.default_rng(seed)
    catalog = build_catalog(products, rng)
    calendar = Calendar.between(first, last)
    promos = build_promotions(catalog, calendar, rng)
    log(f"{catalog.size} products, {calendar.days} days, {len(promos)} promotions")

    run, _ = calibrate(catalog, calendar, promos, index, seed, log=log)
    lines = run.lines
    lines["units"] = catalog.units_per_line[lines["product"]]
    lines["order_id"], lines["store"] = group_into_orders(calendar, lines, rng)
    cost = calibrate_costs(catalog, calendar, lines)
    line_year = calendar.year[lines["day"]]
    unit_cost = np.where(
        line_year == 2024, cost[2024][lines["product"]], cost[2025][lines["product"]]
    )
    lines["revenue"] = lines["price"] * lines["units"]
    lines["cost"] = unit_cost * lines["units"]

    measured = measure(calendar, lines)
    scenarios = scenario_report(catalog, calendar, lines, run)

    write_dim_product(catalog, cost[2025], out)
    write_fact_sales(catalog, calendar, lines, out)
    inventory_rows = write_fact_inventory(catalog, calendar, run, out)

    manifest = {
        "generated_by": "ingest.synth",
        "seed": seed,
        "scale": f"1:{A.SCALE}",
        "period": [first.isoformat(), last.isoformat()],
        "is_synthetic": {
            "dim_product": "prices and costs only",
            "fact_sales": True,
            "fact_inventory": True,
        },
        "targets": {
            str(y): {
                "revenue": round(t.revenue, 2),
                "gross_margin": round(t.gross_margin, 4),
                "aov": t.average_order_value,
                "q4_share": round(q4_share(index), 4),
            }
            for y, t in A.TARGETS.items()
        },
        "measured": {str(y): v for y, v in measured.items()},
        "fill_rate": round(1 - run.lost_lines / max(run.demanded_lines, 1), 4),
        "rows": {
            "dim_product": catalog.size,
            "fact_sales": int(lines["day"].size),
            "fact_inventory": inventory_rows,
        },
        "scenarios": scenarios,
        "failures": check(measured, index),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wands", type=Path, required=True, help="WANDS dataset/product.csv")
    parser.add_argument("--census", type=Path, required=True, help="FRED CSV of MRTSSM442USN")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    for path in (args.wands, args.census):
        if not path.exists():
            parser.error(f"not found: {path}")
    index = read_index(args.census)
    manifest = generate(read_catalog(args.wands), index, args.out, seed=args.seed)

    print(
        json.dumps({"measured": manifest["measured"], "scenarios": manifest["scenarios"]}, indent=2)
    )
    print(f"fill rate {manifest['fill_rate']:.1%}; rows {manifest['rows']}")
    if manifest["failures"]:
        print("BENCHMARKS MISSED:\n  " + "\n  ".join(manifest["failures"]), file=sys.stderr)
        return 1
    print(f"BENCHMARKS MET. Output in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
