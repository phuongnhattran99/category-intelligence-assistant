"""Every number the sales generator uses, each marked as sourced or assumed.

SOURCED values come from a document and say which. ASSUMED values are
judgement: order-of-magnitude choices for a furniture e-tailer, written down
so that nobody mistakes them for data. Nothing in fact_sales or
fact_inventory is real; the catalog and its hierarchy are.

The calibration targets are the only numbers the output is held to:
gross margin, average order value and the seasonal shape. Everything below
them shapes the data inside those totals.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Calibration targets. SOURCED: Wayfair 10-K FY2025, "Key Financial Statement
# Metrics" and "Key Operating Metrics" (net revenue and gross profit in $M).
# ---------------------------------------------------------------------------

SCALE = 100  # 1:100 of Wayfair: ~400k orders a year instead of 40M (chosen 15/11)


@dataclass(frozen=True)
class YearTarget:
    net_revenue_musd: float
    gross_profit_musd: float
    average_order_value: float

    @property
    def revenue(self) -> float:
        return self.net_revenue_musd * 1e6 / SCALE

    @property
    def gross_margin(self) -> float:
        return self.gross_profit_musd / self.net_revenue_musd


TARGETS = {
    2024: YearTarget(net_revenue_musd=11_851, gross_profit_musd=3_574, average_order_value=300),
    2025: YearTarget(net_revenue_musd=12_457, gross_profit_musd=3_765, average_order_value=312),
}
# SOURCED: Q4 2025 net revenue of ~$3.3B on $12,457M for the year (10-K).
Q4_SHARE_WAYFAIR = 0.265
FIRST_DAY = dt.date(2024, 1, 1)
LAST_DAY = dt.date(2025, 12, 31)

# ---------------------------------------------------------------------------
# Promotion calendar.
# ---------------------------------------------------------------------------

# SOURCED: Wayfair press releases on aboutwayfair.com — "Save the date: Wayfair
# to host Way Day May 4-6" (24/4/2024) and "Way Day returns April 26-28" (2025).
WAY_DAY = {
    2024: (dt.date(2024, 5, 4), dt.date(2024, 5, 6)),
    2025: (dt.date(2025, 4, 26), dt.date(2025, 4, 28)),
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday of a month (n=-1 for the last); Monday is 0."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    nxt = dt.date(year + month // 12, month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


@dataclass(frozen=True)
class Event:
    name: str
    start: dt.date
    end: dt.date  # inclusive
    product_share: float  # ASSUMED: share of products discounted
    discount: tuple[float, float]  # ASSUMED: discount range


def events(year: int) -> list[Event]:
    """Sitewide sale events. Holiday dates follow the US calendar rules."""
    memorial = _nth_weekday(year, 5, 0, -1)  # last Monday of May
    labor = _nth_weekday(year, 9, 0, 1)  # first Monday of September
    thanksgiving = _nth_weekday(year, 11, 3, 4)  # fourth Thursday of November
    way_start, way_end = WAY_DAY[year]
    return [
        Event("way_day", way_start, way_end, 0.40, (0.20, 0.40)),
        Event("memorial_day", memorial - dt.timedelta(days=3), memorial, 0.25, (0.15, 0.30)),
        Event("july_4th", dt.date(year, 7, 1), dt.date(year, 7, 7), 0.20, (0.10, 0.25)),
        Event("labor_day", labor - dt.timedelta(days=3), labor, 0.25, (0.15, 0.30)),
        Event(
            "black_friday_cyber_monday",
            thanksgiving + dt.timedelta(days=1),
            thanksgiving + dt.timedelta(days=4),
            0.35,
            (0.20, 0.40),
        ),
    ]


# ASSUMED: category promotions outside the events. Each level-2 category runs
# one in a given month with this probability, on a share of its products.
CATEGORY_PROMO_PROBABILITY = 0.8
CATEGORY_PROMO_SHARE = 0.30
CATEGORY_PROMO_DISCOUNT = (0.10, 0.25)
CATEGORY_PROMO_DAYS = (7, 10)

# ASSUMED: how demand answers a discount d.
ELASTICITY = 2.0  # lift = (1 - d) ** -ELASTICITY: 20% off sells ~1.56x
CANNIBALISATION = 0.30  # full-price items lose this x the promoted share of their class
PULL_FORWARD_FACTOR = 0.85  # demand after a promotion ends ...
PULL_FORWARD_DAYS = 10  # ... for this many days (customers bought early)

# ---------------------------------------------------------------------------
# Prices, margins, lead times. All ASSUMED, by product class where one is
# listed and by level-1 category otherwise. Prices are 2025 list prices in USD
# (median of a lognormal); 2024 prices are lower by PRICE_INCREASE_2025.
# ---------------------------------------------------------------------------

PRICE_SIGMA = 0.6

PRICE_BY_CLASS = {
    "Sofas": 900,
    "Sectionals": 1400,
    "Patio Sofas": 700,
    "Accent Chairs": 300,
    "Recliners": 450,
    "Coffee & Cocktail Tables": 250,
    "End Tables": 130,
    "Sofa & Console Tables": 220,
    "TV Stands & Entertainment Centers": 300,
    "Bookcases": 200,
    "Beds": 450,
    "Kids Beds": 350,
    "Headboards": 200,
    "Dressers & Chests": 450,
    "Nightstands": 180,
    "Dining Tables": 450,
    "Dining Table Sets": 650,
    "Dining Chairs": 130,
    "Bar Stools": 120,
    "Desks": 250,
    "Office Chairs": 200,
    "Outdoor Conversation Sets": 900,
    "Area Rugs": 180,
    "Kitchen Mats": 40,
    "Doormats": 35,
    "Accent Pillows": 35,
    "Wall Art": 90,
    "Wall Décor": 70,
    "Wall & Accent Mirrors": 150,
    "Curtains & Drapes": 45,
    "Bedding Sets": 110,
    "Sheets And Sheet Sets": 60,
    "Vanities": 600,
    "Bathroom Sink Faucets": 150,
    "Floor & Wall Tile": 60,
    "Cabinet and Drawer Pulls": 15,
    "Chandeliers": 300,
    "Table Lamps": 80,
    "Vanity Lighting": 120,
    "Light Bulbs": 15,
    "Kitchen Islands": 400,
}
PRICE_BY_L1 = {
    "Furniture": 300,
    "Rugs": 180,
    "Décor & Pillows": 60,
    "Outdoor": 300,
    "Storage & Organization": 120,
    "Lighting": 140,
    "Bed & Bath": 80,
    "Kitchen & Tabletop": 60,
    "Baby & Kids": 150,
    "Home Improvement": 150,
    "Appliances": 600,
    "School Furniture and Supplies": 200,
    "Holiday Décor": 70,
    "Commercial Business Furniture": 400,
    "Pet": 70,
    "Contractor": 200,
}
PRICE_DEFAULT = 100

# Gross margin at list price, before promotions and before calibration. The
# generator then scales every cost by one factor per year so that the
# revenue-weighted margin lands on the 10-K figure; the ordering between
# categories is the assumption, the level is calibrated.
MARGIN_BY_L1 = {
    "Furniture": 0.31,
    "Rugs": 0.40,
    "Décor & Pillows": 0.42,
    "Lighting": 0.36,
    "Bed & Bath": 0.36,
    "Kitchen & Tabletop": 0.34,
    "Outdoor": 0.30,
    "Storage & Organization": 0.33,
    "Home Improvement": 0.25,
    "Appliances": 0.15,
    "Baby & Kids": 0.30,
    "Holiday Décor": 0.40,
}
MARGIN_DEFAULT = 0.30
MARGIN_SPREAD = 0.04  # product-level standard deviation around its category

# 2025 list prices over 2024, by level 1: tariff-exposed categories rose more.
# Order counts were flat (40M both years, 10-K), so most of the 5.1% revenue
# growth is price: AOV went from $300 to $312.
PRICE_INCREASE_2025 = {
    "Furniture": 0.05,
    "Outdoor": 0.05,
    "Lighting": 0.04,
    "Rugs": 0.03,
    "Home Improvement": 0.04,
    "Appliances": 0.03,
}
PRICE_INCREASE_DEFAULT = 0.035

LEAD_TIME_DAYS_BY_L1 = {
    "Furniture": 28,
    "Outdoor": 28,
    "Rugs": 21,
    "Lighting": 21,
    "Appliances": 10,
}
LEAD_TIME_DEFAULT = 14
SAFETY_STOCK_DAYS = 21  # gives a ~96% fill rate; 10 days gave 93%
REVIEW_PERIOD_DAYS = 7  # replenishment orders go out on Mondays
SUPPLIER_DELAY_PROBABILITY = 0.01  # a weekly order arrives 3x late
OVERSTOCK_SHARE = 0.06  # products that start the period with 3-6x their target stock

# Units in one order line. Chairs and stools sell in pairs, pillows often too.
UNITS_PER_LINE_BY_CLASS = {
    "Dining Chairs": 2,
    "Bar Stools": 2,
    "Accent Pillows": 2,
    "Stackable Chairs": 4,
    "Patio Dining Chairs": 2,
}

# Order-to-order variation of the average order value around the yearly target.
DAILY_AOV_SPREAD = 0.04

# ---------------------------------------------------------------------------
# Demand.
# ---------------------------------------------------------------------------

# ASSUMED: products without a review count still sell, a little.
MISSING_REVIEWS_WEIGHT = 3.0

# ASSUMED: review counts alone put appliances at 14% of revenue, out of line
# for a retailer whose 10-K leads with furniture and decor. This brings them
# to roughly 5%.
DEMAND_MULTIPLIER_BY_L1 = {"Appliances": 0.35}
DEMAND_NOISE_SIGMA = 0.5  # popularity is not exactly proportional to reviews

# ASSUMED: online orders by weekday, Monday first; normalised by the generator.
WEEKDAY = (1.08, 1.04, 1.00, 0.98, 0.92, 0.95, 1.03)

# ASSUMED: unit growth 2025 over 2024 by level-2 category: mean 0, spread 5%.
# Price, not volume, carries the company's growth.
CATEGORY_GROWTH_SPREAD = 0.05

# ---------------------------------------------------------------------------
# Stores. SOURCED: 12 physical stores, excluding outlets, in 4 states at the
# end of 2025 (10-K, Item 1). ASSUMED: which opened when, and their share.
# Store ids are anonymous on purpose; the 10-K does not list the stores.
# ---------------------------------------------------------------------------

STORE_OPENINGS = {
    **{f"store_{i:02d}": dt.date(2023, 1, 1) for i in range(1, 9)},
    "store_09": dt.date(2024, 5, 15),
    "store_10": dt.date(2025, 3, 1),
    "store_11": dt.date(2025, 8, 15),
    "store_12": dt.date(2025, 10, 15),
}
STORE_SHARE_PER_STORE = 0.0017  # ~2% of orders once all 12 are open
ONLINE = "online"

# ---------------------------------------------------------------------------
# Planted scenarios: patterns put in on purpose so that the agent has
# something real to find and the week-4 evaluation has known answers.
# ---------------------------------------------------------------------------

# S1: in autumn 2025, the best-selling sofas' supplier slips. Replenishment
# orders placed in the window arrive this many days late, so the top sellers
# run out through Q4 and the category falls against Q4 2024. Selected by
# level 3, where "Sofas" sits in the WANDS hierarchy.
S1_CATEGORY_L3 = "Sofas"
S1_TOP_SHARE = 0.10  # the top 10% of sofas by demand
S1_ORDER_WINDOW = (dt.date(2025, 9, 1), dt.date(2025, 11, 30))
# Tuned 15/11 on seed 2025: without S1, sofa Q4 revenue grows ~6% (mostly
# price); with 25 extra days it falls ~9% below Q4 2024, and the top sofas are
# out of stock on ~31% of Q4 days instead of ~8%. The exact figures move with
# any change to the generator; the manifest records the ones written.
S1_EXTRA_LEAD_DAYS = 25

# S2: in 2025, area rugs are promoted harder: more often, on more products,
# with deeper discounts. Units rise and the category's margin falls.
S2_CATEGORY_L2 = "Area Rugs"
S2_YEAR = 2025
S2_PROMO_PROBABILITY = 1.0
S2_PROMO_SHARE = 0.50
S2_PROMO_DISCOUNT = (0.25, 0.35)
