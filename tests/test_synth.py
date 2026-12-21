"""Tests for the sales and inventory generator.

The generator runs once, on a small made-up catalog at 1:1000 instead of
1:100, so the suite stays fast; every test below reads that one output.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ingest import assumptions as A
from ingest.catalog import Product
from ingest.synth import Calendar, cents_to_decimal, generate, group_into_orders

INDEX = (0.902, 0.895, 1.027, 0.962, 1.011, 0.982, 0.997, 1.037, 0.995, 0.996, 1.086, 1.109)

# A mix of dear and cheap items, as in the real catalog: the average order
# value cannot fall below the average line value, so a catalog of sofas alone
# could never reach $312 (test_aov_below_the_line_value_is_explained).
GROUPS = [
    ("Furniture / Living Room Furniture / Sofas", "Sofas", 30),
    ("Rugs / Area Rugs / 5' x 8' Area Rugs", "Area Rugs", 60),
    ("Furniture / Kitchen & Dining Furniture / Dining Chairs", "Dining Chairs", 40),
    ("Décor & Pillows / Decorative Pillows & Blankets / Throw Pillows", "Accent Pillows", 60),
    ("Lighting / Ceiling Lights / Chandeliers", "Chandeliers", 20),
    ("Rugs / Doormats / Outdoor Doormats", "Doormats", 80),
    ("Kitchen & Tabletop / Kitchen Linens / Kitchen Mats", "Kitchen Mats", 60),
    ("", "", 20),
]


def small_catalog() -> list[Product]:
    rng = np.random.default_rng(7)
    products = []
    for path, product_class, count in GROUPS:
        levels = (
            (path.split(" / ") + ["Unspecified"] * 3)[:3]
            if path
            else ["Uncategorized", "Unspecified", "Unspecified"]
        )
        for _ in range(count):
            i = len(products)
            products.append(
                Product(
                    product_id=str(i),
                    product_name=f"item {i}",
                    product_class=product_class,
                    primary_class=product_class,
                    category_path=path,
                    category_l1=levels[0],
                    category_l2=levels[1],
                    category_l3=levels[2],
                    average_rating=4.0,
                    review_count=int(rng.lognormal(4, 1.5)) if i % 9 else None,
                )
            )
    return products


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    out = tmp_path_factory.mktemp("curated")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(A, "SCALE", 1000)
        manifest = generate(small_catalog(), INDEX, out, seed=11, log=lambda _: None)
    return out, manifest


def test_cents_become_exact_decimals():
    array = cents_to_decimal(np.array([12345, -5, 0, 99_999_999_999]), 12)
    assert array.type == pa.decimal128(12, 2)
    assert array.to_pylist() == [
        Decimal("123.45"),
        Decimal("-0.05"),
        Decimal("0.00"),
        Decimal("999999999.99"),
    ]
    with pytest.raises(ValueError, match="too large"):
        cents_to_decimal(np.array([10**12]), 12)


def test_event_dates_follow_the_sources_and_the_calendar():
    by_name = {e.name: (e.start, e.end) for e in A.events(2024)}
    assert by_name["way_day"] == (dt.date(2024, 5, 4), dt.date(2024, 5, 6))
    assert by_name["memorial_day"] == (dt.date(2024, 5, 24), dt.date(2024, 5, 27))
    assert by_name["labor_day"] == (dt.date(2024, 8, 30), dt.date(2024, 9, 2))
    assert by_name["black_friday_cyber_monday"] == (dt.date(2024, 11, 29), dt.date(2024, 12, 2))
    later = {e.name: (e.start, e.end) for e in A.events(2025)}
    assert later["way_day"] == (dt.date(2025, 4, 26), dt.date(2025, 4, 28))
    assert later["black_friday_cyber_monday"] == (dt.date(2025, 11, 28), dt.date(2025, 12, 1))


def test_orders_land_on_the_target_aov_and_cover_every_line():
    calendar = Calendar.between(dt.date(2025, 3, 3), dt.date(2025, 3, 9))
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(7), 300).astype(np.int32)
    lines = {
        "day": days,
        "price": rng.integers(5_000, 40_000, days.size),
        "units": np.ones(days.size, dtype=np.int64),
    }
    order_id, store = group_into_orders(calendar, lines, rng)
    revenue = float(np.sum(lines["price"])) / 100
    assert abs(revenue / np.unique(order_id).size / 312 - 1) < 0.03
    assert set(store) <= {A.ONLINE, *A.STORE_OPENINGS}
    # An order never spans two days or two channels.
    for oid in np.unique(order_id)[:200]:
        mine = order_id == oid
        assert np.unique(days[mine]).size == 1 and len(set(store[mine])) == 1


def test_the_output_meets_the_10k_benchmarks(output):
    _, manifest = output
    assert manifest["failures"] == []
    for year, measured in manifest["measured"].items():
        target = A.TARGETS[int(year)]
        assert abs(measured["gross_margin"] - target.gross_margin) < 0.005
        assert abs(measured["aov"] / target.average_order_value - 1) < 0.02
    assert json.loads((output[0] / "manifest.json").read_text()) == json.loads(json.dumps(manifest))


def test_tables_have_the_schema_the_ddl_declares(output):
    out, manifest = output
    sales = pq.read_table(out / "fact_sales" / "year=2025" / "month=12" / "part-0.parquet")
    assert sales.schema.field("order_date").type == pa.date32()
    assert sales.schema.field("revenue").type == pa.decimal128(12, 2)
    assert sales.schema.field("promo_flag").type == pa.bool_()
    partitions = sorted(
        p.relative_to(out / "fact_sales").as_posix() for p in (out / "fact_sales").glob("*/*")
    )
    assert len(partitions) == 24 and partitions[0] == "year=2024/month=01"
    dim = pq.read_table(out / "dim_product" / "part-0.parquet")
    assert dim.num_rows == manifest["rows"]["dim_product"]
    assert dim.schema.field("list_price").type == pa.decimal128(10, 2)


def test_revenue_in_the_files_is_exactly_what_was_measured(output):
    out, manifest = output
    total = {}
    for path in (out / "fact_sales").glob("year=*/month=*/part-0.parquet"):
        year = int(path.parts[-3].split("=")[1])
        cents = sum(
            int(v * 100) for v in pq.read_table(path, columns=["revenue"]).column(0).to_pylist()
        )
        total[year] = total.get(year, 0) + cents
    for year, cents in total.items():
        assert cents == round(manifest["measured"][str(year)]["revenue"] * 100)


def test_stock_is_never_negative_and_snapshots_are_sundays(output):
    out, _ = output
    inventory = pq.read_table(out / "fact_inventory")
    assert min(inventory.column("units_on_hand").to_pylist()) >= 0
    assert min(inventory.column("units_on_order").to_pylist()) >= 0
    dates = set(inventory.column("snapshot_date").to_pylist())
    assert dates and all(d.weekday() == 6 for d in dates)


def test_some_demand_goes_unmet(output):
    _, manifest = output
    assert 0.8 < manifest["fill_rate"] < 1.0  # a sale needs stock, so some sales are lost


def test_planted_scenarios_move_the_way_they_were_planted(output):
    _, manifest = output
    s1, s2 = manifest["scenarios"]["S1_sofas_q4"], manifest["scenarios"]["S2_area_rugs"]
    assert s1["top_sofas_out_of_stock_share_q4_2025"] > s1["top_sofas_out_of_stock_share_q4_2024"]
    assert s2["margin_2025"] < s2["margin_2024"]


def test_aov_below_the_line_value_is_explained():
    from ingest.synth import check

    measured = {
        2025: {"gross_margin": 0.3022, "aov": 520.0, "line_value": 520.0, "q4_share": 0.266}
    }
    (failure,) = check(measured, INDEX)
    assert "cannot fall below the average line value" in failure
