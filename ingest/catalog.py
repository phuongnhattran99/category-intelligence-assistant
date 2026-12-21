"""Read the WANDS product file into catalog rows: the real half of dim_product.

WANDS is Wayfair's public product-search dataset (MIT licence). Its
product.csv is tab-separated despite the name, with a header row and the
columns product_id, product_name, product_class, "category hierarchy" (with a
space), product_description, product_features, rating_count, average_rating
and review_count.

What the real file holds (checked 15/11 on all 42,994 rows):

- The hierarchy separates levels with " / " (space, slash, space). A bare "/"
  also occurs inside level names ("Clips/Clamps"), so splitting on "/" alone
  would invent levels.
- 1,556 products have no hierarchy at all; they get category_l1
  "Uncategorized" rather than being dropped, because they still sell.
- Depth runs from 1 to 6. Sofas sit at level 3
  ("Furniture / Living Room Furniture / Sofas"), so a category manager's
  "category" is usually level 3, not level 2.
- product_class can hold several classes joined by "|" ("Sofas|Sectionals").
  It is kept as WANDS wrote it; primary_class is the first one.
- A few top levels are site navigation, not merchandise ("Sale",
  "Browse By Brand", "Shop Product Type"). They are kept as they are: 0.4% of
  products, and rewriting them would mean guessing.

Prices and costs are not here: WANDS has none. ingest.synth adds them, as
assumptions, and labels them so.

Usage (the module has no CLI of its own; ingest.synth reads the file):
    from ingest.catalog import read_catalog
    products = read_catalog(Path("data/raw/wands/dataset/product.csv"))
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

LEVEL_SEPARATOR = " / "
CLASS_SEPARATOR = "|"
NO_CATEGORY = "Uncategorized"
NO_LEVEL = "Unspecified"

EXPECTED_COLUMNS = (
    "product_id",
    "product_name",
    "product_class",
    "category hierarchy",
    "rating_count",
    "average_rating",
    "review_count",
)


@dataclass(frozen=True)
class Product:
    product_id: str
    product_name: str
    product_class: str
    primary_class: str
    category_path: str
    category_l1: str
    category_l2: str
    category_l3: str
    average_rating: float | None
    review_count: int | None


def split_hierarchy(path: str) -> tuple[str, str, str]:
    """Return levels 1-3 of a WANDS hierarchy, filling the missing ones."""
    levels = [part.strip() for part in path.split(LEVEL_SEPARATOR) if part.strip()]
    if not levels:
        return NO_CATEGORY, NO_LEVEL, NO_LEVEL
    levels += [NO_LEVEL] * (3 - len(levels))
    return levels[0], levels[1], levels[2]


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value == value else None  # NaN is missing too


def parse_row(row: dict[str, str]) -> Product:
    path = (row["category hierarchy"] or "").strip()
    l1, l2, l3 = split_hierarchy(path)
    product_class = (row["product_class"] or "").strip()
    classes = [c.strip() for c in product_class.split(CLASS_SEPARATOR) if c.strip()]
    reviews = _number(row["review_count"])
    return Product(
        product_id=row["product_id"].strip(),
        product_name=(row["product_name"] or "").strip(),
        product_class=product_class,
        primary_class=classes[0] if classes else "",
        category_path=path,
        category_l1=l1,
        category_l2=l2,
        category_l3=l3,
        average_rating=_number(row["average_rating"]),
        review_count=int(reviews) if reviews is not None else None,
    )


def parse_rows(lines: Iterable[str]) -> list[Product]:
    reader = csv.DictReader(lines, delimiter="\t")
    missing = [c for c in EXPECTED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(
            f"not a WANDS product file: missing columns {missing}; got {reader.fieldnames}"
        )
    products = [parse_row(row) for row in reader]
    ids = [p.product_id for p in products]
    if len(set(ids)) != len(ids):
        raise ValueError("product_id is not unique")
    return products


def read_catalog(path: Path) -> list[Product]:
    csv.field_size_limit(1 << 30)  # descriptions and feature lists run long
    with path.open(newline="", encoding="utf-8") as f:
        return parse_rows(f)
