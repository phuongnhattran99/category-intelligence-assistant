"""Tests for the WANDS catalog reader."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingest.catalog import NO_CATEGORY, NO_LEVEL, parse_rows, read_catalog, split_hierarchy

REAL_FILE = Path(__file__).resolve().parents[1] / "data/raw/wands/dataset/product.csv"

HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\tproduct_description\t"
    "product_features\trating_count\taverage_rating\treview_count\n"
)


def tsv(*rows: str) -> list[str]:
    return [HEADER, *(r + "\n" for r in rows)]


def test_levels_split_on_spaced_slash_only():
    assert split_hierarchy("Furniture / Living Room Furniture / Sofas") == (
        "Furniture",
        "Living Room Furniture",
        "Sofas",
    )
    assert split_hierarchy("Clips/Clamps / Spring Clamps") == (
        "Clips/Clamps",
        "Spring Clamps",
        NO_LEVEL,
    )
    assert split_hierarchy("") == (NO_CATEGORY, NO_LEVEL, NO_LEVEL)
    assert split_hierarchy("A / B / C / D / E")[2] == "C"


def test_rows_keep_raw_values_and_parse_numbers():
    (sofa, bare) = parse_rows(
        tsv(
            "7\tgrey sofa\tSofas|Sectionals\tFurniture / Living Room Furniture / Sofas\td\tf\t12.0\t4.5\t11.0",
            "8\tmystery\t\t\td\tf\t\t\t",
        )
    )
    assert sofa.product_class == "Sofas|Sectionals" and sofa.primary_class == "Sofas"
    assert (sofa.category_l1, sofa.category_l3) == ("Furniture", "Sofas")
    assert (sofa.review_count, sofa.average_rating) == (11, 4.5)
    assert bare.category_l1 == NO_CATEGORY and bare.primary_class == ""
    assert bare.review_count is None and bare.average_rating is None


def test_a_file_without_the_wands_columns_is_refused():
    with pytest.raises(ValueError, match="not a WANDS product file"):
        parse_rows(["product_id,product_name\n", "1,x\n"])


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError, match="not unique"):
        parse_rows(tsv("1\ta\t\t\t\t\t\t\t", "1\tb\t\t\t\t\t\t\t"))


@pytest.mark.skipif(not REAL_FILE.exists(), reason="WANDS is not committed")
def test_the_real_file_matches_what_was_measured():
    products = read_catalog(REAL_FILE)
    assert len(products) == 42_994
    assert sum(p.category_l1 == NO_CATEGORY for p in products) == 1_556
    assert sum(p.category_l3 == "Sofas" for p in products) >= 400
