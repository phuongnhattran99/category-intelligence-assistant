"""ingest.wands_text: one text per WANDS product, cut at a feature boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingest.embed import read_chunks
from ingest.wands_text import (
    EXPECTED_COUNTS,
    main,
    product_text,
    read_labels,
    read_products,
    read_queries,
    render_features,
    sample,
)

WANDS = Path(__file__).resolve().parents[1] / "data" / "raw" / "wands" / "dataset"
needs_wands = pytest.mark.skipif(
    not (WANDS / "product.csv").exists(), reason="WANDS is not downloaded (data/ is ignored)"
)

PRODUCT_HEADER = (
    "product_id\tproduct_name\tproduct_class\tcategory hierarchy\tproduct_description"
    "\tproduct_features\trating_count\taverage_rating\treview_count\n"
)


def write_dataset(root: Path, products: list[str], labels: str = "Exact") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "product.csv").write_text(PRODUCT_HEADER + "".join(products), encoding="utf-8")
    (root / "query.csv").write_text(
        "query_id\tquery\tquery_class\n0\tsalon chair\tSalon Chairs\n1\tsmall rug\tRugs\n",
        encoding="utf-8",
    )
    (root / "label.csv").write_text(
        f"id\tquery_id\tproduct_id\tlabel\n0\t0\t1\t{labels}\n1\t1\t2\tPartial\n",
        encoding="utf-8",
    )
    return root


ROW_FULL = (
    "1\tsofa one\tSofas\tFurniture / Living Room Furniture / Sofas\tsoft and wide ."
    "\tcolor : gray|primarymaterial:linen\t1\t4.5\t3\n"
)
ROW_NO_DESC = "2\trug two\tArea Rugs\tRugs / Area Rugs\t\tcolor : blue\t\t\t\n"


def test_fields_in_order_and_empty_fields_leave_no_blank_line():
    text, cut = product_text("sofa one", "Sofas", "Furniture / Sofas", "", "color : gray", None)
    assert text == "sofa one\nSofas\nFurniture / Sofas\ncolor: gray"
    assert not cut
    assert "\n\n" not in text


def test_features_are_rendered_key_value():
    assert render_features("color : white|capacity:112| |theme : no theme") == [
        "color: white",
        "capacity: 112",
        "theme: no theme",
    ]
    assert render_features("handmade") == ["handmade"]


def test_cap_drops_whole_features_from_the_tail():
    features = "|".join(f"feature{i} : value{i}" for i in range(20))
    full, _ = product_text("chair", "Chairs", "Furniture", "a chair .", features, None)
    for cap in range(25, len(full) + 5, 7):
        text, cut = product_text("chair", "Chairs", "Furniture", "a chair .", features, cap)
        assert len(text) <= cap
        assert cut == (len(full) > cap)
        assert full.startswith(text)
        last = text.split("\n")[-1]
        if last.startswith("feature"):
            # Never half a feature: the last one kept is whole.
            assert last.split("; ")[-1] in [f"feature{i}: value{i}" for i in range(20)]


def test_a_long_description_is_cut_at_a_word_and_no_feature_follows():
    description = " ".join(f"word{i}" for i in range(100))
    text, cut = product_text("lamp", "Lamps", "Lighting", description, "color : red", 60)
    assert cut and len(text) <= 60
    assert "color" not in text
    assert text.split("\n")[-1].split(" ")[-1] in description.split(" ")


def test_a_head_longer_than_the_cap_is_cut_too():
    text, cut = product_text("x" * 50, "Class", "Cat", "", "", 20)
    assert cut and len(text) == 20


def test_read_products_and_main_write_what_ingest_embed_reads(tmp_path):
    root = write_dataset(tmp_path / "dataset", [ROW_FULL, ROW_NO_DESC])
    products = read_products(root / "product.csv", 200)
    assert [p.product_id for p in products] == ["1", "2"]
    assert products[1].text == "rug two\nArea Rugs\nRugs / Area Rugs\ncolor: blue"

    out = tmp_path / "out" / "products.jsonl"
    queries_out = tmp_path / "out" / "queries.jsonl"
    main(
        ["--wands", str(root), "--out", str(out), "--queries-out", str(queries_out), "--any-counts"]
    )
    items = read_chunks(out)
    assert [i.chunk_id for i in items] == ["1", "2"]
    assert all(i.est_tokens > 0 for i in items)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["truncated"] is False
    assert [i.chunk_id for i in read_chunks(queries_out)] == ["q0", "q1"]


def test_main_stops_when_the_counts_are_not_wands(tmp_path):
    root = write_dataset(tmp_path / "dataset", [ROW_FULL])
    with pytest.raises(SystemExit) as stop:
        main(["--wands", str(root), "--out", str(tmp_path / "p.jsonl")])
    assert "Expected" in str(stop.value)
    assert not (tmp_path / "p.jsonl").exists()


def test_bad_files_fail_loudly(tmp_path):
    root = write_dataset(tmp_path / "dup", [ROW_FULL, ROW_FULL])
    with pytest.raises(ValueError, match="not unique"):
        read_products(root / "product.csv")
    (tmp_path / "comma.csv").write_text("product_id,product_name\n1,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        read_products(tmp_path / "comma.csv")
    root = write_dataset(tmp_path / "labels", [ROW_FULL], labels="Maybe")
    with pytest.raises(ValueError, match="unknown label"):
        read_labels(root / "label.csv")


def test_labels_carry_their_gain(tmp_path):
    root = write_dataset(tmp_path / "dataset", [ROW_FULL])
    assert [(x.label, x.gain) for x in read_labels(root / "label.csv")] == [
        ("Exact", 2),
        ("Partial", 1),
    ]


def test_sample_is_reproducible_and_in_file_order(tmp_path):
    rows = [ROW_FULL.replace("1\tsofa", f"{i}\tsofa", 1) for i in range(1, 51)]
    products = read_products(write_dataset(tmp_path / "d", rows) / "product.csv")
    first = sample(products, 10, seed=7)
    assert first == sample(products, 10, seed=7)
    assert first != sample(products, 10, seed=8)
    order = [products.index(p) for p in first]
    assert order == sorted(order) and len(first) == 10
    assert sample(products, 99, seed=7) == products


@needs_wands
def test_the_real_files_read_as_published():
    products = read_products(WANDS / "product.csv", 1200)
    counts = {
        "products": len(products),
        "queries": len(read_queries(WANDS / "query.csv")),
        "labels": len(read_labels(WANDS / "label.csv")),
    }
    assert counts == EXPECTED_COUNTS
    assert all(len(p.text) <= 1200 for p in products)
    assert sum(p.truncated for p in products) > 0
