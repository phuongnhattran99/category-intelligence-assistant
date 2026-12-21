"""The category allow-list builder, against a stubbed query. No AWS."""

import json

from app.tools.catalog import CategoryCatalog
from ingest import category_list
from ingest.athena import Result

ROWS = [
    ["1", "Furniture", "9000"],
    ["1", "Uncategorized", "300"],
    ["2", "Area Rugs", "1331"],
    ["2", "Unspecified", "120"],
    ["3", "Sofas", "494"],
    ["3", None, "7"],
]


def test_placeholders_and_blanks_are_left_out():
    names = [c["name"] for c in category_list.build(ROWS)]
    assert names == ["Furniture", "Area Rugs", "Sofas"]


def test_writes_a_list_the_catalog_can_load(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        category_list, "execute", lambda *a, **k: Result(["l", "n", "p"], ROWS, 5_000)
    )
    out = tmp_path / "categories.json"
    assert category_list.main(["--out", str(out)], client=object()) == 0
    data = json.loads(out.read_text())
    assert data["source"] == "ci_dev_catalog.dim_product"
    catalog = CategoryCatalog.load(out)
    assert catalog.resolve("sofa").level == 3
    assert catalog.resolve("Area Rugs").level == 2
    assert "levels 1/2/3: 1/1/1" in capsys.readouterr().out
