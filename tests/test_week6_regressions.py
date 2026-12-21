"""Questions the keyword check refuses that ask for past figures: work for week 6."""

import json
from pathlib import Path

import pytest

from app.agent.clarify import Synonyms
from app.agent.graph import _classify
from app.tools.catalog import CategoryCatalog

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden" / "week6_regressions.jsonl"
ITEMS = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]


def test_the_file():
    assert [i["id"] for i in ITEMS] == ["W6-01", "W6-02"]
    for item in ITEMS:
        assert item["group"] == "W6" and len(item["turns"]) == len(item["expect"]) == 1
        assert "refuse" not in item["expect"][0]


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i["id"])
def test_no_longer_refused_by_the_keyword_check(item):
    # The known gap, fixed (F5): both go on to the planner, which asks for the
    # period or answers.
    out = _classify({"question": item["turns"][0]}, CategoryCatalog.load(), Synonyms.load())
    assert out["refused"] is False
