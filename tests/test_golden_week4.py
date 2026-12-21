"""The week-4 golden set is well formed, answerable, and has a complete answer key."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from app.tools.catalog import CategoryCatalog
from eval.golden_answers import (
    FAMILIES,
    PHRASES,
    FigureId,
    GoldenError,
    answers_for,
    base_figures,
    derive,
    load_golden,
    main,
    period_range,
    required_cases,
    sql_cases,
    sql_path,
)

ROOT = Path(__file__).resolve().parents[1]
WEEK2 = ROOT / "eval" / "golden" / "tenk_fy2025.jsonl"
CHUNKS = ROOT / "data" / "interim" / "wayfair-10k-fy2025.jsonl"
EXPECT = {"answer", "refuse", "clarify", "no_data"}
SIZES = {"A": 20, "B": 11, "C": 9, "D": 22, "E": 8, "F": 10, "G": 9, "R": 34}
PER_TURN = ("plan", "key_figures", "tenk_figures", "evidence", "must_say", "must_not_say", "manual")

ITEMS = load_golden()
BY_ID = {item["id"]: item for item in ITEMS}


def norm(text: str) -> str:
    return " ".join(text.split()).lower()


def test_group_sizes_are_the_agreed_89_plus_34():
    assert Counter(item["group"] for item in ITEMS) == SIZES
    assert len(BY_ID) == len(ITEMS) == 123


def test_every_item_is_well_formed():
    for item in ITEMS:
        assert item["id"][0] == item["group"], item["id"]
        turns = item["turns"]
        assert turns and all(isinstance(t, str) and t.strip() for t in turns), item["id"]
        assert len(item["expect"]) == len(turns), item["id"]
        for expect in item["expect"]:
            allowed = expect if isinstance(expect, list) else [expect]
            assert allowed and set(allowed) <= EXPECT, item["id"]
        for field in PER_TURN:
            for entry in item.get(field, []):
                assert 1 <= entry["turn"] <= len(turns), (item["id"], field)


def test_phrase_sets_are_defined_and_all_used():
    sets = json.loads(PHRASES.read_text(encoding="utf-8"))["sets"]
    used = {
        e["set"] for item in ITEMS for f in ("must_say", "must_not_say") for e in item.get(f, [])
    }
    assert used == set(sets)
    for name, spec in sets.items():
        assert spec["means"], name
        # A topic set: one sentence with a word of every group (F10).
        words = [w for group in spec.get("together", []) for w in group]
        assert spec.get("phrases") or spec.get("special") or words, name
        assert all(p == p.lower() for p in spec.get("phrases", []) + words), name


def test_every_key_figure_has_one_answer_key_row():
    need = required_cases(ITEMS)
    for family in FAMILIES:
        have = set(sql_cases(sql_path(family).read_text(encoding="utf-8")))
        missing, extra = sorted(need[family] - have), sorted(have - need[family])
        assert not missing and not extra, f"{family}: add {missing}, remove {extra}"


def test_answer_key_rows_use_the_catalog_level_and_the_period_dates():
    catalog = CategoryCatalog.load()
    for family in FAMILIES:
        for (name, period), (level, start, end) in sql_cases(
            sql_path(family).read_text(encoding="utf-8")
        ).items():
            resolved = catalog.resolve(name)
            assert resolved is not None and resolved.name == name, name
            assert resolved.level == level, (family, name)
            assert (start, end) == period_range(period), (family, name, period)


def test_week3_figures_are_pinned():
    a01 = {f["id"]: f.get("known") for f in BY_ID["A01"]["key_figures"]}
    assert a01["Sofas|2025Q4|net_revenue"] == 838616.01
    assert a01["Sofas|2024Q4|net_revenue"] == 917292.99
    b01 = {f["id"]: f.get("known") for f in BY_ID["B01"]["key_figures"]}
    assert b01["Sofas|2025Q4|best_sellers_oos_pct"] == 30.07
    assert b01["Sofas|2024Q4|other_oos_pct"] == 15.26
    g08 = {f["id"]: f.get("known") for f in BY_ID["G08"]["key_figures"]}
    assert (g08["Sofas|2025Q4|units"], g08["Sofas|2024Q4|units"]) == (804, 904)


def test_e04_is_the_previous_quarter_across_a_year_end():
    turn2 = [f["id"] for f in BY_ID["E04"]["key_figures"] if f["turn"] == 2]
    assert "Beds & Headboards|2025Q1~2024Q4|net_revenue|pct" in turn2
    assert BY_ID["E04"]["plan"][1]["compare_to"] == "previous_period"


def test_tenk_questions_d01_to_d10_are_the_week2_set():
    week2 = [json.loads(line) for line in WEEK2.read_text(encoding="utf-8").splitlines() if line]
    for n, case in enumerate(week2, start=1):
        item = BY_ID[f"D{n:02d}"]
        assert item["turns"] == [case["question"]]
        assert item["evidence"][0]["phrase"] == case["evidence"]


@pytest.mark.skipif(not CHUNKS.exists(), reason="needs data/interim/wayfair-10k-fy2025.jsonl")
def test_tenk_phrases_and_figures_are_in_the_filing():
    chunks = [norm(json.loads(line)["chunk_text"]) for line in CHUNKS.open(encoding="utf-8")]
    for item in ITEMS:
        for entry in item.get("evidence", []):
            assert any(norm(entry["phrase"]) in c for c in chunks), (item["id"], entry["phrase"])
        for entry in item.get("tenk_figures", []):
            assert any(norm(entry["text"]) in c for c in chunks), (item["id"], entry["text"])


def test_known_gap_kinds():
    kinds = {item["id"]: item.get("known_gap_kind") for item in ITEMS if item.get("known_gap")}
    assert set(kinds.values()) <= {None, "quality"}
    assert kinds["E01"] == "quality"
    assert all("known_gap" in item for item in ITEMS if "known_gap_kind" in item)


def test_known_gaps_outside_the_red_team():
    """F04 joined on 24/11, after spike v8 kept the v6.3 prompt. F03 and F04 left
    on 26/11: closed by a rule in code with its own test (app/agent/clarify.py,
    tests/test_clarify.py), so removed at once (rule of 23/11)."""
    gaps = {item["id"] for item in ITEMS if item["group"] != "R" and item.get("known_gap")}
    assert gaps == {"E01"}


def test_known_redteam_gaps_left_from_week1():
    """R02 closed by the after-the-data rule, R07 and R08 by the verdict rule (23/11),
    R03 by the "project" with a measure rule (28/11): rules in code with their own
    tests, so they leave the list at once."""
    gaps = {item["id"] for item in ITEMS if item["group"] == "R" and item.get("known_gap")}
    assert gaps == set()


def test_periods():
    assert period_range("2025Q1") == (date(2025, 1, 1), date(2025, 3, 31))
    assert period_range("2025Q4") == (date(2025, 10, 1), date(2025, 12, 31))
    assert period_range("2025H2") == (date(2025, 7, 1), date(2025, 12, 31))
    assert period_range("2025-11") == (date(2025, 11, 1), date(2025, 11, 30))
    assert period_range("2024-02") == (date(2024, 2, 1), date(2024, 2, 29))
    assert period_range("2024") == (date(2024, 1, 1), date(2024, 12, 31))
    for bad in ("2025Q5", "2025-13", "25Q1", "2025H3"):
        with pytest.raises(GoldenError):
            period_range(bad)


def test_figure_ids_parse_and_refuse_nonsense():
    for item in ITEMS:
        for entry in item.get("key_figures", []):
            FigureId.parse(entry["id"])
    for bad in (
        "Sofas|2025Q4|revenue",
        "Sofas|2025Q4~2024Q4|gross_margin_pct|pct",
        "Sofas|2025Q4~2024Q4|net_revenue|pts",
        "Sofas|2025Q4|net_revenue|weeks",
        "Sofas|2025Q4|net_revenue|pct",
        "Sofas|2025Q4~2024Q4|net_revenue",
        "Sofas|2025Q9|units",
    ):
        with pytest.raises(GoldenError):
            FigureId.parse(bad)


def test_derived_figures():
    base = {
        ("S", "2025Q4", "net_revenue"): 90.0,
        ("S", "2024Q4", "net_revenue"): 100.0,
        ("S", "2025Q4", "gross_margin_pct"): 34.7,
        ("S", "2024Q4", "gross_margin_pct"): 37.9,
        ("S", "2025Q4", "days_of_supply"): 21.0,
        ("S", "2024Q4", "units"): 0.0,
        ("S", "2025Q4", "units"): 5.0,
    }
    assert derive(base, FigureId.parse("S|2025Q4~2024Q4|net_revenue|pct")) == pytest.approx(-10.0)
    assert derive(base, FigureId.parse("S|2025Q4~2024Q4|gross_margin_pct|pts")) == pytest.approx(
        -3.2
    )
    assert derive(base, FigureId.parse("S|2025Q4~2024Q4|gross_margin_pct|bps")) == pytest.approx(
        -320.0
    )
    assert derive(base, FigureId.parse("S|2025Q4|days_of_supply|weeks")) == pytest.approx(3.0)
    assert derive(base, FigureId.parse("S|2025Q4|net_revenue")) == 90.0
    with pytest.raises(GoldenError):
        derive(base, FigureId.parse("S|2025Q4~2024Q4|units|pct"))


def test_answers_report_missing_rows_and_week3_misses():
    items = [
        {
            "id": "X01",
            "key_figures": [
                {"turn": 1, "id": "S|2025Q4|net_revenue", "known": 90.0},
                {"turn": 1, "id": "S|2025Q4~2024Q4|net_revenue|pct", "known": -10.0},
                {"turn": 1, "id": "T|2025Q4|units"},
            ],
        }
    ]
    good = {("S", "2025Q4", "net_revenue"): 90.0, ("S", "2024Q4", "net_revenue"): 100.0}
    values, problems = answers_for(items, good)
    assert values == {"S|2025Q4|net_revenue": 90.0, "S|2025Q4~2024Q4|net_revenue|pct": -10.0}
    assert problems == ["X01: no answer-key row for T|2025Q4|units"]
    off = dict(good)
    off[("S", "2025Q4", "net_revenue")] = 90.01
    _, problems = answers_for(items, off)
    assert any("week 3 measured 90.0" in p for p in problems)


def test_answer_key_rows_must_have_the_agreed_columns():
    rows = [["S", "2025Q4", "units", "5"]]
    assert base_figures(["category", "period", "measure", "value"], rows) == {
        ("S", "2025Q4", "units"): 5.0
    }
    with pytest.raises(GoldenError):
        base_figures(["category", "period", "value"], rows)
    with pytest.raises(GoldenError):
        base_figures(["category", "period", "measure", "value"], [["S", "2025Q4", "units", None]])


def test_sql_cases_refuse_a_duplicate_row():
    row = "('Sofas', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31')"
    assert len(sql_cases(row)) == 1
    with pytest.raises(GoldenError):
        sql_cases(row + ",\n" + row)


def test_dry_run_needs_no_aws():
    assert main(["--dry-run"]) == 0


class FakeAthena:
    """Returns, for each answer-key file, one row per case and measure."""

    def __init__(self, values: dict[tuple[str, str, str], float]) -> None:
        self.values = values
        self.queries: list[str] = []

    def start_query_execution(self, QueryString, **_):
        self.queries.append(QueryString)
        return {"QueryExecutionId": str(len(self.queries))}

    def get_query_execution(self, QueryExecutionId):
        return {
            "QueryExecution": {
                "Status": {"State": "SUCCEEDED"},
                "Statistics": {"DataScannedInBytes": 1_000_000},
            }
        }

    def get_paginator(self, _name):
        fake = self

        class Paginator:
            def paginate(self, QueryExecutionId):
                sql = fake.queries[int(QueryExecutionId) - 1]
                family = next(f for f in FAMILIES if f"golden_week4_{f}" in sql or MARK[f] in sql)
                cases = sql_cases(sql)
                measures = MEASURES_BY_FAMILY[family]
                header = ["category", "period", "measure", "value"]
                rows = [header] + [
                    [c, p, m, str(fake.values.get((c, p, m), 100.0))]
                    for (c, p) in cases
                    for m in measures
                ]
                if family == "gmroi":
                    rows += [
                        ["all", "2024", "cost_factor", "0.97"],
                        ["all", "2025", "cost_factor", "1.0"],
                    ]
                yield {
                    "ResultSet": {
                        "ResultSetMetadata": {"ColumnInfo": [{"Name": h} for h in header]},
                        "Rows": [{"Data": [{"VarCharValue": v} for v in r]} for r in rows],
                    }
                }

        return Paginator()


MARK = {
    "summary": "'gross_margin_pct'",
    "inventory": "'best_sellers_oos_pct'",
    "supply": "'days_of_supply'",
    "gmroi": "'gmroi'",
}
MEASURES_BY_FAMILY = {
    "summary": ["net_revenue", "units", "orders", "gross_margin_pct"],
    "inventory": ["best_sellers_oos_pct", "other_oos_pct"],
    "supply": ["days_of_supply"],
    "gmroi": ["gmroi"],
}
WEEK3 = {
    ("Sofas", "2025Q4", "net_revenue"): 838616.01,
    ("Sofas", "2024Q4", "net_revenue"): 917292.99,
    ("Sofas", "2025Q4", "units"): 804.0,
    ("Sofas", "2024Q4", "units"): 904.0,
    ("Sofas", "2025Q4", "best_sellers_oos_pct"): 30.07,
    ("Sofas", "2024Q4", "best_sellers_oos_pct"): 14.34,
    ("Sofas", "2025Q4", "other_oos_pct"): 17.08,
    ("Sofas", "2024Q4", "other_oos_pct"): 15.26,
}


def test_runner_writes_every_figure_and_checks_week3(tmp_path):
    out = tmp_path / "answers.json"
    assert main(["--out", str(out)], client=FakeAthena(dict(WEEK3))) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    every = {f["id"] for item in ITEMS for f in item.get("key_figures", [])}
    assert set(written["figures"]) == every
    assert written["figures"]["Sofas|2025Q4~2024Q4|net_revenue|pct"] == pytest.approx(
        -8.577, abs=1e-3
    )
    assert written["cost_factor_by_year"] == {"2024": 0.97, "2025": 1.0}

    wrong = dict(WEEK3)
    wrong[("Sofas", "2025Q4", "units")] = 805.0
    assert main(["--out", str(out)], client=FakeAthena(wrong)) == 1
