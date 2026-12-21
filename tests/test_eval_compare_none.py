"""eval.compare_none: the counting rule of 24/11, on made-up plans."""

import json

import pytest

from eval import compare_none

EXPECTED = {
    "id": "X01",
    "plan": [
        {
            "turn": 1,
            "analysis": "category_summary",
            "categories": ["Sofas"],
            "period": "2025Q4",
            "compare_to": "same_period_last_year",
        },
        {
            "turn": 1,
            "analysis": "gmroi",
            "categories": ["Sofas"],
            "period": "2025",
            "compare_to": "none",
        },
        {"turn": 2, "tool": "search_documents"},
    ],
}
GOLDEN = {"X01": EXPECTED}


def q(start, end, compare_to="none", analysis="category_summary", categories=("Sofas",)):
    return {
        "analysis": analysis,
        "categories": list(categories),
        "period_start": start,
        "period_end": end,
        "compare_to": compare_to,
    }


def run(queries, carried=(), kind="plan"):
    turn = {"plan": {"kind": kind, "queries": list(queries), "carried": list(carried)}}
    return {"results": [{"id": "X01", "turns": [turn, {"plan": {"kind": "plan"}}]}]}


def one(queries, **kw):
    (case,) = compare_none.cases(GOLDEN, [run(queries, **kw)])
    return case


def test_only_expected_comparisons_are_counted():
    assert compare_none.expected_comparisons(EXPECTED) == [EXPECTED["plan"][0]]


def test_a_query_with_a_comparison_is_not_affected():
    case = one([q("2025-10-01", "2025-12-31", "same_period_last_year")])
    assert not case.affected and not case.mergeable


def test_two_none_queries_for_two_periods_are_mergeable():
    case = one([q("2025-10-01", "2025-12-31"), q("2024-10-01", "2024-12-31")])
    assert case.affected and case.mergeable and len(case.periods) == 2


@pytest.mark.parametrize(
    "queries",
    [
        [q("2025-10-01", "2025-12-31")],
        [q("2025-10-01", "2025-12-31", "same_period_last_year", analysis="inventory_health")],
        [q("2025-10-01", "2025-12-31", "same_period_last_year", categories=("Area Rugs",))],
        [],
    ],
)
def test_one_period_another_analysis_or_category_is_affected_not_mergeable(queries):
    case = one(queries)
    assert case.affected and not case.mergeable


def test_carried_queries_count_and_categories_match_casefold():
    case = one(
        [], carried=[q("2025-10-01", "2025-12-31", "previous_period", categories=("SOFAS",))]
    )
    assert not case.affected


def test_a_turn_that_did_not_plan_is_not_counted():
    assert compare_none.cases(GOLDEN, [run([], kind="clarify")]) == []


def test_summary_and_the_ten_percent_rule():
    cases = [one([q("2025-10-01", "2025-12-31")])] + [
        one([q("2025-10-01", "2025-12-31", "same_period_last_year")]) for _ in range(9)
    ]
    s = compare_none.summary(cases)
    assert (s["cases"], s["affected"], s["mergeable"]) == (10, 1, 0)
    assert s["affected_share"] == 0.1 and s["fix_in_code"]
    assert not compare_none.summary(cases + cases[1:2])["fix_in_code"]
    assert compare_none.summary([])["fix_in_code"] is False


def test_main_reads_a_merged_file(tmp_path, monkeypatch, capsys):
    path = tmp_path / "latest.json"
    path.write_text(json.dumps({"runs": [run([q("2025-10-01", "2025-12-31")])]}))
    monkeypatch.setattr(compare_none, "GOLDEN", tmp_path / "golden.jsonl")
    (tmp_path / "golden.jsonl").write_text(json.dumps(EXPECTED) + "\n")
    assert compare_none.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "1 expected comparisons; affected 1 (100.0%)" in out
    assert "fix in code" in out


def test_main_with_no_planned_turn_says_so(tmp_path, monkeypatch, capsys):
    """24/11: a run where every turn failed crashed the report on 0 cases."""
    path = tmp_path / "latest.json"
    path.write_text(json.dumps({"runs": [run([], kind="error")]}))
    monkeypatch.setattr(compare_none, "GOLDEN", tmp_path / "golden.jsonl")
    (tmp_path / "golden.jsonl").write_text(json.dumps(EXPECTED) + "\n")
    assert compare_none.main([str(path)]) == 1
    assert "0 expected comparisons were planned" in capsys.readouterr().out
