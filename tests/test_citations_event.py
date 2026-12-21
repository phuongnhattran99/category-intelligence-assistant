"""The citations event (week5-plan §6.1): one badge per citation, simulated or real."""

import json

from app.main import citation_view, update_events

SALES = {
    "tool": "query_sales",
    "analysis": "category_summary",
    "category": "Sofas",
    "level": 3,
    "period": ["2025-10-01", "2025-12-31"],
    "comparison_period": ["2024-10-01", "2024-12-31"],
    "is_synthetic": True,
    "templates": ["category_summary.sql"],
    "query_ids": ["q-1"],
    "reused": [False],
    "scanned_bytes": 1234,
}
PASSAGE = {
    "tool": "search_documents",
    "n": 2,
    "doc_id": "d",
    "section": "Item 7 > Net revenue",
    "source_url": "https://www.sec.gov/x",
    "fiscal_year": 2025,
    "key": "k",
    "distance": 0.31,
    "search": "net revenue",
    "is_synthetic": False,
}


def test_a_sales_citation_is_simulated_and_shows_its_query():
    view = citation_view(SALES)
    assert view == {
        "tool": "query_sales",
        "source_kind": "simulated",
        "source_name": "Simulated sales data",
        "category": "Sofas",
        "level": 3,
        "analysis": "category_summary",
        "period": ["2025-10-01", "2025-12-31"],
        "comparison_period": ["2024-10-01", "2024-12-31"],
        "templates": ["category_summary.sql"],
        "query_ids": ["q-1"],
    }


def test_a_10k_passage_is_real():
    assert citation_view(PASSAGE) == {
        "tool": "search_documents",
        "source_kind": "real",
        "source_name": "Wayfair Form 10-K, FY2025",
        "n": 2,
        "section": "Item 7 > Net revenue",
        "source_url": "https://www.sec.gov/x",
    }


def test_an_athena_error_text_stays_in_the_logs():
    failed = {**SALES, "error": "Athena said: table ci_dev_catalog.fact_sales ...", "query_id": "q"}
    assert citation_view(failed)["error"] == "query failed"
    unknown = {
        "tool": "query_sales",
        "analysis": "category_summary",
        "category": "Headboards",
        "error": "unknown category",
    }
    view = citation_view(unknown)
    assert view["error"] == "unknown category" and view["source_kind"] == "simulated"


def test_one_answer_can_mix_both_kinds():
    chunks = update_events("execute_tools", {"citations": [SALES, PASSAGE], "tool_results": []})
    names = [c.split("\n")[0].removeprefix("event: ") for c in chunks]
    assert names == ["node", "citations"]
    cited = json.loads(chunks[1].split("data: ", 1)[1])["citations"]
    assert [c["source_kind"] for c in cited] == ["simulated", "real"]


def test_no_citations_no_event():
    chunks = update_events("execute_tools", {"citations": [], "tool_results": []})
    assert [c.split("\n")[0] for c in chunks] == ["event: node"]
