"""Tests for the week-2 milestone set and its runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.retrieval.search import Passage, SearchResult
from eval.milestone_week2 import evaluate, load_golden, normalize, rank_of, report
from ingest.sec_10k import build_chunks

REAL_FILING = Path(__file__).resolve().parents[1] / "data/raw/sec/w-20251231.htm"


def passage(n: int, text: str, section: str = "Item 7 > X", citation: bool = True) -> Passage:
    return Passage(
        key=f"doc#{n:04d}",
        text=text,
        section=section,
        doc_id="doc" if citation else "",
        source_url="https://www.sec.gov/x.htm",
        fiscal_year=2025,
        item="7",
        distance=0.1 * n,
    )


def test_the_golden_set_has_ten_well_formed_questions():
    golden = load_golden()
    assert len(golden) == 10
    assert len({g["id"] for g in golden}) == 10
    for g in golden:
        assert g["question"].endswith("?")
        assert len(g["evidence"].split()) >= 3, "a short phrase could match by accident"
        assert g["expected_section"].startswith("Item ")


@pytest.mark.skipif(not REAL_FILING.exists(), reason="the real 10-K is not committed")
def test_every_question_has_its_answer_in_the_filing():
    chunks = build_chunks(
        REAL_FILING.read_text(encoding="utf-8", errors="replace"),
        doc_id="wayfair-10k-fy2025",
        fiscal_year=2025,
        source_url="https://www.sec.gov/x.htm",
    )
    for g in load_golden():
        sections = {
            c.section for c in chunks if normalize(g["evidence"]) in normalize(c.chunk_text)
        }
        assert sections, f"{g['id']}: evidence not found in the 10-K"
        assert any(s.startswith(g["expected_section"]) for s in sections), (g["id"], sections)


def test_rank_ignores_case_and_whitespace():
    passages = [
        passage(1, "nothing here"),
        passage(2, "Net revenue  rose on Higher\nAverage order value."),
    ]
    assert rank_of("higher average order value", passages) == 2
    assert rank_of("absent phrase", passages) is None


class FakeSearch:
    def __init__(self, results):
        self.results = list(results)
        self.questions = []

    def __call__(self, question):
        self.questions.append(question)
        return self.results.pop(0)


def result(passages, candidates=None, rerank="applied", reason=None):
    trace = {"rerank": rerank, "timings_ms": {"embed": 1}}
    if reason:
        trace["rerank_reason"] = reason
    return SearchResult(passages, candidates if candidates is not None else passages, trace)


GOLDEN = [
    {
        "id": "q01",
        "question": "Why?",
        "evidence": "the answer phrase here",
        "expected_section": "Item 7",
    }
]


def test_a_hit_needs_the_answer_in_the_top_8_and_complete_citations():
    answer = passage(3, "x the answer phrase here y", section="Item 7 > Net revenue")
    dense = [passage(n, "filler") for n in range(8)] + [answer]
    (o,) = evaluate(
        GOLDEN, FakeSearch([result([answer, *dense[:7]], candidates=dense)]), log=lambda _: None
    )
    assert (o.final_rank, o.dense_rank, o.answer_section, o.hit) == (
        1,
        None,
        "Item 7 > Net revenue",
        True,
    )

    (missing_citation,) = evaluate(
        GOLDEN, FakeSearch([result([answer, passage(9, "f", citation=False)])]), log=lambda _: None
    )
    assert missing_citation.final_rank == 1 and not missing_citation.hit


def test_a_throttled_rerank_is_retried_once_after_a_pause():
    answer = passage(1, "the answer phrase here")
    search = FakeSearch(
        [
            result([passage(2, "filler")], rerank="skipped", reason="ThrottlingException"),
            result([answer]),
        ]
    )
    slept = []
    (o,) = evaluate(GOLDEN, search, sleep=slept.append, log=lambda _: None)
    assert len(search.questions) == 2 and slept == [61.0]
    assert o.hit and o.rerank == "applied"


def test_report_counts_both_orders_and_names_skipped_reranks():
    answer = passage(1, "the answer phrase here")
    outcomes = evaluate(
        GOLDEN * 2,
        FakeSearch(
            [
                result([answer]),
                result([passage(2, "filler")], rerank="skipped", reason="ReadTimeoutError"),
            ]
        ),
        log=lambda _: None,
    )
    lines = []
    report(outcomes, log=lines.append)
    text = "\n".join(lines)
    assert "dense order 1/2, final order 1/2" in text
    assert "q01 (ReadTimeoutError)" in text
    assert "NOT IN TOP 8" in text
