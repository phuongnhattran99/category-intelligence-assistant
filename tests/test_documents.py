"""search_documents in the graph: 10-K passages found, numbered, cited and checked.

Offline: a fake search stands in for Cohere and S3 Vectors, FakeProvider for
the model. What is pinned: which passages the answer step reads and in what
order, what the model sees of them, that their figures ground only as written,
that a citation must point at a passage, and that a 10-K plan never reaches the
answer step without passages.
"""

import json

import pytest
from botocore.exceptions import ClientError

from app import main
from app.agent.graph import (
    DOCUMENTS_FAILED_ANSWER,
    build_graph,
    classify_intent,
)
from app.agent.validators import (
    invalid_citations,
    normalize_citations,
    strip_ungrounded_sentences,
    validate_numbers,
)
from app.config import Settings
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider
from app.main import build_documents, update_events
from app.retrieval.search import Passage, SearchResult
from app.tools.documents import DocumentOutcome, DocumentSearch, interleave
from app.tools.query_sales import ToolOutcome

URL = "https://www.sec.gov/Archives/edgar/data/1616707/000161670726000010/w-20251231.htm"
QUESTION = "Why did Wayfair's net revenue grow in 2025?"
NET_REVENUE = (
    "Net revenue increased $604 million, or 5.1%, to $12,457 million for the year ended "
    "December 31, 2025, driven by a higher average order value."
)
AOV = "Average order value was $312 in 2025, compared with $300 in 2024."


def passage(key, text="text", section="Item 7 > Net revenue", distance=0.3):
    return Passage(key, text, section, "w-10k-fy2025", URL, 2025, "7", distance)


def searched(*searches, queries=()):
    arguments = {"queries": list(queries), "document_searches": list(searches)}
    return PlanResponse([ToolCall("submit_plan", arguments)])


class FakeDocuments:
    def __init__(self, outcome):
        self.calls, self._outcome = [], outcome

    async def run(self, searches):
        self.calls.append(searches)
        return self._outcome


def found(*texts):
    return DocumentOutcome(
        documents=[
            {"n": n, "section": "Item 7 > Net revenue", "text": t}
            for n, t in enumerate(texts, start=1)
        ],
        citations=[
            {
                "tool": "search_documents",
                "n": n,
                "section": "Item 7 > Net revenue",
                "source_url": URL,
                "is_synthetic": False,
            }
            for n in range(1, len(texts) + 1)
        ],
        trace=[{"search": "net revenue growth", "rerank": "disabled"}],
    )


class NoSales:
    def __init__(self):
        self.calls = []

    async def run(self, queries):
        self.calls.append(queries)
        return [ToolOutcome({"tool": "query_sales"}, {}) for _ in queries]


def graph(answer, documents, plans=None, tools=None):
    provider = FakeProvider(scripted=answer, plans=plans or [searched("net revenue growth")])
    return provider, build_graph(provider, tools or NoSales(), documents).compile()


class TestInterleave:
    def test_by_rank_across_searches_each_passage_once(self):
        a = [passage("a1"), passage("a2"), passage("shared")]
        b = [passage("shared"), passage("b2")]
        got = [(which, p.key) for which, p in interleave([a, b], 10)]
        assert got == [(0, "a1"), (1, "shared"), (0, "a2"), (1, "b2")]

    def test_two_searches_do_not_double_what_is_read(self):
        a = [passage(f"a{i}") for i in range(8)]
        b = [passage(f"b{i}") for i in range(8)]
        assert len(interleave([a, b], 8)) == 8


@pytest.mark.asyncio
class TestDocumentSearch:
    async def test_numbers_passages_and_keeps_sources_out_of_what_the_model_sees(self):
        results = {
            "net revenue growth": SearchResult(
                [passage("k1", NET_REVENUE)], [], {"rerank": "disabled"}
            ),
            "average order value": SearchResult([passage("k2", AOV)], [], {"rerank": "disabled"}),
        }
        outcome = await DocumentSearch(results.__getitem__).run(list(results))
        assert outcome.documents == [
            {"n": 1, "section": "Item 7 > Net revenue", "text": NET_REVENUE},
            {"n": 2, "section": "Item 7 > Net revenue", "text": AOV},
        ]
        assert "1616707" not in json.dumps(outcome.documents)  # the CIK in the URL
        assert outcome.citations[1]["source_url"] == URL
        assert outcome.citations[1]["search"] == "average order value"
        assert all(c["is_synthetic"] is False for c in outcome.citations)
        assert [t["search"] for t in outcome.trace] == list(results)

    async def test_a_failed_search_is_traced_and_the_other_still_answers(self):
        def search(text):
            if text == "broken":
                raise ClientError({"Error": {"Code": "ThrottlingException"}}, "QueryVectors")
            return SearchResult([passage("k1", NET_REVENUE)], [], {})

        outcome = await DocumentSearch(search).run(["broken", "net revenue growth"])
        assert [d["text"] for d in outcome.documents] == [NET_REVENUE]
        assert outcome.trace[0] == {"search": "broken", "error": "ClientError"}

    async def test_an_unexpected_error_is_raised(self):
        def search(text):
            raise KeyError("metadata")

        with pytest.raises(KeyError):
            await DocumentSearch(search).run(["x"])


@pytest.mark.asyncio
class TestGraph:
    async def test_the_answer_step_reads_numbered_passages(self):
        answer = "Net revenue grew 5.1% to $12,457 million, on a higher average order value [1]."
        documents = FakeDocuments(found(NET_REVENUE))
        provider, app = graph(answer, documents)
        out = await app.ainvoke({"question": QUESTION})
        assert documents.calls == [["net revenue growth"]]
        system, user = provider.calls[0][0]["content"], provider.calls[0][1]["content"]
        assert "numbered [1] to [1]" in system
        assert f"[1] (Item 7 > Net revenue) {NET_REVENUE}" in user
        assert out["answer"] == answer
        assert out["plan_kind"] == "plan" and out["planned_tools"] == ["search_documents"]
        assert out["citations"][0]["source_url"] == URL
        assert out["invalid_citations"] == 0

    async def test_a_figure_derived_from_passages_is_not_grounded(self):
        # 12,457 - 604 = 11,853: true, but not written in the 10-K passages.
        answer = "Net revenue was $11,853 million in 2024 [1]."
        _, app = graph(answer, FakeDocuments(found(NET_REVENUE)))
        out = await app.ainvoke({"question": QUESTION})
        assert out["ungrounded_count"] == 1
        assert "11,853" not in out["answer"]

    async def test_a_citation_to_no_passage_is_retried_then_removed(self):
        answer = "Net revenue grew 5.1% [1], driven by average order value [3]."
        provider, app = graph(answer, FakeDocuments(found(NET_REVENUE, AOV)))
        out = await app.ainvoke({"question": QUESTION})
        assert len(provider.calls) == 2
        assert "Cite only [1] to [2]" in provider.calls[1][0]["content"]
        assert out["answer"] == "Net revenue grew 5.1% [1], driven by average order value."
        assert out["invalid_citations"] == 1

    async def test_no_passages_means_no_answer_from_memory(self):
        provider, app = graph("Wayfair grew because...", FakeDocuments(DocumentOutcome()))
        out = await app.ainvoke({"question": QUESTION})
        assert out["answer"] == DOCUMENTS_FAILED_ANSWER
        assert provider.calls == []

    async def test_a_mixed_plan_runs_sales_and_search(self):
        sofas = {
            "analysis": "category_summary",
            "categories": ["Sofas"],
            "period_start": "2025-10-01",
            "period_end": "2025-12-31",
            "compare_to": "same_period_last_year",
        }
        tools, documents = NoSales(), FakeDocuments(found(NET_REVENUE))
        _, app = graph(
            "Sofas fell while Wayfair grew 5.1% [1].",
            documents,
            plans=[searched("home furnishings demand", queries=[sofas])],
            tools=tools,
        )
        out = await app.ainvoke(
            {"question": "How did Sofas sales do in Q4 2025, and how is demand?"}
        )
        assert len(tools.calls) == 1 and documents.calls == [["home furnishings demand"]]
        assert out["planned_tools"] == ["query_sales", "search_documents"]

    async def test_a_sales_only_plan_does_not_search(self):
        documents = FakeDocuments(found(NET_REVENUE))
        plan = PlanResponse(
            [
                ToolCall(
                    "submit_plan",
                    {
                        "queries": [
                            {
                                "analysis": "category_summary",
                                "categories": ["Sofas"],
                                "period_start": "2025-10-01",
                                "period_end": "2025-12-31",
                                "compare_to": "none",
                            }
                        ]
                    },
                )
            ]
        )
        _, app = graph("Sofas.", documents, plans=[plan])
        out = await app.ainvoke({"question": "Sofas revenue in Q4 2025?"})
        assert documents.calls == [] and out["documents"] == []


class TestClassifier:
    @pytest.mark.parametrize(
        "question",
        [
            "How does Wayfair define an active customer?",
            "Who does Wayfair consider its competitors?",
            "How did cash flow from operating activities change in 2025?",
            "What did Wayfair's 2023 10-K say about tariffs?",
        ],
    )
    def test_company_questions_reach_the_planner(self, question):
        out = classify_intent({"question": question})
        assert out["refused"] is False and out["intent"] == "company"

    def test_a_question_that_matched_before_keeps_its_intent(self):
        assert classify_intent({"question": QUESTION})["intent"] == "diagnostic"

    def test_refusals_still_come_first(self):
        out = classify_intent({"question": "Will Wayfair's revenue grow next quarter?"})
        assert out["refused"] is True and out["intent"] == "forecast"


class TestValidator:
    def test_verbatim_figures_ground_but_do_not_derive(self):
        assert validate_numbers("$604 million", [], verbatim_outputs=[NET_REVENUE]).is_valid
        assert not validate_numbers("$11,853 million", [], verbatim_outputs=[NET_REVENUE]).is_valid

    def test_invalid_citations(self):
        assert invalid_citations("a [1] b [2] c [3] d [0]", 2) == ["[3]", "[0]"]
        assert invalid_citations("no markers", 0) == []
        assert invalid_citations("sales only [1]", 0) == ["[1]"]


class TestSmokeFixes:
    """What the first run on Bedrock showed (20/11)."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("21 million active customers【1】.", "21 million active customers[1]."),
            ("growth 【2†L3-L5】 and", "growth [2] and"),
            ("as stated 【 3 】", "as stated [3]"),
            ("already [1]", "already [1]"),
        ],
    )
    def test_native_citations_read_as_markers(self, text, expected):
        assert normalize_citations(text) == expected

    async def test_an_answer_citing_in_the_native_style_passes_as_cited(self):
        _, app = graph(
            "Wayfair had 21 million active customers【1】.",
            FakeDocuments(found(NET_REVENUE + " 21 million active customers.")),
        )
        out = await app.ainvoke({"question": "How many active customers did Wayfair have?"})
        assert out["answer"] == "Wayfair had 21 million active customers[1]."
        assert out["invalid_citations"] == 0

    async def test_a_native_citation_to_no_passage_is_still_caught(self):
        provider, app = graph("Net revenue grew 5.1%【4】.", FakeDocuments(found(NET_REVENUE)))
        out = await app.ainvoke({"question": QUESTION})
        assert len(provider.calls) == 2 and out["invalid_citations"] == 1

    def test_an_abbreviation_does_not_end_a_sentence(self):
        answer = "Revenue grew in the U.S. segment by 7.7%. AOV was $312."
        result = validate_numbers(answer, [], verbatim_outputs=[AOV])
        assert [n.raw for n in result.ungrounded] == ["7.7%"]
        assert strip_ungrounded_sentences(answer, result) == "AOV was $312."

    def test_e_g_does_not_end_a_sentence(self):
        answer = "Costs rose, e.g. freight by 9.9%. AOV was $312."
        result = validate_numbers(answer, [], verbatim_outputs=[AOV])
        assert strip_ungrounded_sentences(answer, result) == "AOV was $312."

    async def test_the_answer_step_is_told_to_copy_figures(self):
        provider, app = graph("Grew 5.1% [1].", FakeDocuments(found(NET_REVENUE)))
        await app.ainvoke({"question": QUESTION})
        assert "exactly as the passage writes it" in provider.calls[0][0]["content"]


class TestWiring:
    def test_from_settings_searches_without_rerank_top_8(self):
        settings = Settings(_env_file=None, llm_provider="bedrock", vector_bucket="b")
        search = DocumentSearch.from_settings(settings)._search
        assert search.keywords["use_rerank"] is False
        assert search.keywords["top_k"] == 8

    def test_no_document_search_without_bedrock_or_a_bucket(self):
        assert (
            build_documents(Settings(_env_file=None, llm_provider="fake", vector_bucket="b"))
            is None
        )
        assert build_documents(Settings(_env_file=None, llm_provider="bedrock")) is None

    def test_the_documents_event_carries_what_the_markers_point_to(self):
        outcome = found(NET_REVENUE)
        chunks = update_events(
            "execute_tools",
            {
                "documents": outcome.documents,
                "citations": outcome.citations,
                "document_trace": outcome.trace,
            },
        )
        names = [c.split("\n")[0].removeprefix("event: ") for c in chunks]
        assert names == ["node", "citations", "documents"]
        # Week 5 (§6.1): each citation says what it is; a 10-K passage is real.
        cited = json.loads(chunks[1].split("data: ", 1)[1])["citations"]
        assert [(c["tool"], c["source_kind"], c["n"]) for c in cited] == [
            ("search_documents", "real", 1)
        ]
        assert cited[0]["source_name"].startswith("Wayfair Form 10-K")
        data = json.loads(chunks[2].split("data: ", 1)[1])
        assert data["passages"] == [
            {"n": 1, "section": "Item 7 > Net revenue", "text": NET_REVENUE, "source_url": URL}
        ]

    async def test_the_app_hands_its_document_search_to_the_graph(self, monkeypatch):
        documents = FakeDocuments(found(NET_REVENUE))
        monkeypatch.setattr(main, "build_tools", lambda settings: NoSales())
        monkeypatch.setattr(main, "build_documents", lambda settings: documents)
        provider = FakeProvider(scripted="Grew 5.1% [1].", plans=[searched("net revenue")])
        app = main.build_agent(Settings(_env_file=None), provider).compile()
        out = await app.ainvoke({"question": QUESTION})
        assert documents.calls == [["net revenue"]] and out["answer"] == "Grew 5.1% [1]."


async def test_the_answer_event_names_the_ungrounded_figures():
    provider, app = graph("Net revenue was $11,853 million [1].", FakeDocuments(found(NET_REVENUE)))
    out = await app.ainvoke({"question": QUESTION})
    assert out["ungrounded_claims"] == ["$11,853 million"] or out["ungrounded_claims"] == [
        "$11,853"
    ]
    events = update_events("validate", {"answer": "x", "ungrounded_claims": ["$11,853"]})
    assert '"ungrounded_claims": ["$11,853"]' in events[1]
