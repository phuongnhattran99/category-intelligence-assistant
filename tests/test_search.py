"""Tests for search_documents: query embedding, vector query, rerank and its fallback."""

from __future__ import annotations

import io
import json

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

from app.config import Settings
from app.retrieval import search as search_module
from app.retrieval.search import DIMENSION, Clients, search_documents


def settings(**overrides) -> Settings:
    values = {
        "vector_bucket": "ci-dev-vectors-123",
        "retrieval_candidates": 5,
        "retrieval_top_k": 3,
        **overrides,
    }
    return Settings(**values)


class FakeBedrock:
    def __init__(self, dimension: int = DIMENSION) -> None:
        self.bodies: list[dict] = []
        self.dimension = dimension

    def invoke_model(self, *, modelId, body, contentType, accept):
        self.bodies.append({"modelId": modelId, **json.loads(body)})
        payload = {"embeddings": {"float": [[0.1] * self.dimension]}}
        return {"body": io.BytesIO(json.dumps(payload).encode())}


def hit(n: int, distance: float) -> dict:
    return {
        "key": f"doc#{n:04d}",
        "distance": distance,
        "metadata": {
            "chunk_text": f"text {n}",
            "section": f"Item 7 > Section {n}",
            "doc_id": "doc",
            "source_url": f"https://www.sec.gov/x.htm#a{n}",
            "fiscal_year": 2025,
            "item": "7",
        },
    }


class FakeS3Vectors:
    def __init__(self, hits=None) -> None:
        # Deliberately out of order: the client must sort by distance itself.
        self.hits = (
            hits
            if hits is not None
            else [hit(2, 0.3), hit(0, 0.1), hit(4, 0.5), hit(1, 0.2), hit(3, 0.4)]
        )
        self.calls: list[dict] = []

    def query_vectors(self, **kwargs):
        self.calls.append(kwargs)
        return {"vectors": self.hits}


class FakeRerank:
    def __init__(self, order=None, error=None) -> None:
        self.order = order or [4, 2, 0]
        self.error = error
        self.calls: list[dict] = []

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {
            "results": [
                {"index": i, "relevanceScore": 0.9 - 0.1 * n} for n, i in enumerate(self.order)
            ]
        }


def clients(rerank=None, s3=None, bedrock=None) -> Clients:
    return Clients(bedrock or FakeBedrock(), s3 or FakeS3Vectors(), rerank or FakeRerank())


def throttled() -> ClientError:
    return ClientError({"Error": {"Code": "ThrottlingException", "Message": "Too many"}}, "Rerank")


def test_the_question_is_embedded_as_a_query_not_a_document():
    bedrock = FakeBedrock()
    search_documents("Why did revenue grow?", settings=settings(), clients=clients(bedrock=bedrock))
    body = bedrock.bodies[0]
    assert body["modelId"] == "us.cohere.embed-v4:0"
    assert body["input_type"] == "search_query"
    assert body["texts"] == ["Why did revenue grow?"]
    assert (body["output_dimension"], body["truncate"]) == (DIMENSION, "RIGHT")


def test_vector_query_asks_for_metadata_and_distance_and_passes_filters():
    s3 = FakeS3Vectors()
    search_documents("q", settings=settings(), clients=clients(s3=s3))
    search_documents(
        "q", settings=settings(), clients=clients(s3=s3), metadata_filter={"item": "1A"}
    )
    first, second = s3.calls
    assert first["vectorBucketName"] == "ci-dev-vectors-123"
    assert first["indexName"] == "filings-v1"
    assert first["topK"] == 5
    assert first["returnMetadata"] is True and first["returnDistance"] is True
    assert len(first["queryVector"]["float32"]) == DIMENSION
    assert "filter" not in first
    assert second["filter"] == {"item": "1A"}


def test_candidates_are_sorted_by_ascending_distance():
    result = search_documents("q", settings=settings(), clients=clients())
    assert [p.key for p in result.candidates] == [f"doc#{n:04d}" for n in range(5)]


def test_rerank_reorders_the_top_k_and_keeps_citations():
    rr = FakeRerank(order=[4, 2, 0])
    result = search_documents("q", settings=settings(), clients=clients(rerank=rr))
    assert [p.key for p in result.passages] == ["doc#0004", "doc#0002", "doc#0000"]
    assert result.passages[0].rerank_score == pytest.approx(0.9)
    assert result.passages[0].citation() == {
        "doc_id": "doc",
        "section": "Item 7 > Section 4",
        "source_url": "https://www.sec.gov/x.htm#a4",
    }
    config = rr.calls[0]["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert config["numberOfResults"] == 3
    assert config["modelConfiguration"]["modelArn"] == (
        "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"
    )
    assert [s["inlineDocumentSource"]["textDocument"]["text"] for s in rr.calls[0]["sources"]] == [
        f"text {n}" for n in range(5)
    ]
    assert result.trace["rerank"] == "applied"
    assert set(result.trace["timings_ms"]) == {"embed", "vector_query", "rerank"}


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (throttled(), "ThrottlingException"),
        (ReadTimeoutError(endpoint_url="https://bedrock-agent-runtime"), "ReadTimeoutError"),
    ],
)
def test_a_failed_rerank_falls_back_to_distance_order(error, reason):
    result = search_documents(
        "q", settings=settings(), clients=clients(rerank=FakeRerank(error=error))
    )
    assert [p.key for p in result.passages] == ["doc#0000", "doc#0001", "doc#0002"]
    assert all(p.rerank_score is None for p in result.passages)
    assert (result.trace["rerank"], result.trace["rerank_reason"]) == ("skipped", reason)


def test_cache_avoids_a_second_rerank_call_and_the_hook_runs_only_for_real_calls():
    rr = FakeRerank(order=[1, 0, 2])
    cache: dict = {}
    hooks: list[int] = []
    first = search_documents(
        "q",
        settings=settings(),
        clients=clients(rerank=rr),
        rerank_cache=cache,
        before_rerank=lambda: hooks.append(1),
    )
    second = search_documents(
        "q",
        settings=settings(),
        clients=clients(rerank=rr),
        rerank_cache=cache,
        before_rerank=lambda: hooks.append(1),
    )
    assert len(rr.calls) == 1 and hooks == [1]
    assert (first.trace["rerank"], second.trace["rerank"]) == ("applied", "cached")
    assert [p.key for p in second.passages] == [p.key for p in first.passages]
    third = search_documents(
        "another question", settings=settings(), clients=clients(rerank=rr), rerank_cache=cache
    )
    assert third.trace["rerank"] == "applied" and len(rr.calls) == 2


def test_rerank_can_be_turned_off_and_an_empty_index_returns_nothing():
    rr = FakeRerank()
    off = search_documents("q", settings=settings(), clients=clients(rerank=rr), use_rerank=False)
    assert off.trace["rerank"] == "disabled" and rr.calls == []
    assert [p.key for p in off.passages] == ["doc#0000", "doc#0001", "doc#0002"]
    empty = search_documents("q", settings=settings(), clients=clients(s3=FakeS3Vectors(hits=[])))
    assert (empty.passages, empty.trace["rerank"]) == ([], "skipped")


def test_misconfiguration_is_an_error_not_an_empty_result():
    with pytest.raises(ValueError, match="vector_bucket"):
        search_documents("q", settings=settings(vector_bucket=None), clients=clients())
    with pytest.raises(ValueError, match="1024 dimensions"):
        search_documents(
            "q", settings=settings(), clients=clients(bedrock=FakeBedrock(dimension=1024))
        )


def test_clients_use_the_configured_regions_and_rerank_never_retries(monkeypatch):
    made = []

    def fake_client(service, *, region_name, config):
        made.append((service, region_name, config))
        return object()

    monkeypatch.setattr("boto3.client", fake_client)
    Clients.from_settings(settings(aws_region="us-west-2", bedrock_region="us-east-1"))
    regions = {service: region for service, region, _ in made}
    assert regions == {
        "bedrock-runtime": "us-east-1",
        "s3vectors": "us-west-2",
        "bedrock-agent-runtime": "us-east-1",
    }
    rerank_config = next(c for s, _, c in made if s == "bedrock-agent-runtime")
    assert rerank_config.retries["total_max_attempts"] == 1
    assert rerank_config.read_timeout == 5.0
    assert search_module.rerank_cache_key("m", "q", ["a"]) != search_module.rerank_cache_key(
        "m", "q", ["b"]
    )
