"""Tests for loading vectors into S3 Vectors."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ingest.load_vectors import (
    FILTERABLE,
    NON_FILTERABLE,
    build_vectors,
    count_vectors,
    put_all,
    self_query,
)

INFRA = Path(__file__).resolve().parents[1] / "infra" / "vectors.tf"


def chunk(i: int, section: str = "Item 7 > Net revenue") -> dict:
    return {
        "chunk_id": f"doc#{i:04d}",
        "doc_id": "doc",
        "doc_type": "10-K",
        "fiscal_year": 2025,
        "item": "7",
        "section": section,
        "kind": "text",
        "chunk_text": "Net revenue increased." * 50,
        "source_url": "https://www.sec.gov/x.htm#a7",
        "est_tokens": 300,
        "is_synthetic": False,
    }


class FakeS3Vectors:
    def __init__(self) -> None:
        self.puts: list[list[dict]] = []
        self.stored: dict[str, dict] = {}

    def put_vectors(self, *, vectorBucketName, indexName, vectors):
        self.puts.append(vectors)
        self.stored.update({v["key"]: v for v in vectors})

    def list_vectors(self, *, vectorBucketName, indexName, maxResults, nextToken=None):
        keys = sorted(self.stored)
        start = int(nextToken or 0)
        page = keys[start : start + maxResults]
        more = start + maxResults < len(keys)
        return {
            "vectors": [{"key": k} for k in page],
            **({"nextToken": str(start + maxResults)} if more else {}),
        }

    def query_vectors(
        self, *, vectorBucketName, indexName, topK, queryVector, returnMetadata, returnDistance
    ):
        q = queryVector["float32"]

        def dist(v):
            return sum((a - b) ** 2 for a, b in zip(q, v["data"]["float32"], strict=True))

        ranked = sorted(self.stored.values(), key=dist)[:topK]
        return {
            "vectors": [
                {"key": v["key"], "distance": dist(v), "metadata": v["metadata"]} for v in ranked
            ]
        }


def test_non_filterable_keys_match_the_terraform_index():
    declared = re.search(
        r"non_filterable_metadata_keys\s*=\s*\[([^\]]*)\]", INFRA.read_text(encoding="utf-8")
    )
    assert declared, "non_filterable_metadata_keys not found in infra/vectors.tf"
    assert tuple(re.findall(r'"([^"]+)"', declared.group(1))) == NON_FILTERABLE


def test_vectors_carry_typed_metadata_and_the_chunk_id_as_key():
    (vector,) = build_vectors([chunk(1)], {"doc#0001": [0.5] * 4})
    assert vector["key"] == "doc#0001"
    assert vector["data"] == {"float32": [0.5] * 4}
    assert set(vector["metadata"]) == set(FILTERABLE) | set(NON_FILTERABLE)
    assert vector["metadata"]["fiscal_year"] == 2025
    assert vector["metadata"]["is_synthetic"] is False
    assert "est_tokens" not in vector["metadata"]


def test_a_chunk_without_a_vector_stops_the_load():
    with pytest.raises(ValueError, match="1 chunks have no vector"):
        build_vectors([chunk(1), chunk(2)], {"doc#0001": [0.5] * 4})


def test_filterable_metadata_over_2_kb_is_caught_before_sending():
    with pytest.raises(ValueError, match="over the 2048-byte limit"):
        build_vectors([chunk(1, section="x" * 2100)], {"doc#0001": [0.5] * 4})


def test_put_in_batches_count_and_self_query():
    client = FakeS3Vectors()
    vectors = build_vectors(
        [chunk(i) for i in range(450)],
        {f"doc#{i:04d}": [float(i), 1.0, 0.0, 0.0] for i in range(450)},
    )
    assert put_all(FakeS3Vectors(), "b", "i", vectors, log=lambda _: None) == 9
    calls = put_all(client, "b", "i", vectors, batch_size=200, log=lambda _: None)
    assert calls == 3
    assert [len(p) for p in client.puts] == [200, 200, 50]
    assert count_vectors(client, "b", "i") == 450
    hits = self_query(client, "b", "i", "doc#0152", vectors[152]["data"]["float32"])
    assert hits[0]["key"] == "doc#0152"
    assert hits[0]["distance"] == 0
