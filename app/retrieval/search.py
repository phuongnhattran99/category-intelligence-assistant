"""search_documents: dense retrieval from S3 Vectors, then rerank, with a fallback.

    question -> embed (search_query) -> S3 Vectors, top-N by cosine distance
             -> Bedrock Rerank -> top-k, each passage carrying its citation

Rerank runs under an account quota of 3 calls per minute, which applies to the
Rerank API as well as to InvokeModel (measured 14/11). A throttled, slow or
failed rerank therefore never fails a search: the candidates keep their
distance order, and the trace records that rerank was skipped and why. That
fallback order is also the "no rerank" arm that the week-4 evaluation compares
against, on the same candidates.

S3 Vectors reports cosine *distance*: smaller is closer (a chunk queried with
its own vector scores about 0.00001). Candidates are sorted ascending.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import Settings

log = logging.getLogger(__name__)

DIMENSION = 1536


# Rerank must fail fast so the fallback stays inside the time-to-first-token
# budget, and never retry: retrying a throttle spends the wait the fallback is
# meant to avoid.
def _rerank_config(timeout: float) -> Config:
    return Config(
        retries={"mode": "standard", "total_max_attempts": 1},
        connect_timeout=3,
        read_timeout=timeout,
    )


_QUERY_PATH_CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 3},
    connect_timeout=5,
    read_timeout=15,
)


@dataclass(frozen=True)
class Passage:
    key: str
    text: str
    section: str
    doc_id: str
    source_url: str
    fiscal_year: int | None
    item: str | None
    distance: float
    rerank_score: float | None = None

    def citation(self) -> dict[str, Any]:
        return {"doc_id": self.doc_id, "section": self.section, "source_url": self.source_url}


@dataclass
class SearchResult:
    passages: list[Passage]
    # Every candidate in distance order: the dense-only ranking, kept so an
    # evaluation can compare it with the final one without a second search.
    candidates: list[Passage]
    trace: dict[str, Any] = field(default_factory=dict)


@dataclass
class Clients:
    bedrock_runtime: Any
    s3vectors: Any
    agent_runtime: Any

    @classmethod
    def from_settings(cls, settings: Settings) -> Clients:
        import boto3

        return cls(
            bedrock_runtime=boto3.client(
                "bedrock-runtime", region_name=settings.bedrock_region, config=_QUERY_PATH_CONFIG
            ),
            s3vectors=boto3.client(
                "s3vectors", region_name=settings.aws_region, config=_QUERY_PATH_CONFIG
            ),
            agent_runtime=boto3.client(
                "bedrock-agent-runtime",
                region_name=settings.bedrock_region,
                config=_rerank_config(settings.rerank_timeout_seconds),
            ),
        )


def embed_query(client: Any, model_id: str, question: str) -> list[float]:
    body = {
        "texts": [question],
        # The query side. The corpus was embedded with "search_document";
        # using the wrong one raises no error and quietly lowers recall.
        "input_type": "search_query",
        "embedding_types": ["float"],
        "output_dimension": DIMENSION,
        "truncate": "RIGHT",
    }
    response = client.invoke_model(
        modelId=model_id,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    embeddings = json.loads(response["body"].read())["embeddings"]
    if isinstance(embeddings, dict):
        embeddings = embeddings["float"]
    vector = embeddings[0]
    if len(vector) != DIMENSION:
        raise ValueError(f"query embedding has {len(vector)} dimensions, expected {DIMENSION}")
    return vector


def _to_passage(hit: Mapping[str, Any]) -> Passage:
    meta = hit.get("metadata") or {}
    return Passage(
        key=hit["key"],
        text=meta.get("chunk_text", ""),
        section=meta.get("section", ""),
        doc_id=meta.get("doc_id", ""),
        source_url=meta.get("source_url", ""),
        fiscal_year=meta.get("fiscal_year"),
        item=meta.get("item"),
        distance=float(hit.get("distance", 0.0)),
    )


def query_index(
    client: Any,
    bucket: str,
    index: str,
    vector: Sequence[float],
    top_n: int,
    metadata_filter: Mapping[str, Any] | None = None,
) -> list[Passage]:
    kwargs: dict[str, Any] = {
        "vectorBucketName": bucket,
        "indexName": index,
        "topK": top_n,
        "queryVector": {"float32": list(vector)},
        "returnMetadata": True,
        "returnDistance": True,
    }
    if metadata_filter:
        kwargs["filter"] = dict(metadata_filter)
    response = client.query_vectors(**kwargs)
    return sorted((_to_passage(h) for h in response["vectors"]), key=lambda p: p.distance)


def rerank_cache_key(model_id: str, question: str, keys: Sequence[str]) -> str:
    raw = json.dumps([model_id, question, list(keys)], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def rerank(
    client: Any,
    model_arn: str,
    question: str,
    candidates: Sequence[Passage],
    top_k: int,
) -> list[tuple[int, float]]:
    """Return (candidate index, relevance score) pairs, best first."""
    response = client.rerank(
        queries=[{"type": "TEXT", "textQuery": {"text": question}}],
        sources=[
            {
                "type": "INLINE",
                "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": p.text}},
            }
            for p in candidates
        ],
        rerankingConfiguration={
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {"modelArn": model_arn},
                "numberOfResults": min(top_k, len(candidates)),
            },
        },
    )
    ranked = [(r["index"], float(r["relevanceScore"])) for r in response["results"]]
    return sorted(ranked, key=lambda pair: pair[1], reverse=True)


def search_documents(
    question: str,
    *,
    settings: Settings,
    clients: Clients,
    top_k: int | None = None,
    metadata_filter: Mapping[str, Any] | None = None,
    use_rerank: bool = True,
    rerank_cache: MutableMapping[str, list[list[float]]] | None = None,
    before_rerank: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> SearchResult:
    if not settings.vector_bucket:
        raise ValueError(
            "settings.vector_bucket is not set; use `terraform output vector_bucket_name`"
        )
    k = top_k or settings.retrieval_top_k
    trace: dict[str, Any] = {"timings_ms": {}}

    started = clock()
    vector = embed_query(clients.bedrock_runtime, settings.embed_model_id, question)
    trace["timings_ms"]["embed"] = round((clock() - started) * 1000)

    started = clock()
    candidates = query_index(
        clients.s3vectors,
        settings.vector_bucket,
        settings.vector_index,
        vector,
        settings.retrieval_candidates,
        metadata_filter,
    )
    trace["timings_ms"]["vector_query"] = round((clock() - started) * 1000)
    trace["candidates"] = len(candidates)

    dense = candidates[:k]
    if not candidates or not use_rerank:
        trace["rerank"] = "disabled" if not use_rerank else "skipped"
        trace["rerank_reason"] = "rerank turned off" if not use_rerank else "no candidates"
        return SearchResult(dense, candidates, trace)

    model_arn = (
        f"arn:aws:bedrock:{settings.bedrock_region}::foundation-model/{settings.rerank_model_id}"
    )
    cache_key = rerank_cache_key(settings.rerank_model_id, question, [p.key for p in candidates])
    if rerank_cache is not None and cache_key in rerank_cache:
        ranked = [(int(i), float(s)) for i, s in rerank_cache[cache_key]]
        trace["rerank"] = "cached"
    else:
        if before_rerank:
            before_rerank()
        started = clock()
        try:
            ranked = rerank(clients.agent_runtime, model_arn, question, candidates, k)
        except ClientError as error:
            code = error.response["Error"]["Code"]
            log.warning("rerank skipped: %s", code)
            trace.update(rerank="skipped", rerank_reason=code)
            return SearchResult(dense, candidates, trace)
        except BotoCoreError as error:
            log.warning("rerank skipped: %s", type(error).__name__)
            trace.update(rerank="skipped", rerank_reason=type(error).__name__)
            return SearchResult(dense, candidates, trace)
        finally:
            trace["timings_ms"]["rerank"] = round((clock() - started) * 1000)
        trace["rerank"] = "applied"
        if rerank_cache is not None:
            rerank_cache[cache_key] = [[i, s] for i, s in ranked]

    passages = [replace(candidates[i], rerank_score=score) for i, score in ranked[:k]]
    return SearchResult(passages, candidates, trace)
