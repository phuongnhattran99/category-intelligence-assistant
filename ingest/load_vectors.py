"""Load embedded chunks into an S3 Vectors index, then check the index answers.

Joins the chunk JSONL from ingest.sec_10k with the Parquet vectors from
ingest.embed by chunk_id, and writes one vector per chunk. PutVectors replaces
a vector that already has the same key, so the job can be run again safely.

Metadata follows week2-plan §5.2. Filterable keys are what retrieval filters
on; chunk_text and source_url are non-filterable, which the index fixes at
creation (infra/vectors.tf). Filterable metadata is capped at 2 KB per vector,
so every vector is checked before anything is sent.

The check after loading costs no Bedrock call: it queries the index with the
stored vector of one chunk, which must come back as its own nearest neighbour,
and it counts the vectors in the index.

Permissions: s3vectors:PutVectors, s3vectors:QueryVectors, s3vectors:GetVectors
and s3vectors:ListVectors on the index. Run as the admin identity; the
application role gets read access only (week2-plan §6).

Usage:
    uv run --group ingest python -m ingest.load_vectors data/interim/wayfair-10k-fy2025.jsonl \\
        data/interim/embeddings/wayfair-10k-fy2025 \\
        --bucket "$(terraform -chdir=infra output -raw vector_bucket_name)" --index filings-v1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from botocore.exceptions import ClientError

from ingest._aws import (
    NETWORK_ERRORS,
    NO_SDK_RETRIES,
    call_with_backoff,
    exit_on_client_error,
    exit_on_network_error,
)

# Must match non_filterable_metadata_keys in infra/vectors.tf; a test keeps them equal.
NON_FILTERABLE = ("chunk_text", "source_url")
FILTERABLE = ("doc_id", "doc_type", "fiscal_year", "item", "section", "is_synthetic")
FILTERABLE_LIMIT_BYTES = 2048
# 500 vectors is the API maximum and 20 MiB the payload cap, but neither is the
# binding limit from a home connection: a 1536-dimension vector serialises to
# roughly 35 KB of JSON, and 200 of them (6.7 MiB) failed to upload within the
# socket timeout on 15/11. 50 is about 1.7 MiB per request. Lower it with
# --batch-size on a slower link; PutVectors overwrites by key, so a rerun after
# a failure repeats nothing harmful.
BATCH_SIZE = 50

HINTS = {
    "AccessDeniedException": (
        "This identity lacks s3vectors permissions on the index. Run the load as the\n"
        "admin identity; the application role is read-only by design."
    ),
    "NotFoundException": (
        "Bucket or index not found. Check the names against\n"
        "`terraform -chdir=infra output` and that the region matches."
    ),
}


def read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_embeddings(directory: Path) -> dict[str, list[float]]:
    import pyarrow.parquet as pq

    parts = sorted(directory.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no part-*.parquet files in {directory}")
    vectors: dict[str, list[float]] = {}
    for part in parts:
        table = pq.read_table(part, columns=["chunk_id", "embedding"])
        for chunk_id, vector in zip(
            table.column("chunk_id").to_pylist(), table.column("embedding").to_pylist(), strict=True
        ):
            vectors[chunk_id] = vector
    return vectors


def build_vectors(
    chunks: Sequence[Mapping], embeddings: Mapping[str, Sequence[float]]
) -> list[dict]:
    missing = [c["chunk_id"] for c in chunks if c["chunk_id"] not in embeddings]
    if missing:
        shown = ", ".join(missing[:5])
        raise ValueError(
            f"{len(missing)} chunks have no vector (first: {shown}); run ingest.embed again"
        )
    vectors = []
    for chunk in chunks:
        filterable = {key: chunk[key] for key in FILTERABLE}
        size = len(json.dumps(filterable, ensure_ascii=False).encode("utf-8"))
        if size > FILTERABLE_LIMIT_BYTES:
            raise ValueError(
                f"{chunk['chunk_id']}: filterable metadata is {size} bytes, over the"
                f" {FILTERABLE_LIMIT_BYTES}-byte limit"
            )
        metadata = {**filterable, **{key: chunk[key] for key in NON_FILTERABLE}}
        vectors.append(
            {
                "key": chunk["chunk_id"],
                "data": {"float32": [float(v) for v in embeddings[chunk["chunk_id"]]]},
                "metadata": metadata,
            }
        )
    return vectors


def put_all(
    client,
    bucket: str,
    index: str,
    vectors: Sequence[dict],
    *,
    batch_size: int = BATCH_SIZE,
    sleep: Callable[[float], None] | None = None,
    log: Callable[[str], None] = print,
) -> int:
    calls = 0
    for start in range(0, len(vectors), batch_size):
        batch = list(vectors[start : start + batch_size])
        kwargs = {"sleep": sleep} if sleep else {}
        call_with_backoff(
            lambda batch=batch: client.put_vectors(
                vectorBucketName=bucket, indexName=index, vectors=batch
            ),
            log=log,
            **kwargs,
        )
        calls += 1
        log(f"  PutVectors {calls}: vectors {start + 1}-{start + len(batch)}")
    return calls


def count_vectors(client, bucket: str, index: str) -> int:
    total = 0
    token: str | None = None
    while True:
        kwargs = {"vectorBucketName": bucket, "indexName": index, "maxResults": 500}
        if token:
            kwargs["nextToken"] = token
        page = client.list_vectors(**kwargs)
        total += len(page.get("vectors", []))
        token = page.get("nextToken")
        if not token:
            return total


def self_query(
    client, bucket: str, index: str, key: str, vector: Sequence[float], top_k: int = 3
) -> list[dict]:
    response = client.query_vectors(
        vectorBucketName=bucket,
        indexName=index,
        topK=top_k,
        queryVector={"float32": list(vector)},
        returnMetadata=True,
        returnDistance=True,
    )
    return response["vectors"]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chunks", type=Path)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument(
        "--check-key", help="chunk to query the index with afterwards (default: the first)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="build and check every vector, send nothing"
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 500:
        parser.error("--batch-size must be between 1 and 500")

    chunks = read_chunks(args.chunks)
    vectors = build_vectors(chunks, read_embeddings(args.embeddings))
    print(
        f"{len(vectors)} vectors ready, filterable metadata within {FILTERABLE_LIMIT_BYTES} bytes each"
    )
    if args.dry_run:
        return

    import boto3

    client = boto3.client("s3vectors", region_name=args.region, config=NO_SDK_RETRIES)
    check_key = args.check_key or vectors[0]["key"]
    by_key = {v["key"]: v for v in vectors}
    if check_key not in by_key:
        sys.exit(f"--check-key {check_key} is not among the chunks")
    try:
        put_all(client, args.bucket, args.index, vectors, batch_size=args.batch_size)
        count = count_vectors(client, args.bucket, args.index)
        hits = self_query(
            client, args.bucket, args.index, check_key, by_key[check_key]["data"]["float32"]
        )
    except ClientError as error:
        exit_on_client_error(error, HINTS)
    except NETWORK_ERRORS as error:
        exit_on_network_error(error, "Run the same command again: PutVectors overwrites by key.")

    print(f"\nindex {args.index}: {count} vectors (this load: {len(vectors)})")
    print(f"query with the stored vector of {check_key}:")
    for hit in hits:
        section = (hit.get("metadata") or {}).get("section", "")
        print(f"  {hit['key']}  distance {hit.get('distance', float('nan')):.6f}  {section[:70]}")
    if not hits or hits[0]["key"] != check_key:
        sys.exit("CHECK FAILED: a chunk's own vector did not return the chunk first")
    if count < len(vectors):
        sys.exit("CHECK FAILED: the index holds fewer vectors than were loaded")
    print("OK: every vector is in the index and a stored vector finds its own chunk first.")


if __name__ == "__main__":
    main()
