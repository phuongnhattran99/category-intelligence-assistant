"""Embed chunks with Cohere Embed v4 on Bedrock and keep the raw vectors on disk.

Input is the JSONL that ingest.sec_10k writes. Output is a directory of
Parquet files, one per request, each holding chunk_id and its 1536-dimension
float32 vector. Every later index variant is built from these files, so the
corpus is embedded once.

Pacing follows the account's measured quotas (14/11, us profile): 300,000
tokens and 20 requests per minute, 16.2 million tokens per day. The job spends
at most DEFAULT_TPM tokens and DEFAULT_RPM requests in any 60-second window,
below both quotas, because its token counts are estimates and because
query-time embedding draws on the same quota. Do not run it during a demo or
an evaluation run.

A run can stop part-way: the daily quota, a network failure, Ctrl-C. Run the
same command again and it skips every chunk already written.

Resuming trusts the parts already in --out, so a directory belongs to one run:
the first run writes run.json there (a hash of the input file, the model, the
input type and the dimension), and a later run with anything different stops
instead of mixing vectors of two texts or two input types in one directory.
That mix raises no error anywhere else. A directory written before run.json
existed is resumed with a warning, unchecked.

Corpus texts use --input-type search_document (the default); queries use
search_query, in a directory of their own.

Token calibration: chunk sizes are estimates. If Bedrock reports the input
token count in a response header, the summary compares it with the estimate.

Permissions: bedrock:InvokeModel on the inference profile and on the
foundation model in each Region it routes to.

Usage:
    uv run --group ingest python -m ingest.embed data/interim/wayfair-10k-fy2025.jsonl \\
        --out data/interim/embeddings/wayfair-10k-fy2025
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from botocore.exceptions import ClientError

from ingest._aws import (
    NETWORK_ERRORS,
    NO_SDK_RETRIES,
    call_with_backoff,
    exit_on_client_error,
    exit_on_network_error,
)
from ingest.sec_10k import estimate_tokens

DEFAULT_MODEL_ID = "us.cohere.embed-v4:0"
DIMENSION = 1536
MAX_TEXTS_PER_REQUEST = 96
DEFAULT_TPM = 240_000
DEFAULT_RPM = 16
# Large enough to fill a 96-text request of 400-token chunks, small enough that
# several requests fit in one minute's budget.
MAX_TOKENS_PER_REQUEST = 40_000
WINDOW_SECONDS = 60.0
INPUT_TYPES = ("search_document", "search_query")
RUN_FILE = "run.json"

HINTS = {
    "AccessDeniedException": (
        "This identity lacks bedrock:InvokeModel on the inference profile or on the\n"
        "foundation model in one of the Regions it routes to."
    ),
    "ValidationException": (
        "If the message mentions on-demand throughput, the model ID must be an\n"
        "inference profile such as us.cohere.embed-v4:0 (week2-plan §0)."
    ),
    "ThrottlingException": (
        "Still throttled after every retry: likely the daily token quota. Run the same\n"
        "command again tomorrow; chunks already written are skipped."
    ),
}


@dataclass(frozen=True)
class Item:
    chunk_id: str
    text: str
    est_tokens: int


def read_chunks(path: Path) -> list[Item]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["chunk_text"]
            items.append(
                Item(row["chunk_id"], text, row.get("est_tokens") or estimate_tokens(text))
            )
    ids = [i.chunk_id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate chunk_id in {path}")
    return items


def plan_batches(
    items: Sequence[Item],
    max_texts: int = MAX_TEXTS_PER_REQUEST,
    max_tokens: int = MAX_TOKENS_PER_REQUEST,
) -> list[list[Item]]:
    batches: list[list[Item]] = []
    current: list[Item] = []
    tokens = 0
    for item in items:
        if current and (len(current) == max_texts or tokens + item.est_tokens > max_tokens):
            batches.append(current)
            current, tokens = [], 0
        current.append(item)
        tokens += item.est_tokens
    if current:
        batches.append(current)
    return batches


class RateWindow:
    """Keep the tokens and requests sent in any 60-second window under a budget."""

    def __init__(
        self,
        tokens_per_minute: int,
        requests_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.tpm = tokens_per_minute
        self.rpm = requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[tuple[float, int]] = deque()

    def acquire(self, tokens: int) -> float:
        """Block until a request of `tokens` fits, record it, and return the seconds waited."""
        if tokens > self.tpm:
            raise ValueError(
                f"one request of {tokens} tokens exceeds the {self.tpm} per-minute budget"
            )
        waited = 0.0
        while True:
            now = self._clock()
            while self._sent and self._sent[0][0] <= now - WINDOW_SECONDS:
                self._sent.popleft()
            used = sum(t for _, t in self._sent)
            if used + tokens <= self.tpm and len(self._sent) < self.rpm:
                self._sent.append((now, tokens))
                return waited
            delay = max(self._sent[0][0] + WINDOW_SECONDS - now, 0.05)
            self._sleep(delay)
            waited += delay


class EmbeddingError(ValueError):
    pass


class RunMismatch(ValueError):
    pass


@dataclass
class Embedder:
    client: object
    model_id: str = DEFAULT_MODEL_ID
    dimension: int = DIMENSION
    # "search_document" for the corpus, "search_query" for questions. Mixing
    # them up raises no error and quietly lowers recall.
    input_type: str = "search_document"

    def __post_init__(self) -> None:
        if self.input_type not in INPUT_TYPES:
            raise ValueError(f"input_type must be one of {INPUT_TYPES}, not {self.input_type!r}")

    def request_body(self, texts: Sequence[str]) -> dict:
        return {
            "texts": list(texts),
            "input_type": self.input_type,
            "embedding_types": ["float"],
            "output_dimension": self.dimension,
            # Fail on an over-long chunk rather than embed a silently cut one.
            "truncate": "NONE",
        }

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], int | None]:
        response = self.client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(self.request_body(texts)),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(response["body"].read())
        vectors = payload["embeddings"]
        if isinstance(vectors, dict):
            vectors = vectors["float"]
        self._validate(texts, vectors)
        headers = response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        reported = headers.get("x-amzn-bedrock-input-token-count")
        return vectors, int(reported) if reported else None

    def _validate(self, texts: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        if len(vectors) != len(texts):
            raise EmbeddingError(f"sent {len(texts)} texts, received {len(vectors)} vectors")
        for n, vector in enumerate(vectors):
            if len(vector) != self.dimension:
                raise EmbeddingError(
                    f"vector {n}: {len(vector)} dimensions, expected {self.dimension}"
                )
            if not all(math.isfinite(v) for v in vector):
                raise EmbeddingError(f"vector {n}: contains NaN or infinity")
            # S3 Vectors rejects all-zero vectors under the cosine metric.
            if not any(vector):
                raise EmbeddingError(f"vector {n}: all zeros")


def _part_paths(out_dir: Path) -> list[Path]:
    return sorted(out_dir.glob("part-*.parquet"))


def done_ids(out_dir: Path) -> set[str]:
    import pyarrow.parquet as pq

    ids: set[str] = set()
    for part in _part_paths(out_dir):
        ids.update(pq.read_table(part, columns=["chunk_id"]).column("chunk_id").to_pylist())
    return ids


def write_part(
    out_dir: Path,
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    model_id: str,
    dimension: int,
    input_type: str = "search_document",
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"part-{len(_part_paths(out_dir)):05d}.parquet"
    table = pa.table(
        {
            "chunk_id": pa.array(ids, pa.string()),
            "embedding": pa.array(vectors, pa.list_(pa.float32(), dimension)),
            "model_id": pa.array([model_id] * len(ids), pa.string()),
            "input_type": pa.array([input_type] * len(ids), pa.string()),
        }
    )
    # Written beside the final name and renamed, so an interrupted run never
    # leaves a half-written part that a resumed run would trust.
    tmp = out_dir / f".{path.name}.tmp"
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path


def run_record(chunks_path: Path, embedder: Embedder) -> dict:
    return {
        "input": str(chunks_path),
        "input_sha256": sha256(chunks_path.read_bytes()).hexdigest(),
        "model_id": embedder.model_id,
        "input_type": embedder.input_type,
        "dimension": embedder.dimension,
    }


def ensure_run_record(out_dir: Path, record: dict, log: Callable[[str], None] = print) -> None:
    """Write run.json into a new directory; refuse to resume one written from anything else."""
    path = out_dir / RUN_FILE
    has_parts = out_dir.exists() and bool(_part_paths(out_dir))
    if path.exists():
        before = json.loads(path.read_text(encoding="utf-8"))
        keys = ("input_sha256", "model_id", "input_type", "dimension")
        changed = [k for k in keys if before.get(k) != record.get(k)]
        if changed:
            raise RunMismatch(
                f"{out_dir} was written by another run ({', '.join(changed)} differ:"
                f" {before.get('input')} -> {record.get('input')}). Use a new --out directory;"
                " resuming here would mix vectors of different texts or input types."
            )
        return
    if has_parts:
        log(
            f"  warning: {out_dir} has parts but no {RUN_FILE}; resuming without checking"
            " that they came from this input"
        )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


@dataclass
class Summary:
    chunks: int = 0
    requests: int = 0
    est_tokens: int = 0
    reported_tokens: int = 0
    reported_requests: int = 0
    waited: float = 0.0
    parts: list[Path] = field(default_factory=list)


def run(
    items: Sequence[Item],
    embedder: Embedder,
    window: RateWindow,
    out_dir: Path,
    *,
    max_tokens_per_request: int = MAX_TOKENS_PER_REQUEST,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> Summary:
    skip = done_ids(out_dir) if out_dir.exists() else set()
    todo = [item for item in items if item.chunk_id not in skip]
    if skip:
        log(f"  resuming: {len(items) - len(todo)} of {len(items)} chunks already embedded")
    summary = Summary()
    batches = plan_batches(todo, max_tokens=max_tokens_per_request)
    for n, batch in enumerate(batches, start=1):
        tokens = sum(item.est_tokens for item in batch)
        summary.waited += window.acquire(tokens)
        vectors, reported = call_with_backoff(
            lambda batch=batch: embedder.embed([item.text for item in batch]), sleep=sleep, log=log
        )
        part = write_part(
            out_dir,
            [item.chunk_id for item in batch],
            vectors,
            embedder.model_id,
            embedder.dimension,
            embedder.input_type,
        )
        summary.chunks += len(batch)
        summary.requests += 1
        summary.est_tokens += tokens
        if reported is not None:
            summary.reported_tokens += reported
            summary.reported_requests += 1
        summary.parts.append(part)
        log(f"  request {n}/{len(batches)}: {len(batch)} chunks, ~{tokens:,} tokens -> {part.name}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chunks", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--tpm", type=int, default=DEFAULT_TPM)
    parser.add_argument("--rpm", type=int, default=DEFAULT_RPM)
    parser.add_argument("--input-type", choices=INPUT_TYPES, default="search_document")
    args = parser.parse_args(argv)

    import boto3

    items = read_chunks(args.chunks)
    client = boto3.client("bedrock-runtime", region_name=args.region, config=NO_SDK_RETRIES)
    embedder = Embedder(client, args.model_id, input_type=args.input_type)
    try:
        ensure_run_record(args.out, run_record(args.chunks, embedder))
    except RunMismatch as error:
        sys.exit(str(error))
    window = RateWindow(args.tpm, args.rpm)
    print(
        f"{len(items)} chunks from {args.chunks}, {args.model_id} from {args.region},"
        f" input type {args.input_type}"
    )
    started = time.monotonic()
    try:
        summary = run(items, embedder, window, args.out)
    except ClientError as error:
        print("Stopped. Parts written so far are kept; run the same command to resume.")
        exit_on_client_error(error, HINTS)
    except NETWORK_ERRORS as error:
        exit_on_network_error(
            error, "Run the same command again; chunks already written are skipped."
        )
    except EmbeddingError as error:
        sys.exit(f"Bad response from the model: {error}")

    print(
        f"\n{summary.chunks} chunks embedded in {summary.requests} requests,"
        f" {time.monotonic() - started:.0f} s ({summary.waited:.0f} s waiting for the rate window)"
    )
    print(f"  estimated tokens: {summary.est_tokens:,}")
    if summary.reported_requests:
        ratio = summary.reported_tokens / summary.est_tokens if summary.est_tokens else 0
        print(
            f"  tokens reported by Bedrock: {summary.reported_tokens:,} over"
            f" {summary.reported_requests} requests (actual / estimate = {ratio:.2f})"
        )
        if ratio > 1.1:
            print(
                "  Estimates run low: make the texts shorter (TARGET_TOKENS in ingest/sec_10k.py,"
                " --max-chars in ingest/wands_text.py)\n"
                "  and lower --tpm by the same ratio, because the rate window counts estimates."
            )
    else:
        print("  Bedrock reported no token count in the response headers; calibrate another way.")
    print(f"  vectors: {args.out}")


if __name__ == "__main__":
    main()
