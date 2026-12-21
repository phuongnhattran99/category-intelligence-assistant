"""Tests for the embedding job: batching, pacing, retries, response checks, resume."""

from __future__ import annotations

import io
import json

import pytest
from botocore.exceptions import ClientError, ConnectionClosedError

from ingest._aws import NO_SDK_RETRIES, call_with_backoff
from ingest.embed import (
    DIMENSION,
    Embedder,
    EmbeddingError,
    Item,
    RateWindow,
    plan_batches,
    read_chunks,
    run,
)


def throttle(code: str = "ThrottlingException") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "slow down"}}, "InvokeModel")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeBedrock:
    """Returns one distinct, valid vector per text, and records every request body."""

    def __init__(
        self, shape: str = "by_type", header: str | None = None, fail_first: int = 0
    ) -> None:
        self.bodies: list[dict] = []
        self.shape = shape
        self.header = header
        self.fail_first = fail_first

    def invoke_model(self, *, modelId, body, contentType, accept):
        if self.fail_first:
            self.fail_first -= 1
            raise throttle()
        request = json.loads(body)
        self.bodies.append({"modelId": modelId, **request})
        vectors = [
            [0.0] * (DIMENSION - 1) + [float(len(self.bodies) * 1000 + i + 1)]
            for i, _ in enumerate(request["texts"])
        ]
        payload = (
            {"embeddings": {"float": vectors}}
            if self.shape == "by_type"
            else {"embeddings": vectors}
        )
        headers = {"x-amzn-bedrock-input-token-count": self.header} if self.header else {}
        return {
            "body": io.BytesIO(json.dumps(payload).encode()),
            "ResponseMetadata": {"HTTPHeaders": headers},
        }


def items(n: int, tokens: int = 100) -> list[Item]:
    return [Item(f"doc#{i:04d}", f"text {i}", tokens) for i in range(n)]


def test_batches_respect_the_text_and_token_caps():
    assert [len(b) for b in plan_batches(items(200))] == [96, 96, 8]
    assert [len(b) for b in plan_batches(items(10, tokens=300), max_tokens=1000)] == [3, 3, 3, 1]


def test_rate_window_waits_for_the_token_budget():
    clock = FakeClock()
    window = RateWindow(
        tokens_per_minute=1000, requests_per_minute=100, clock=clock, sleep=clock.sleep
    )
    assert window.acquire(600) == 0
    clock.now = 10
    waited = window.acquire(600)
    assert clock.now == pytest.approx(60)
    assert waited == pytest.approx(50)


def test_rate_window_waits_for_the_request_budget():
    clock = FakeClock()
    window = RateWindow(
        tokens_per_minute=10**6, requests_per_minute=2, clock=clock, sleep=clock.sleep
    )
    window.acquire(1)
    window.acquire(1)
    window.acquire(1)
    assert clock.now == pytest.approx(60)


def test_one_request_over_the_whole_budget_is_refused_not_waited_on_forever():
    window = RateWindow(tokens_per_minute=100, requests_per_minute=10)
    with pytest.raises(ValueError, match="exceeds"):
        window.acquire(101)


@pytest.mark.parametrize("shape", ["by_type", "flat"])
def test_request_body_and_both_response_shapes(shape):
    fake = FakeBedrock(shape=shape, header="42")
    vectors, reported = Embedder(fake).embed(["a", "b"])
    body = fake.bodies[0]
    assert body["modelId"] == "us.cohere.embed-v4:0"
    assert body["input_type"] == "search_document"
    assert body["truncate"] == "NONE"
    assert (body["output_dimension"], body["embedding_types"]) == (DIMENSION, ["float"])
    assert len(vectors) == 2 and all(len(v) == DIMENSION for v in vectors)
    assert reported == 42


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([[0.1] * DIMENSION], "sent 2 texts, received 1"),
        ([[0.1] * DIMENSION, [0.1] * 1024], "1024 dimensions"),
        ([[0.1] * DIMENSION, [float("nan")] * DIMENSION], "NaN"),
        ([[0.1] * DIMENSION, [0.0] * DIMENSION], "all zeros"),
    ],
)
def test_bad_responses_are_errors_not_stored_vectors(vectors, message):
    with pytest.raises(EmbeddingError, match=message):
        Embedder(object())._validate(["a", "b"], vectors)


def test_backoff_retries_throttling_then_succeeds():
    calls, slept = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise throttle()
        return "ok"

    assert call_with_backoff(flaky, sleep=slept.append, rng=lambda: 1.0, log=lambda _: None) == "ok"
    assert slept == [2.0, 4.0]


def test_backoff_gives_up_and_never_retries_other_errors():
    slept = []
    with pytest.raises(ClientError):
        call_with_backoff(
            lambda: (_ for _ in ()).throw(throttle()),
            attempts=3,
            sleep=slept.append,
            log=lambda _: None,
        )
    assert len(slept) == 2
    slept.clear()
    with pytest.raises(ClientError):
        call_with_backoff(
            lambda: (_ for _ in ()).throw(throttle("AccessDeniedException")), sleep=slept.append
        )
    assert slept == []


def test_network_failures_are_retried_then_raised():
    slept = []

    def drop():
        raise ConnectionClosedError(endpoint_url="https://s3vectors.us-west-2.api.aws")

    with pytest.raises(ConnectionClosedError):
        call_with_backoff(drop, attempts=3, sleep=slept.append, log=lambda _: None)
    assert len(slept) == 2


def test_connect_timeout_leaves_room_to_upload_a_request_body():
    # urllib3 keeps the connect timeout on the socket while the body is sent,
    # and sendall treats it as the limit for the whole send (15/11).
    assert NO_SDK_RETRIES.connect_timeout >= 60


def test_read_chunks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "c.jsonl"
    row = {"chunk_id": "x#0001", "chunk_text": "hello", "est_tokens": 2}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_chunks(path)


def test_run_writes_parquet_and_resumes_without_re_embedding(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    clock = FakeClock()
    fake = FakeBedrock(fail_first=1)
    window = RateWindow(10**6, 100, clock=clock, sleep=clock.sleep)
    out = tmp_path / "emb"

    first = run(items(100), Embedder(fake), window, out, sleep=lambda _: None, log=lambda _: None)
    assert (first.chunks, first.requests) == (100, 2)
    table = pq.read_table(sorted(out.glob("part-*.parquet"))[0])
    assert table.column("chunk_id").to_pylist()[0] == "doc#0000"
    assert len(table.column("embedding").to_pylist()[0]) == DIMENSION
    assert not list(out.glob(".*.tmp"))

    again = run(items(130), Embedder(fake), window, out, sleep=lambda _: None, log=lambda _: None)
    assert (again.chunks, again.requests) == (30, 1)
    assert fake.bodies[-1]["texts"][0] == "text 100"
