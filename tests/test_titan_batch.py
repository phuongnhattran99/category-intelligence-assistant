"""ingest.titan_batch: batch records, one job per run, output joined back on recordId."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from ingest.embed import RUN_FILE, Item, RateWindow
from ingest.titan_batch import (
    DIMENSION,
    FAILED_FILE,
    MODEL_ID,
    CollectError,
    RunError,
    batch_records,
    collect,
    embed_queries,
    prepare,
    status,
    submit,
)

VECTOR = [0.03125] * DIMENSION
ARN = "arn:aws:bedrock:us-west-2:111122223333:model-invocation-job/abc123def456"


def items(n: int) -> list[Item]:
    return [Item(str(i), f"product {i}", 5) for i in range(n)]


class FakeS3:
    def __init__(self, page_size: int = 2) -> None:
        self.objects: dict[str, bytes] = {}
        self.page_size = page_size

    def upload_file(self, filename, bucket, key):
        self.objects[key] = Path(filename).read_bytes()

    def put(self, key: str, lines) -> None:
        if isinstance(lines, dict):
            self.objects[key] = json.dumps(lines).encode()
        else:
            self.objects[key] = "\n".join(json.dumps(x) for x in lines).encode()

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start : start + self.page_size]
        more = start + self.page_size < len(keys)
        out = {"Contents": [{"Key": k} for k in page], "IsTruncated": more}
        if more:
            out["NextContinuationToken"] = str(start + self.page_size)
        return out

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


class FakeBedrock:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create_model_invocation_job(self, **kwargs):
        self.calls.append(kwargs)
        return {"jobArn": ARN}

    def get_model_invocation_job(self, jobIdentifier):
        return {
            "jobArn": jobIdentifier,
            "status": "InProgress",
            "totalRecordCount": 100,
            "processedRecordCount": 40,
            "roleArn": "not shown",
        }


def ok(rid: str, tokens: int = 3) -> dict:
    return {
        "recordId": rid,
        "modelInput": {},
        "modelOutput": {"embedding": VECTOR, "inputTextTokenCount": tokens},
    }


def test_batch_records_hold_the_invoke_model_body():
    records = batch_records(items(150), limit=100)
    assert len(records) == 100
    assert records[0] == {
        "recordId": "0",
        "modelInput": {"inputText": "product 0", "dimensions": 1024, "normalize": True},
    }
    with pytest.raises(RunError, match="at least 100"):
        batch_records(items(99))
    with pytest.raises(RunError, match="at most"):
        batch_records(items(5), minimum=1, maximum=4)
    with pytest.raises(RunError, match="context"):
        batch_records([Item("big", "x", 9_000)] * 1, minimum=1)


def test_prepare_uploads_under_the_run_and_keeps_a_local_copy(tmp_path):
    s3 = FakeS3()
    key, n = prepare(s3, items(120), "bucket", "test100", root=tmp_path, limit=100)
    assert (key, n) == ("batch/input/test100/input.jsonl", 100)
    local = (tmp_path / "test100" / "input.jsonl").read_bytes()
    assert s3.objects[key] == local
    with pytest.raises(RunError, match="--run"):
        prepare(s3, items(120), "bucket", "Test_100", root=tmp_path)


def test_submit_sends_one_job_per_run(tmp_path):
    prepare(FakeS3(), items(100), "bucket", "test100", root=tmp_path)
    bedrock = FakeBedrock()
    arn = submit(
        bedrock,
        "bucket",
        "test100",
        "arn:aws:iam::111122223333:role/r",
        root=tmp_path,
        now=datetime(2026, 11, 19, 1, 2, 3, tzinfo=UTC),
    )
    assert arn == ARN
    (call,) = bedrock.calls
    assert call["modelId"] == MODEL_ID
    assert call["roleArn"].endswith(":role/r")
    assert call["inputDataConfig"]["s3InputDataConfig"] == {
        "s3Uri": "s3://bucket/batch/input/test100/",
        "s3InputFormat": "JSONL",
    }
    assert (
        call["outputDataConfig"]["s3OutputDataConfig"]["s3Uri"]
        == "s3://bucket/batch/output/test100/"
    )
    assert call["jobName"] == "ci-titan-test100-20261119010203" and len(call["jobName"]) <= 63
    assert call["clientRequestToken"].startswith("test100-")
    job = json.loads((tmp_path / "test100" / "job.json").read_text())
    assert job["jobArn"] == ARN and job["records"] == 100
    with pytest.raises(RunError, match="already has a job"):
        submit(bedrock, "bucket", "test100", "role", root=tmp_path)
    with pytest.raises(RunError, match="already submitted"):
        prepare(FakeS3(), items(100), "bucket", "test100", root=tmp_path)
    assert len(bedrock.calls) == 1


def test_submit_needs_a_prepared_input(tmp_path):
    with pytest.raises(RunError, match="prepare first"):
        submit(FakeBedrock(), "bucket", "nothing", "role", root=tmp_path)


def test_status_shows_state_and_counts_only():
    shown = status(FakeBedrock(), ARN)
    assert shown == {"status": "InProgress", "totalRecordCount": 100, "processedRecordCount": 40}


def prepared(tmp_path, n: int = 100) -> FakeS3:
    s3 = FakeS3()
    prepare(s3, items(n), "bucket", "run1", root=tmp_path)
    return s3


def test_collect_joins_on_record_id_in_input_order(tmp_path):
    s3 = prepared(tmp_path)
    ids = [str(i) for i in range(100)]
    s3.put("batch/output/run1/job/input.jsonl.out", [ok(r) for r in reversed(ids[50:])])
    s3.put("batch/output/run1/job/more.jsonl.out", [ok(r) for r in ids[:50]])
    s3.put(
        "batch/output/run1/job/manifest.json.out", {"totalRecordCount": 100, "inputTokenCount": 300}
    )
    out = tmp_path / "vectors"
    got = collect(s3, "bucket", "run1", out, root=tmp_path, log=lambda _: None)
    assert got.tokens == 300 and got.manifest["inputTokenCount"] == 300 and got.files == 2
    written = [
        r
        for p in sorted(out.glob("part-*.parquet"))
        for r in pq.read_table(p).column("chunk_id").to_pylist()
    ]
    assert written == ids
    table = pq.read_table(sorted(out.glob("part-*.parquet"))[0])
    assert table.column("input_type").to_pylist()[0] == "symmetric"
    assert len(table.column("embedding").to_pylist()[0]) == DIMENSION
    assert json.loads((out / RUN_FILE).read_text())["model_id"] == MODEL_ID
    with pytest.raises(RunError, match="already holds parts"):
        collect(s3, "bucket", "run1", out, root=tmp_path)


def test_collect_writes_nothing_when_records_failed(tmp_path):
    s3 = prepared(tmp_path)
    lines = [ok(str(i)) for i in range(98)]
    lines.append(
        {
            "recordId": "98",
            "modelInput": {},
            "error": {"errorCode": 400, "errorMessage": "bad request"},
        }
    )
    lines.append({"recordId": "99", "modelOutput": {"embedding": [0.1] * 8}})
    s3.put("batch/output/run1/job/input.jsonl.out", lines)
    out = tmp_path / "vectors"
    with pytest.raises(CollectError, match="98: 400: bad request.*99: expected 1024"):
        collect(s3, "bucket", "run1", out, root=tmp_path)
    assert not out.exists()
    collect(s3, "bucket", "run1", out, root=tmp_path, allow_missing=2, log=lambda _: None)
    assert set(json.loads((out / "missing.json").read_text())) == {"98", "99"}


def test_collect_counts_duplicates_and_unknown_ids(tmp_path):
    s3 = prepared(tmp_path)
    second = ok("7")
    second["modelOutput"]["embedding"] = [0.5] * DIMENSION
    lines = [ok(str(i)) for i in range(100)] + [second, ok("stranger")]
    s3.put("batch/output/run1/job/input.jsonl.out", lines)
    got = collect(s3, "bucket", "run1", tmp_path / "v", root=tmp_path, log=lambda _: None)
    assert got.duplicates == 1 and got.unknown == ["stranger"] and len(got.vectors) == 100
    assert got.vectors["7"] == VECTOR and got.tokens == 300


def test_collect_before_any_output_says_so(tmp_path):
    s3 = prepared(tmp_path)
    with pytest.raises(CollectError, match="no output files"):
        collect(s3, "bucket", "run1", tmp_path / "v", root=tmp_path)


class FakeRuntime:
    def __init__(self, errors: dict[str, list[str]] | None = None) -> None:
        self.bodies: list[dict] = []
        # text -> error codes to raise, one per call, before succeeding
        self.errors = {k: list(v) for k, v in (errors or {}).items()}

    def invoke_model(self, **kwargs):
        body = json.loads(kwargs["body"])
        self.bodies.append(body)
        pending = self.errors.get(body["inputText"])
        if pending:
            from botocore.exceptions import ClientError

            code = pending.pop(0) if pending[0] != "always" else "ModelErrorException"
            raise ClientError({"Error": {"Code": code, "Message": "try again"}}, "InvokeModel")
        payload = {"embedding": VECTOR, "inputTextTokenCount": 2}
        return {"body": io.BytesIO(json.dumps(payload).encode())}


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_queries_stay_under_the_request_rate_and_resume(tmp_path):
    clock = Clock()
    window = RateWindow(240_000, 50, clock=clock, sleep=clock.sleep)
    client = FakeRuntime()
    queries = [Item(f"q{i}", f"query {i}", 2) for i in range(120)]
    n, tokens, failed = embed_queries(
        client,
        queries[:100],
        tmp_path,
        window,
        sleep=clock.sleep,
        log=lambda _: None,
        flush_every=40,
    )
    assert (n, tokens, failed) == (100, 200, {})
    assert clock.now >= 60.0
    assert client.bodies[0] == {"inputText": "query 0", "dimensions": 1024, "normalize": True}
    n, _, _ = embed_queries(
        client, queries, tmp_path, window, sleep=clock.sleep, log=lambda _: None
    )
    assert n == 20 and len(client.bodies) == 120


def embedded_ids(out) -> list[str]:
    return [
        r
        for p in sorted(out.glob("part-*.parquet"))
        for r in pq.read_table(p).column("chunk_id").to_pylist()
    ]


def run_items(client, items, out, clock):
    window = RateWindow(240_000, 50, clock=clock, sleep=clock.sleep)
    return embed_queries(client, items, out, window, sleep=clock.sleep, log=lambda _: None)


def test_a_transient_model_error_is_retried_with_a_growing_wait(tmp_path):
    clock = Clock()
    client = FakeRuntime({"text 1": ["ModelErrorException", "ModelErrorException"]})
    items = [Item(str(i), f"text {i}", 2) for i in range(3)]
    n, _, failed = run_items(client, items, tmp_path, clock)
    assert (n, failed) == (3, {})
    assert embedded_ids(tmp_path) == ["0", "1", "2"]
    assert clock.now >= 6.0
    assert not (tmp_path / FAILED_FILE).exists()


def test_a_record_that_keeps_failing_is_skipped_listed_and_retried_next_run(tmp_path):
    clock = Clock()
    items = [Item(str(i), f"text {i}", 2) for i in range(4)]
    n, _, failed = run_items(FakeRuntime({"text 2": ["always"]}), items, tmp_path, clock)
    assert n == 3 and set(failed) == {"2"} and failed["2"].startswith("ModelErrorException")
    assert embedded_ids(tmp_path) == ["0", "1", "3"]
    assert json.loads((tmp_path / FAILED_FILE).read_text()) == failed
    client = FakeRuntime()
    n, _, failed = run_items(client, items, tmp_path, clock)
    assert (n, failed, len(client.bodies)) == (1, {}, 1)
    assert sorted(embedded_ids(tmp_path)) == ["0", "1", "2", "3"]
    assert not (tmp_path / FAILED_FILE).exists()


def test_other_errors_stop_the_run_but_keep_finished_vectors(tmp_path):
    from botocore.exceptions import ClientError

    clock = Clock()
    items = [Item(str(i), f"text {i}", 2) for i in range(5)]
    with pytest.raises(ClientError):
        run_items(FakeRuntime({"text 3": ["ValidationException"]}), items, tmp_path, clock)
    assert embedded_ids(tmp_path) == ["0", "1", "2"]


def test_a_service_outage_stops_after_twenty_failures_in_a_row(tmp_path):
    clock = Clock()
    items = [Item(str(i), f"text {i}", 2) for i in range(30)]
    always = {f"text {i}": ["always"] for i in range(2, 30)}
    with pytest.raises(RunError, match="in a row"):
        run_items(FakeRuntime(always), items, tmp_path, clock)
    assert embedded_ids(tmp_path) == ["0", "1"]
    assert len(json.loads((tmp_path / FAILED_FILE).read_text())) == 20


def test_scattered_failures_do_not_count_as_an_outage(tmp_path):
    clock = Clock()
    items = [Item(str(i), f"text {i}", 2) for i in range(45)]
    every_other = {f"text {i}": ["always"] for i in range(1, 45, 2)}
    n, _, failed = run_items(FakeRuntime(every_other), items, tmp_path, clock)
    assert (n, len(failed)) == (23, 22)
