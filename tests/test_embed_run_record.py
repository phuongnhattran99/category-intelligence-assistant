"""ingest.embed: --input-type, and run.json so a resumed run cannot mix two runs."""

from __future__ import annotations

import io
import json

import pyarrow.parquet as pq
import pytest

from ingest.embed import (
    RUN_FILE,
    Embedder,
    Item,
    RateWindow,
    RunMismatch,
    ensure_run_record,
    run,
    run_record,
    write_part,
)


class FakeClient:
    def __init__(self, dimension: int = 4) -> None:
        self.bodies: list[dict] = []
        self.dimension = dimension

    def invoke_model(self, **kwargs):
        body = json.loads(kwargs["body"])
        self.bodies.append(body)
        vectors = [[0.5] * self.dimension for _ in body["texts"]]
        return {"body": io.BytesIO(json.dumps({"embeddings": {"float": vectors}}).encode())}


def test_input_type_defaults_to_the_corpus_side():
    assert Embedder(FakeClient()).request_body(["a"])["input_type"] == "search_document"
    query = Embedder(FakeClient(), input_type="search_query")
    assert query.request_body(["a"])["input_type"] == "search_query"
    with pytest.raises(ValueError, match="input_type"):
        Embedder(FakeClient(), input_type="search")


def test_queries_are_sent_and_recorded_as_queries(tmp_path):
    client = FakeClient()
    embedder = Embedder(client, dimension=4, input_type="search_query")
    run(
        [Item("q0", "salon chair", 3)], embedder, RateWindow(1000, 10), tmp_path, log=lambda _: None
    )
    assert client.bodies[0]["input_type"] == "search_query"
    (part,) = sorted(tmp_path.glob("part-*.parquet"))
    assert pq.read_table(part).column("input_type").to_pylist() == ["search_query"]


def test_write_part_keeps_the_old_default(tmp_path):
    part = write_part(tmp_path, ["c1"], [[0.1, 0.2]], "m", 2)
    assert pq.read_table(part).column("input_type").to_pylist() == ["search_document"]


def record_for(tmp_path, text: str, input_type: str = "search_document") -> dict:
    chunks = tmp_path / f"chunks-{len(text)}-{input_type}.jsonl"
    chunks.write_text(text, encoding="utf-8")
    return run_record(chunks, Embedder(FakeClient(), input_type=input_type))


def test_a_new_directory_gets_a_run_record_and_resumes_with_the_same_one(tmp_path):
    out = tmp_path / "out"
    record = record_for(tmp_path, "same input")
    ensure_run_record(out, record)
    assert json.loads((out / RUN_FILE).read_text())["input_sha256"] == record["input_sha256"]
    write_part(out, ["c1"], [[0.1, 0.2]], "m", 2)
    ensure_run_record(out, record)


@pytest.mark.parametrize(
    ("text", "input_type", "named"),
    [
        ("other input", "search_document", "input_sha256"),
        ("same input", "search_query", "input_type"),
    ],
)
def test_a_different_run_is_refused(tmp_path, text, input_type, named):
    out = tmp_path / "out"
    ensure_run_record(out, record_for(tmp_path, "same input"))
    write_part(out, ["c1"], [[0.1, 0.2]], "m", 2)
    with pytest.raises(RunMismatch, match=named):
        ensure_run_record(out, record_for(tmp_path, text, input_type))


def test_an_old_directory_without_a_record_resumes_with_a_warning(tmp_path):
    out = tmp_path / "out"
    write_part(out, ["c1"], [[0.1, 0.2]], "m", 2)
    said: list[str] = []
    ensure_run_record(out, record_for(tmp_path, "x"), log=said.append)
    assert said and "warning" in said[0]
    assert not (out / RUN_FILE).exists()
