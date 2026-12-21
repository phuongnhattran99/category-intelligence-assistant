"""eval.wands_bench: the scoring is checked on hand-worked numbers before it scores a model."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from eval.wands_bench import (
    BenchError,
    Lexical,
    Vectors,
    align,
    bootstrap,
    cache_key,
    decide,
    dense_top,
    fts_query,
    judged_at,
    load_cache,
    load_vectors,
    ndcg_at,
    paired,
    recall_at,
    rerank_all,
    rerank_request,
    rrf,
    score,
)
from ingest.embed import RateWindow, write_part

GAINS = {"a": 2, "b": 1, "c": 0, "d": 2}


def test_ndcg_matches_a_hand_computed_value():
    # Ideal: 2, 2, 1 -> 2/1 + 2/log2(3) + 1/2. Ranking: d, x, b -> 2/1 + 0 + 1/2.
    ideal = 2 + 2 / math.log2(3) + 0.5
    assert ndcg_at(["d", "x", "b"], GAINS) == pytest.approx(2.5 / ideal)
    assert ndcg_at(["a", "d", "b"], GAINS) == pytest.approx(1.0)
    assert ndcg_at(["c", "x"], GAINS) == 0.0
    assert ndcg_at(["a"], {"a": 0, "b": 0}) is None


def test_ndcg_counts_only_the_top_ten():
    gains = {"r": 2}
    assert ndcg_at([f"x{i}" for i in range(10)] + ["r"], gains) == 0.0
    assert ndcg_at([f"x{i}" for i in range(9)] + ["r"], gains) == pytest.approx(1 / math.log2(11))


def test_recall_is_capped_at_fifty_and_needs_an_exact_product():
    assert recall_at(["a", "x"], GAINS) == 0.5
    many = {f"e{i}": 2 for i in range(80)}
    assert recall_at([f"e{i}" for i in range(50)], many) == 1.0
    assert recall_at(["b"], {"b": 1}) is None


def test_judged_counts_any_label():
    assert judged_at(["a", "c", "x", "y"], GAINS) == 0.5
    assert judged_at([], GAINS) == 0.0


def test_rrf_fuses_by_rank_and_breaks_ties_by_first_seen():
    fused = rrf([["a", "b", "c"], ["c", "a", "d"]])
    assert fused[:2] == ["a", "c"]
    assert rrf([["x"], ["y"]]) == ["x", "y"]
    assert len(rrf([[str(i) for i in range(80)]])) == 50


def test_rrf_uses_k_60():
    # y sits 60th in both lists, x first in one: 2/120 beats 1/61 only when k is 60.
    first = ["x"] + [f"f{i}" for i in range(58)] + ["y"]
    second = [f"g{i}" for i in range(59)] + ["y"]
    assert rrf([first, second])[:2] == ["y", "x"]


def test_fts_query_quotes_every_word():
    assert fts_query("Kid's bar-stool 24\"") == '"kid" OR "s" OR "bar" OR "stool" OR "24"'
    assert fts_query("rug rug RUG") == '"rug"'
    assert fts_query("!!!") == ""


def test_lexical_search_stems_and_survives_awkward_queries():
    lex = Lexical(["1", "2", "3"], ["blue area rug", "oak dining table", "rugs and runners"])
    assert set(lex.search("rugs")) == {"1", "3"}
    assert lex.search('dining-table"; DROP') == ["2"]
    assert lex.search("???") == []


def test_dense_top_is_exact_and_stable_on_ties():
    products = np.array([[1, 0], [0, 1], [1, 0], [0.6, 0.8]], dtype=np.float32)
    queries = np.array([[1, 0], [0, 1]], dtype=np.float32)
    top = dense_top(queries, products, k=3)
    assert top[0].tolist() == [0, 2, 3]
    assert top[1].tolist() == [1, 3, 0]


def test_vectors_load_normalized_and_must_match_the_input(tmp_path):
    write_part(tmp_path, ["p1", "p2"], [[3.0, 4.0], [0.0, 2.0]], "m", 2)
    vectors = load_vectors(tmp_path)
    assert np.allclose(np.linalg.norm(vectors.matrix, axis=1), 1.0)
    assert align(vectors, ["p2", "p1"], "x")[0].tolist() == pytest.approx([0.0, 1.0])
    with pytest.raises(BenchError, match="without a vector"):
        align(vectors, ["p1", "p2", "p3"], "x")
    with pytest.raises(BenchError, match="not in the input"):
        align(vectors, ["p1"], "x")
    write_part(tmp_path, ["p1"], [[1.0, 1.0]], "m", 2)
    with pytest.raises(BenchError, match="more than one part"):
        load_vectors(tmp_path)


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = np.append(np.sqrt(np.arange(200.0)) * 7.3, np.nan)
    lo, hi = bootstrap(values)
    assert (lo, hi) == bootstrap(values)
    assert lo < np.nanmean(values) < hi
    mean, (dlo, dhi) = paired(np.array([1.0, 2.0, np.nan]), np.array([0.0, 0.0, 5.0]))
    assert mean == 1.5 and dlo <= 1.5 <= dhi


def results_for(**ndcg: float) -> dict:
    return {
        name.replace("_", "-"): {
            "ndcg10": np.full(20, value),
            "ndcg10_condensed": np.full(20, value),
        }
        for name, value in ndcg.items()
    }


def test_decision_rules_sit_exactly_on_their_thresholds():
    results = results_for(
        cohere_vector=40.0, cohere_hybrid=42.0, titan_vector=30.0, titan_hybrid=41.0
    )
    results["cohere-hybrid+rerank"] = {
        "ndcg10": np.full(20, 43.99),
        "ndcg10_condensed": np.full(20, 44.5),
    }
    _, lines = decide(results, "cohere-hybrid")
    assert "cohere: hybrid - vector = +2.00" in lines[0] and "hybrid joins the app" in lines[0]
    assert "titan: hybrid - vector = +11.00" in lines[1]
    assert "-1.00 points" in lines[2] and "switch to Titan V2" in lines[2]
    assert "+1.99 points" in lines[3] and "drop rerank" in lines[3]
    assert "judged-only NDCG: +2.50" in lines[3] and "OTHER side" in lines[3]
    assert "same side" in lines[0]
    results["titan-hybrid"] = {"ndcg10": np.full(20, 40.99), "ndcg10_condensed": np.full(20, 41.0)}
    _, lines = decide(results, None)
    assert "keep Cohere v4" in lines[2] and lines[3] == "D5: needs --rerank"


def test_score_scales_to_points_and_marks_left_out_queries():
    metrics = score([["a"], ["z"]], [GAINS, {"z": 0}])
    assert metrics["ndcg10"][0] == pytest.approx(100 * 2 / (2 + 2 / math.log2(3) + 0.5))
    assert np.isnan(metrics["ndcg10"][1])


class FakeRerank:
    def __init__(self, throttle_first: int = 0) -> None:
        self.calls = 0
        self.throttle_first = throttle_first

    def rerank(self, **request):
        self.calls += 1
        if self.calls <= self.throttle_first:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "ThrottlingException"}}, "Rerank")
        n = len(request["sources"])
        # Reverse the candidates: the last one is the most relevant.
        return {"results": [{"index": i, "relevanceScore": i / n} for i in range(n)]}


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_rerank_paces_caches_and_resumes(tmp_path):
    clock = Clock()
    window = RateWindow(10**9, 3, clock=clock, sleep=clock.sleep)
    texts = {"a": "doc a", "b": "doc b", "c": "doc c"}
    cands = [["a", "b", "c"]] * 4
    queries = [f"q{i}" for i in range(4)]
    cache = tmp_path / "cache.jsonl"
    client = FakeRerank()
    out, calls, cached = rerank_all(
        client, queries, cands, texts, "arn", cache, window, sleep=clock.sleep, log=lambda _: None
    )
    assert out[0] == ["c", "b", "a"] and (calls, cached) == (4, 0)
    assert clock.now >= 60.0
    again, calls, cached = rerank_all(
        client, queries, cands, texts, "arn", cache, window, sleep=clock.sleep, log=lambda _: None
    )
    assert again == out and (calls, cached) == (0, 4) and client.calls == 4
    with cache.open("a") as fh:
        fh.write('{"key": "cut')
    assert len(load_cache(cache)) == 4


def test_rerank_waits_once_on_throttling_then_stops(tmp_path):
    clock = Clock()
    window = RateWindow(10**9, 3, clock=clock, sleep=clock.sleep)
    texts = {"a": "x", "b": "y"}
    client = FakeRerank(throttle_first=1)
    out, calls, _ = rerank_all(
        client,
        ["q"],
        [["a", "b"]],
        texts,
        "arn",
        tmp_path / "c.jsonl",
        window,
        sleep=clock.sleep,
        log=lambda _: None,
    )
    assert out == [["b", "a"]] and calls == 1 and clock.now >= 61.0
    from botocore.exceptions import ClientError

    with pytest.raises(ClientError):
        rerank_all(
            FakeRerank(throttle_first=2),
            ["other"],
            [["a", "b"]],
            texts,
            "arn",
            tmp_path / "d.jsonl",
            window,
            sleep=clock.sleep,
            log=lambda _: None,
        )


def test_rerank_request_shape_and_cache_key():
    request = rerank_request("salon chair", ["one", "two"], "arn:x")
    assert request["queries"] == [{"type": "TEXT", "textQuery": {"text": "salon chair"}}]
    assert request["sources"][1]["inlineDocumentSource"]["textDocument"]["text"] == "two"
    config = request["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert config["numberOfResults"] == 2 and config["modelConfiguration"]["modelArn"] == "arn:x"
    assert cache_key("q", ["a", "b"], "m") != cache_key("q", ["b", "a"], "m")
    assert json.loads(json.dumps(request)) == request


def test_vectors_dataclass_is_what_load_returns(tmp_path):
    write_part(tmp_path, ["p"], [[1.0, 0.0]], "m", 2)
    assert isinstance(load_vectors(tmp_path), Vectors)


def test_judged_only_ndcg_drops_unlabelled_products_before_scoring():
    metrics = score([["x", "a", "y", "d"]], [GAINS])
    plain = metrics["ndcg10"][0]
    condensed = metrics["ndcg10_condensed"][0]
    assert condensed == pytest.approx(100 * ndcg_at(["a", "d"], GAINS))
    assert condensed > plain
