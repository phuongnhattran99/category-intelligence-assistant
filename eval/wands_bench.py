"""Benchmark product retrieval on WANDS: BM25, dense, hybrid (RRF), and rerank.

It answers three questions that week4-plan settled before any number was
seen (section 1.2): which embedding model the app keeps (D4), whether rerank
stays (D5), and whether the lexical branch joins the app (D6).

Search is exact (D2): every query is scored against every product vector by
cosine similarity, so model differences are not mixed with index noise.
Lexical search is SQLite FTS5 with BM25 over the same product texts that were
embedded (D1), so dense and hybrid see the same words.

Scoring (D3), fixed here before the first run:

- NDCG@10 with linear gains: Exact 2, Partial 1, Irrelevant 0. A product with
  no label for the query counts 0. The ideal ranking is built from the query's
  own labels. Reported times 100, as "points"; a query whose labels are all
  Irrelevant has no ideal ranking and is left out, and counted.
- Recall@50: Exact products in the top 50, over min(Exact products, 50).
  Queries without an Exact product are left out of the mean, and counted.
- judged@10: the share of the top 10 that carry any label for the query. Low
  values mean NDCG understates the ranking; they do not mean it is bad.
- Judged-only NDCG@10 (a "condensed" ranking): products without a label for
  the query are dropped from the ranking before scoring. Added on 19/11, after
  the first run, as a check on the incomplete labels: rerank lowered
  judged@10. It is printed under each decision; the rules still use NDCG@10.
- 95% intervals by bootstrap over queries (2,000 resamples, fixed seed).
  Differences are paired: both configurations use the same resampled queries.

Rerank goes through the Bedrock Rerank API (Cohere Rerank 3.5) on the top 50
of one configuration, paced at 3 calls a minute, the account's quota. Every
result is appended to a cache keyed by (query, candidates, model), so a run
that stops resumes where it was and a rerun spends nothing. A call that is
still throttled after one wait of 61 s stops the run: run it again. 480
queries take about 2 h 40 min and cost about $0.96 ($2.00 per 1,000 queries).
Do not run an evaluation at the same time: it shares the 3 calls a minute.

Usage:
    uv run --group ingest python -m eval.wands_bench --wands data/raw/wands/dataset \\
        --texts data/interim/wands/products-c1200.jsonl \\
        --model cohere=data/interim/wands/cohere-c1200,data/interim/wands/cohere-queries \\
        --out eval/results/wands-week4.json
    ... the same, plus --rerank cohere-hybrid
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from ingest.embed import RateWindow, read_chunks
from ingest.wands_text import read_labels, read_queries

K_CANDIDATES = 50
K_SCORE = 10
RRF_K = 60
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 2025
RERANK_MODEL = "cohere.rerank-v3-5:0"
RERANK_RPM = 3
THROTTLE_WAIT_SECONDS = 61.0
# Pre-registered thresholds, in NDCG@10 points (week4-plan section 1.2).
D4_TITAN_MARGIN = -1.0
D5_RERANK_GAIN = 2.0
D6_HYBRID_GAIN = 2.0
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class BenchError(ValueError):
    pass


# -- data ---------------------------------------------------------------------


@dataclass(frozen=True)
class Vectors:
    ids: list[str]
    matrix: np.ndarray  # rows L2-normalized, float32
    meta: dict


def load_vectors(directory: Path) -> Vectors:
    import pyarrow.parquet as pq

    parts = sorted(directory.glob("part-*.parquet"))
    if not parts:
        raise BenchError(f"no part-*.parquet in {directory}")
    ids: list[str] = []
    blocks: list[np.ndarray] = []
    for part in parts:
        table = pq.read_table(part, columns=["chunk_id", "embedding"])
        part_ids = table.column("chunk_id").to_pylist()
        flat = np.asarray(table.column("embedding").combine_chunks().flatten(), dtype=np.float32)
        blocks.append(flat.reshape(len(part_ids), -1))
        ids.extend(part_ids)
    dims = {b.shape[1] for b in blocks}
    if len(dims) != 1:
        raise BenchError(f"{directory}: parts disagree on dimensions {sorted(dims)}")
    if len(set(ids)) != len(ids):
        raise BenchError(f"{directory}: a chunk_id appears in more than one part")
    matrix = np.vstack(blocks)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(matrix)) or np.any(norms == 0):
        raise BenchError(f"{directory}: NaN, infinity or an all-zero vector")
    run_file = directory / "run.json"
    meta = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {}
    return Vectors(ids, (matrix / norms).astype(np.float32), meta)


def align(vectors: Vectors, wanted: Sequence[str], what: str) -> np.ndarray:
    """Rows of `vectors` in the order of `wanted`; every id must be present."""
    index = {cid: i for i, cid in enumerate(vectors.ids)}
    missing = [w for w in wanted if w not in index]
    extra = set(index) - set(wanted)
    if missing or extra:
        raise BenchError(
            f"{what}: {len(missing)} ids without a vector (e.g. {missing[:3]}),"
            f" {len(extra)} vectors not in the input (e.g. {sorted(extra)[:3]})"
        )
    return vectors.matrix[[index[w] for w in wanted]]


# -- retrieval ----------------------------------------------------------------


def dense_top(queries: np.ndarray, products: np.ndarray, k: int = K_CANDIDATES) -> np.ndarray:
    """Indices of the k most similar products per query, best first (exact search)."""
    scores = queries @ products.T
    # A full stable sort rather than argpartition: ties keep index order, so the
    # top k never depends on how a partial sort happened to split them.
    return np.argsort(-scores, axis=1, kind="stable")[:, : min(k, products.shape[0])]


def fts_query(text: str) -> str:
    """An FTS5 MATCH expression: every word quoted, joined by OR."""
    words = list(dict.fromkeys(w.lower() for w in _TOKEN_RE.findall(text)))
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in words)


class Lexical:
    def __init__(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(pid UNINDEXED, body, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO docs (pid, body) VALUES (?, ?)", zip(ids, texts, strict=True)
        )

    def search(self, text: str, k: int = K_CANDIDATES) -> list[str]:
        expression = fts_query(text)
        if not expression:
            return []
        rows = self.db.execute(
            "SELECT pid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), rowid LIMIT ?",
            (expression, k),
        )
        return [r[0] for r in rows]


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K, limit: int = K_CANDIDATES) -> list[str]:
    """Reciprocal rank fusion; ties go to the id seen first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    order = sorted(scores, key=lambda pid: -scores[pid])
    return order[:limit]


# -- scoring ------------------------------------------------------------------


def ndcg_at(ranking: Sequence[str], gains: Mapping[str, int], k: int = K_SCORE) -> float | None:
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    if not ideal:
        return None
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    dcg = sum(gains.get(pid, 0) / math.log2(i + 2) for i, pid in enumerate(ranking[:k]))
    return dcg / idcg


def recall_at(
    ranking: Sequence[str], gains: Mapping[str, int], k: int = K_CANDIDATES
) -> float | None:
    exact = {pid for pid, g in gains.items() if g == 2}
    if not exact:
        return None
    return len(exact & set(ranking[:k])) / min(len(exact), k)


def judged_at(ranking: Sequence[str], gains: Mapping[str, int], k: int = K_SCORE) -> float:
    top = ranking[:k]
    return sum(pid in gains for pid in top) / len(top) if top else 0.0


def bootstrap(
    values: np.ndarray, seed: int = BOOTSTRAP_SEED, resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[float, float]:
    """95% percentile interval of the mean, ignoring NaN (queries left out)."""
    kept = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    means = kept[rng.integers(0, len(kept), size=(resamples, len(kept)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(a: np.ndarray, b: np.ndarray, seed: int = BOOTSTRAP_SEED) -> tuple[float, tuple]:
    """Mean of a - b over queries scored in both, with its paired 95% interval."""
    both = ~(np.isnan(a) | np.isnan(b))
    diff = a[both] - b[both]
    return float(diff.mean()), bootstrap(diff, seed)


def score(rankings: Sequence[Sequence[str]], labels: Sequence[Mapping[str, int]]) -> dict:
    def arr(values):
        return np.array([np.nan if v is None else v for v in values], dtype=float)

    ndcg = arr(ndcg_at(r, g) for r, g in zip(rankings, labels, strict=True)) * 100
    recall = arr(recall_at(r, g) for r, g in zip(rankings, labels, strict=True)) * 100
    judged = arr(judged_at(r, g) for r, g in zip(rankings, labels, strict=True)) * 100
    condensed = (
        arr(ndcg_at([p for p in r if p in g], g) for r, g in zip(rankings, labels, strict=True))
        * 100
    )
    return {
        "ndcg10": ndcg,
        "ndcg10_condensed": condensed,
        "recall50": recall,
        "judged10": judged,
    }


# -- rerank -------------------------------------------------------------------


def rerank_request(query: str, docs: Sequence[str], model_arn: str) -> dict:
    return {
        "queries": [{"type": "TEXT", "textQuery": {"text": query}}],
        "sources": [
            {
                "type": "INLINE",
                "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": d}},
            }
            for d in docs
        ],
        "rerankingConfiguration": {
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "numberOfResults": len(docs),
                "modelConfiguration": {"modelArn": model_arn},
            },
        },
    }


def cache_key(query: str, candidates: Sequence[str], model_arn: str) -> str:
    return sha256(json.dumps([query, list(candidates), model_arn]).encode()).hexdigest()


def load_cache(path: Path) -> dict[str, list[str]]:
    cache: dict[str, list[str]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut by an interrupted run
            cache[row["key"]] = row["order"]
    return cache


def _throttled(error: Exception) -> bool:
    code = getattr(error, "response", {}).get("Error", {}).get("Code")
    return code in ("ThrottlingException", "TooManyRequestsException")


def rerank_all(
    client,
    queries: Sequence[str],
    candidates: Sequence[Sequence[str]],
    texts: Mapping[str, str],
    model_arn: str,
    cache_path: Path,
    window: RateWindow,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> tuple[list[list[str]], int, int]:
    """Reranked candidates per query, plus (calls made, results read from the cache)."""
    cache = load_cache(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out: list[list[str]] = []
    calls = cached = 0
    for n, (query, cands) in enumerate(zip(queries, candidates, strict=True), start=1):
        key = cache_key(query, cands, model_arn)
        if key in cache:
            out.append(cache[key])
            cached += 1
            continue
        request = rerank_request(query, [texts[c] for c in cands], model_arn)
        for attempt in (1, 2):
            window.acquire(1)
            try:
                response = client.rerank(**request)
                break
            except Exception as error:  # noqa: BLE001 - only throttling is retried
                if not _throttled(error) or attempt == 2:
                    raise
                log(f"  throttled at query {n}; waiting {THROTTLE_WAIT_SECONDS:.0f} s")
                sleep(THROTTLE_WAIT_SECONDS)
        order = [
            cands[r["index"]]
            for r in sorted(response["results"], key=lambda r: -r["relevanceScore"])
        ]
        if sorted(order) != sorted(cands):
            raise BenchError(
                f"rerank returned {len(order)} of {len(cands)} candidates for query {n}"
            )
        with cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "order": order}) + "\n")
        cache[key] = order
        out.append(order)
        calls += 1
        if calls % 10 == 0:
            log(f"  rerank {n}/{len(queries)} ({calls} calls, {cached} cached)")
    return out, calls, cached


# -- report -------------------------------------------------------------------


def summarize(results: Mapping[str, dict]) -> dict:
    out = {}
    for name, metrics in results.items():
        row = {}
        for metric, values in metrics.items():
            kept = values[~np.isnan(values)]
            row[metric] = round(float(kept.mean()), 2)
            row[f"{metric}_ci95"] = [round(x, 2) for x in bootstrap(values)]
            row[f"{metric}_queries"] = int(len(kept))
        out[name] = row
    return out


def decide(results: Mapping[str, dict], rerank_base: str | None) -> tuple[dict, list[str]]:
    """Apply D6, D4 and D5 of week4-plan, in that order, to what was measured."""
    differences: dict[str, dict] = {}
    lines: list[str] = []

    def rule(label: str, a: str, b: str, threshold: float, yes: str, no: str) -> float:
        mean, ci = paired(results[a]["ndcg10"], results[b]["ndcg10"])
        cmean, cci = paired(results[a]["ndcg10_condensed"], results[b]["ndcg10_condensed"])
        differences[f"{a} - {b}"] = {
            "points": round(mean, 2),
            "ci95": [round(x, 2) for x in ci],
            "condensed_points": round(cmean, 2),
            "condensed_ci95": [round(x, 2) for x in cci],
        }
        verdict = yes if mean >= threshold else no
        same = (cmean >= threshold) == (mean >= threshold)
        lines.append(
            f"{label} = {mean:+.2f} points [{ci[0]:+.2f}, {ci[1]:+.2f}]"
            f" (threshold {threshold:+.1f}) -> {verdict}\n"
            f"    judged-only NDCG: {cmean:+.2f} [{cci[0]:+.2f}, {cci[1]:+.2f}], "
            + (
                "same side of the threshold"
                if same
                else "OTHER side of the threshold: the rule stands, but report both"
            )
        )
        return mean

    models = sorted({n.rsplit("-", 1)[0] for n in results if n.endswith("-vector")})
    for m in models:
        rule(
            f"D6 {m}: hybrid - vector",
            f"{m}-hybrid",
            f"{m}-vector",
            D6_HYBRID_GAIN,
            "hybrid joins the app (FTS5 for the 10-K)",
            "vector only",
        )
    if {"cohere", "titan"} <= set(models):
        rule(
            "D4: titan-hybrid - cohere-hybrid",
            "titan-hybrid",
            "cohere-hybrid",
            D4_TITAN_MARGIN,
            "switch to Titan V2",
            "keep Cohere v4",
        )
    else:
        lines.append("D4: needs both cohere and titan")
    if rerank_base:
        rule(
            f"D5: {rerank_base}+rerank - {rerank_base}",
            f"{rerank_base}+rerank",
            rerank_base,
            D5_RERANK_GAIN,
            "keep rerank (if MRR on the golden set's text questions does not fall)",
            "drop rerank from the app",
        )
    else:
        lines.append("D5: needs --rerank")
    return differences, lines


def parse_model(spec: str) -> tuple[str, Path, Path]:
    name, sep, dirs = spec.partition("=")
    products, comma, queries = dirs.partition(",")
    if not sep or not comma or not name or not re.match(r"^[a-z0-9]+$", name):
        raise BenchError(
            f"--model takes name=PRODUCT_DIR,QUERY_DIR with a lower-case name: {spec!r}"
        )
    return name, Path(products), Path(queries)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wands", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--model", action="append", default=[], help="name=PRODUCT_DIR,QUERY_DIR")
    parser.add_argument("--rerank", help="configuration to rerank, such as cohere-hybrid")
    parser.add_argument(
        "--rerank-cache", type=Path, default=Path("data/interim/wands/rerank-cache.jsonl")
    )
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        models = [parse_model(s) for s in args.model]
        items = read_chunks(args.texts)
        pids = [i.chunk_id for i in items]
        texts = {i.chunk_id: i.text for i in items}
        queries = read_queries(args.wands / "query.csv")
        qids = [f"q{q.query_id}" for q in queries]
        gains: dict[str, dict[str, int]] = {q.query_id: {} for q in queries}
        for label in read_labels(args.wands / "label.csv"):
            gains.setdefault(label.query_id, {})[label.product_id] = label.gain
        labels = [gains[q.query_id] for q in queries]

        rankings: dict[str, list[list[str]]] = {}
        lexical = Lexical(pids, [texts[p] for p in pids])
        rankings["bm25"] = [lexical.search(q.query) for q in queries]
        inputs = {
            "texts": str(args.texts),
            "texts_sha256": sha256(args.texts.read_bytes()).hexdigest(),
        }
        for name, product_dir, query_dir in models:
            products = load_vectors(product_dir)
            query_vectors = load_vectors(query_dir)
            top = dense_top(
                align(query_vectors, qids, str(query_dir)), align(products, pids, str(product_dir))
            )
            rankings[f"{name}-vector"] = [[pids[i] for i in row] for row in top]
            rankings[f"{name}-hybrid"] = [
                rrf([d, b])
                for d, b in zip(rankings[f"{name}-vector"], rankings["bm25"], strict=True)
            ]
            inputs[name] = {
                "products": str(product_dir),
                "queries": str(query_dir),
                "model_id": products.meta.get("model_id"),
                "dimension": int(products.matrix.shape[1]),
                "products_input_sha256": products.meta.get("input_sha256"),
            }
        rerank_info = None
        if args.rerank:
            if args.rerank not in rankings:
                raise BenchError(f"--rerank {args.rerank!r} is not one of {sorted(rankings)}")
            import boto3

            from ingest._aws import NO_SDK_RETRIES

            model_arn = f"arn:aws:bedrock:{args.region}::foundation-model/{RERANK_MODEL}"
            client = boto3.client(
                "bedrock-agent-runtime", region_name=args.region, config=NO_SDK_RETRIES
            )
            started = time.monotonic()
            reranked, calls, cached = rerank_all(
                client,
                [q.query for q in queries],
                rankings[args.rerank],
                texts,
                model_arn,
                args.rerank_cache,
                RateWindow(10**9, RERANK_RPM),
            )
            rankings[f"{args.rerank}+rerank"] = reranked
            rerank_info = {
                "base": args.rerank,
                "model_arn": model_arn,
                "calls": calls,
                "cached": cached,
                "seconds": round(time.monotonic() - started),
            }
    except BenchError as error:
        sys.exit(str(error))

    results = {name: score(r, labels) for name, r in rankings.items()}
    summary = summarize(results)
    differences, lines = decide(results, args.rerank)

    print(f"{len(queries)} queries, {len(pids):,} products\n")
    print(
        f"{'configuration':24s} {'NDCG@10':>8s} {'95% interval':>16s}"
        f" {'Recall@50':>10s} {'judged@10':>10s} {'judged-only':>12s}"
    )
    for name, row in summary.items():
        lo, hi = row["ndcg10_ci95"]
        print(
            f"{name:24s} {row['ndcg10']:8.2f} {f'[{lo:.2f}, {hi:.2f}]':>16s}"
            f" {row['recall50']:10.2f} {row['judged10']:10.2f} {row['ndcg10_condensed']:12.2f}"
        )
    left_out = len(queries) - next(iter(summary.values()))["ndcg10_queries"]
    print(f"\n{left_out} queries have no Exact or Partial label and are left out of NDCG.")
    for line in lines:
        print(line)

    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "queries": len(queries),
        "products": len(pids),
        "scoring": {
            "ndcg": "NDCG@10, linear gains Exact 2, Partial 1, else 0, x100",
            "recall": "Exact in top 50 over min(Exact, 50), x100",
            "judged": "share of top 10 with any label, x100",
            "interval": (
                f"bootstrap over queries, {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}"
            ),
            "candidates": K_CANDIDATES,
            "rrf_k": RRF_K,
        },
        "inputs": inputs,
        "configurations": summary,
        "differences": differences,
        "decisions": lines,
        "rerank": rerank_info,
        "per_query_ndcg10": {
            name: [None if np.isnan(v) else round(float(v), 3) for v in r["ndcg10"]]
            for name, r in results.items()
        },
        "query_ids": [q.query_id for q in queries],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
