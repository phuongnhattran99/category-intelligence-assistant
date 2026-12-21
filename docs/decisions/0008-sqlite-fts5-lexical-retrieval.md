# 0008. SQLite FTS5 in the image for lexical retrieval, not rank_bm25

- Status: Accepted. Measured 2026-11-11. Built for the week-4 benchmark on
  2026-11-19; not in the app yet: hybrid passed its bar only with Titan V2,
  which moves to week 5 (ADR 0016)
- Date: 2026-11-11

## Context

Hybrid retrieval needs a lexical branch (BM25) next to the dense one
(ADR 0002). The first plan used `rank_bm25`, which keeps its index in memory.
On a long-running container that is fine. On Lambda, every cold start would
rebuild the index, and Lambda bills by GB-second.

Here the lexical branch is not for matching SKUs, which go to Athena. It is for
rare domain terms in prose, such as GMROI, KVI or forward buying in a 10-K's
MD&A, where dense retrieval can miss.

## Decision

- Build an SQLite FTS5 index offline and ship the database file in the
  container image.
- Rank with FTS5's `bm25()`, using `tokenize='porter unicode61'`. Stemming
  matters: "rugs" must match "rug".
- Fuse the lexical and dense results with reciprocal rank fusion. Fusion uses
  ranks, so the two score scales never need normalising.
- Rerank the fused list (ADR 0009). Week 4 turned rerank off in the app
  (ADR 0016).
- **Week 4:** the branch is built in `eval/wands_bench.py`, not in the image.
  Each query word is quoted and the words are joined with `OR`: WANDS queries
  hold `-`, `'` and `"`, and FTS5's default `AND` returns too little for long
  queries.

## Evidence

Measured on 45,000 synthetic chunks, each option in its own process:

| Option | Cold start | Query | Memory | File |
|---|---|---|---|---|
| `rank_bm25`, built in memory | 3.62 s | 56 ms | 632 MB | none |
| `rank_bm25`, pickle loaded from S3 | 0.80 s | 49 ms | 1,013 MB | 68 MB |
| **SQLite FTS5 in the image** | **0.5 ms** | **1.5 ms** | **59 MB** | 76 MB |

The corpus was random tokens. Real text has longer posting lists for common
words, but `rank_bm25` scores every document on every query while FTS5 uses an
inverted index, so the gap should only widen.

On WANDS (2026-11-19, 479 queries, ADR 0016), BM25 alone scored 69.78
NDCG@10. Fused with vectors, it added +0.84 points to Cohere Embed v4
[−0.36; +1.96] and +2.05 to Titan V2 [+0.90; +3.18], against a bar of +2.0.
The app runs Cohere in week 4, so FTS5 stays out of the image.

## Alternatives considered

- **Pickle from S3:** it uses more memory than rebuilding the index, because
  unpickling holds the buffer and the object graph at once.
- **Provisioned concurrency** (about $11/month) to hide a 3.6 s cold start.
  With FTS5 there is nothing left to hide.
- **Rerank instead of BM25:** a category error. A reranker only reorders what
  retrieval found, and it cannot recover a passage that no retriever returned.

## Consequences

- FTS5's `bm25()` has fixed k1 and b, so they cannot be tuned.
- `.dockerignore` excludes `data/` and `*.db`. The build must place the index
  where the image will include it.
- The memory saving buys headroom, not a smaller Lambda. Memory stays at
  1024 MB for CPU during init (ADR 0003). The 2026-11-11 expectation of running
  at 128-256 MB was overtaken by the week-1 cold-start measurements.

## Revisit when

- Week 5 switches the app to Titan V2 with hybrid retrieval (ADR 0016): build
  the FTS5 index of the 217 10-K chunks into the image then.
- The golden set's 10-K questions miss rare terms that dense retrieval drops.
- Evaluation shows that tuning k1/b would improve NDCG, or the corpus outgrows
  a database file baked into an image.
