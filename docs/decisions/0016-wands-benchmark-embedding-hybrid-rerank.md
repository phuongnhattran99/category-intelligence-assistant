# 0016. Choose the embedding model, hybrid retrieval and rerank by a benchmark on WANDS, with the rules written first

- Status: Accepted. Week 4 runs Cohere Embed v4, vector only, rerank off;
  Titan V2 with hybrid retrieval is measured on the 10-K in week 5
- Date: 2026-11-19

## Context

Three retrieval choices were open at the start of week 4: which embedding
model, whether to add lexical retrieval (ADR 0008), and whether to keep rerank
(ADR 0009). The app searches 217 chunks of the 10-K. Ten questions about them
(the week-2 milestone) are too few to see a difference of two points.

WANDS (ADR 0007) comes with 480 queries and 233,448 relevance labels on its
42,994 products: Exact, Partial or Irrelevant. It measures product search, not
search in a filing, but it is the largest labelled set the project has.

The two models differ outside quality too. In this account Titan Text
Embeddings V2 allows 60 requests a minute and is called in-Region; Cohere
Embed v4 allows 20 a minute, shared with the app, and only through a US
inference profile (ADR 0001).

## Decision

- **The rules were written before any number** (week-4 plan, 2026-11-18):
  - **Scoring:** NDCG@10 with gains Exact 2, Partial 1, Irrelevant 0. A
    product without a label scores 0, and the share of labelled products in
    the top 10 is reported beside it. Recall@50 for the retrieval layer. 95%
    intervals by bootstrap over queries (2,000 resamples, seed 2025);
    differences are paired on the same queries.
  - **D4, embedding model:** Titan replaces Cohere if Titan hybrid scores at
    least Cohere hybrid − 1.0 point of NDCG@10.
  - **D5, rerank:** kept only if it adds at least 2.0 points over the best
    configuration, on the same 50 candidates.
  - **D6, hybrid:** goes into the app only if it adds at least 2.0 points over
    vector alone.
- **The text embedded:** one vector per product: name, class, category path,
  description and features, cut at 1,200 characters on a feature boundary.
  Both models and BM25 read the same text.
- **The search:** exact cosine with numpy over the stored vectors, top 50, not
  S3 Vectors: the benchmark compares models and layers, and an approximate
  index would add noise. BM25 is SQLite FTS5 (`porter unicode61`), each query
  word quoted and joined with `OR`. Hybrid is reciprocal rank fusion (k = 60)
  of the two top-50 lists. Rerank is Cohere Rerank 3.5 through the Rerank API
  on the top 50.
- **What the rules gave, applied in the plan's order (D4, D5, then D6 for the
  chosen model):** Titan V2, no rerank, hybrid.
- **What week 4 runs:** Cohere Embed v4, vector only, rerank off
  (`app/tools/documents.py` passes `use_rerank=False`). The cut order written
  on 2026-11-18, before any number, already said to defer the Titan switch and
  hybrid in the app if time ran short; it was applied on 2026-11-19,
  after the results, because both rules that chose Titan and hybrid landed
  next to their thresholds (Evidence). Titan hybrid moves to week 5, behind
  its own gate below.
- **The gate for switching the app to Titan:** a new 1024-dimension index of
  the 217 10-K chunks embedded with Titan, then the week-2 milestone and the
  20+ 10-K questions of the golden set (hit@8, MRR), before and after.

## Evidence

All on 479 queries (one query has no Exact or Partial label), 2026-11-19.

| Configuration | NDCG@10 [95%] | Recall@50 | Labelled in top 10 | NDCG on labelled products only |
|---|---|---|---|---|
| BM25 (FTS5) | 69.78 [67.03; 72.53] | 66.88 | 80.81% | 81.32 |
| Cohere vector | 76.66 [74.40; 79.12] | 69.12 | 86.17% | 85.30 |
| Cohere hybrid | 77.50 [75.11; 79.93] | 70.55 | 87.02% | 85.59 |
| Titan vector | 75.62 [73.34; 78.04] | 66.80 | 86.29% | 83.22 |
| Titan hybrid | 77.67 [75.32; 80.00] | 69.39 | 87.69% | 84.18 |
| Cohere hybrid + rerank | 76.90 [74.55; 79.17] | 70.55 | 84.62% | 87.15 |

| Rule | Bar | Difference in NDCG@10 [95%] | On labelled products only [95%] | Result |
|---|---|---|---|---|
| D4: Titan hybrid − Cohere hybrid | ≥ −1.0 | +0.17 [−0.95; +1.24] | −1.41 [−2.21; −0.63] | Titan; the second measure falls on the other side |
| D5: Cohere hybrid + rerank − Cohere hybrid | ≥ +2.0 | −0.60 [−2.02; +0.79] | +1.56 [+0.72; +2.42] | No rerank; both measures agree |
| D6 for Titan: hybrid − vector | ≥ +2.0 | +2.05 [+0.90; +3.18] | +0.96 [+0.17; +1.76] | Hybrid, by 0.05 points; the second measure falls on the other side |
| D6 for Cohere: hybrid − vector | ≥ +2.0 | +0.84 [−0.36; +1.96] | +0.29 [−0.48; +1.10] | Vector only |

- **The scorer was checked before it judged models:** random vectors score
  0.47 NDCG@10, BM25 69.78.
- **The two measures bracket the truth.** NDCG@10 counts an unlabelled
  product as irrelevant, so it is a lower bound for a configuration that
  brings up unlabelled products. Dropping them before scoring is an upper
  bound, and a generous one: random vectors fused with BM25 score 79.2 that
  way against 32.5 on NDCG@10. The rules use NDCG@10, as written; the second
  measure is reported, not used to decide.
- **Comparing the two configurations the app could actually run:** Titan
  hybrid − Cohere vector is +1.01 points of NDCG@10 and −1.12 on labelled
  products only (difference of means on the same queries; no paired
  interval). Neither measure shows two points either way.
- **What removing rerank saves:** $0.002 a request, the dearest step of an
  answer; a quota of 3 calls a minute for the whole account (ADR 0009); about
  0.3 s (warm rerank 334-346 ms, measured from Vietnam).
- **Cost and time of the embeddings:** Cohere, about 12.4M tokens (10.41M
  estimated × 1.19 measured on a sample of 1,000), in one evening, inside the
  16.2M-a-day quota of the US profile. The figure of "about two days" in
  earlier plans had never been measured. Titan ran on demand from the Mac at
  50 requests a minute, about 14 hours: `CreateModelInvocationJob` returned
  `ValidationException: Your account is not authorized to perform this
  action` from the script and the console alike, a lock on the account, not
  on IAM.
- **The golden set, without rerank** (Cohere vector, step E, mean of three
  runs): evidence hit 0.825 on the 10-K turns (ADR 0015).

## Alternatives considered

- **Decide D4 or D6 on the labelled-only measure,** which would have kept
  Cohere and vector only. Choosing a measure after seeing the numbers changes
  the rule. The app keeps Cohere for week 4 through the cut order instead,
  and says so.
- **Switch the app to Titan hybrid in week 4.** It needs a new index, an FTS5
  index in the image and a fresh week-2 milestone, all on the critical path
  (golden set, runner, baseline, gate), for a gain WANDS cannot show on the
  10-K.
- **Keep Cohere because it is simpler.** Not a reason the rules contain.
- **Search through S3 Vectors in the benchmark.** An approximate index adds
  noise to a comparison of models; the app does not search products.
- **Batch inference for Titan.** Blocked for the account; a support case for
  quota had been refused on 2026-11-16.

## Consequences

- **The app runs a configuration the rules did not pick.** It is
  documented as a deferral, with a gate and a week; until then week 4's
  numbers describe Cohere vector without rerank.
- **WANDS stands in for the 10-K.** It measures product search; the rare
  terms of a filing (GMROI, KVI), where BM25 was expected to help, are not in
  it.
- **Rerank was measured on Cohere hybrid only.** It ran before Titan
  finished. "The best hybrid plus rerank" is now Titan hybrid, not measured.
- **The labelled-only upper bound for rerank reaches +2.42.** If most of the
  unlabelled products rerank brings up are relevant, rerank could pass the
  bar; the labels cannot tell.
- **ADR 0008 and ADR 0009 change with this record:** FTS5 is built for the
  benchmark but not in the app; rerank is off in the app, and the fallback
  path stays in the code.
- **The 1,200-character cut keeps every product under the roughly 500-token
  limit of Rerank 3.5**, so the benchmark can rerank again without a new
  text.

## Revisit when

- Week 5: the Titan index of the 10-K, the week-2 milestone and the golden
  set's 10-K questions, before and after.
- The golden set shows 10-K misses on rare terms that dense retrieval drops:
  D6 again, on the 10-K.
- Rerank is measured on Titan hybrid, or on the golden set's 10-K questions
  (MRR with and without, and which passages leave the top 8).
- The app starts to search products: then WANDS measures the app directly,
  and an approximate index has to be measured too.
- AWS opens batch inference for the account.
