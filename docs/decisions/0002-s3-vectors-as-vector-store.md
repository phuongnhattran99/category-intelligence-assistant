# 0002. Amazon S3 Vectors as the vector store, not OpenSearch

- Status: Accepted
- Date: 2026-10-17; reasoning re-weighted 2026-11-11

## Context

`search_documents` needs a vector index over narrative text: 10-K sections now,
policy documents later. OpenSearch Serverless offers hybrid search and
reranking built in.

## Decision

Amazon S3 Vectors, declared in Terraform (`infra/vectors.tf`): one vector
bucket and the index `filings-v1` (float32, 1536 dimensions, cosine distance).
`chunk_text` and `source_url` are non-filterable metadata; `doc_id`, `doc_type`,
`fiscal_year`, `item`, `section` and `is_synthetic` are filterable.

The argument that carries this decision is architectural, not cost. In this
agent, exact-match questions (a product, a figure, a date range) never reach
vector search: sales and prices go to Athena through parameterised SQL
(ADR 0010). Vector search serves only prose, which is where dense retrieval is
strongest. The lexical half of hybrid search is built in the application
(ADR 0008), and reranking is a separate stage (ADR 0009).

## Alternatives considered

- **OpenSearch Serverless, classic collections.** $175-350/month, for a corpus
  three orders of magnitude below where that pays.
- **OpenSearch Serverless, next-generation collections.** No minimum capacity,
  and capacity scales to zero when idle (found 2026-11-11), so the cost case
  against it is weak. Rejected on the architectural argument, which a price
  change cannot undo.

## Consequences

- No hybrid search from the infrastructure. SQLite FTS5 and reciprocal rank
  fusion in the application cover it (ADR 0008).
- S3 Vectors stores float32 only, so Cohere's int8 and binary embeddings save
  nothing here.
- At this scale, vector dimension is a quality and latency lever, not a cost
  lever. Storing the full WANDS corpus (~64,500 vectors) costs about
  $0.03/month at 1536 dimensions and $0.01 at 256 (price list read
  2026-11-14). Dimensions are fixed at 1536.
- Measured: the 217 chunks of the FY2025 10-K are loaded, and a vector queried
  against itself returns distance 0.000012. All 10 week-2 milestone questions
  have their answer in the top 8 after reranking.
- Loading is idempotent (PutVectors overwrites by key), in batches of 50
  vectors (`ingest/load_vectors.py`).

## Revisit when

The corpus passes about a million chunks; queries need multi-condition filters
or aggregation inside the index; or evaluation shows built-in hybrid search
beating FTS5 plus fusion.
