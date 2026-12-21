# Architecture decision records

Each file records one decision: the context, what was chosen, what was
rejected and why, what it costs, and when to look at it again. Where a decision
was settled by measurement, the numbers are in the record.

The last column says whether the frozen release that runs the demo
(`frozen-a10`) uses the decision, checked against its code. The records
themselves are left as they were written.

| # | Decision | Status | In `frozen-a10` |
|---|---|---|---|
| [0001](0001-region-follows-model-catalogue.md) | Choose the Region by model catalogue; keep the Bedrock Region separate | Accepted | Used: infrastructure and Bedrock both in us-west-2 |
| [0002](0002-s3-vectors-as-vector-store.md) | Amazon S3 Vectors as the vector store, not OpenSearch | Accepted | Used: the 10-K passages are in S3 Vectors |
| [0003](0003-lambda-web-adapter-function-url.md) | Lambda with the Lambda Web Adapter and a Function URL, chosen by measuring streaming | Accepted | Used: CloudFront calls the Function URL. Cold start is not addressed: no SnapStart or provisioned concurrency |
| [0004](0004-refusal-routing-in-the-graph.md) | Refuse forecasts and verdicts in the graph, before any model call | Accepted; later strengthened by a model-based intent check | Used, with a model-based intent check beside the planner on the first turn |
| [0005](0005-numeric-traceability-gate.md) | Every number in an answer must trace to a tool result | Accepted | Used |
| [0006](0006-aws-dynamodb-checkpointer.md) | AWS's `DynamoDBSaver` for checkpoints, not a hand-written one | Accepted; wired 2026-11-17 | Used: DynamoDB checkpoints; a 24-hour TTL on the demo function |
| [0007](0007-wands-catalog-instead-of-best-buy.md) | The WANDS (Wayfair) catalog instead of the Best Buy API | Accepted | Used |
| [0008](0008-sqlite-fts5-lexical-retrieval.md) | SQLite FTS5 in the image for lexical retrieval | Accepted for the benchmark only (see 0016) | Not used: built for the WANDS benchmark only (ADR 0016) |
| [0009](0009-rerank-with-throttle-fallback.md) | Bedrock Rerank with a fallback when throttled | Accepted; rerank later turned off (see 0016) | Not used: the 10-K search runs with rerank off (ADR 0016) |
| [0010](0010-parameterised-sql-only.md) | No model-written SQL; reviewed templates with parameters | Accepted; built 2026-11-17 | Used |
| [0011](0011-fake-llm-provider-by-default.md) | A fake LLM provider by default; CI and the public URL cost nothing | Accepted | Partly: the default in code and in CI; the demo function runs Bedrock under a daily cost cap |
| [0012](0012-synthetic-sales-calibrated-to-10k.md) | Simulated transactions on the real catalog, calibrated to the 10-K | Accepted | Used |
| [0013](0013-plan-then-parallel-queries-then-stream.md) | Plan in one tool call, run the queries in parallel, then stream the answer | Accepted; contract v6.3 since 2026-11-20 | Used: contract v6.3 |
| [0014](0014-multi-turn-state.md) | Multi-turn state: reset each turn, carry queries but not figures, write once per turn | Accepted | Used |
| [0015](0015-eval-on-the-deployed-function-gate-on-the-results-file.md) | Evaluate the deployed function, commit the results, gate CI on the file | Accepted | Used in the private repository; the public copy has no eval-gate job. The plan p95 target of 2.5 s was not met at the freeze (2.98 s); the gate checks latency against the same-session control, not this absolute target |
| [0016](0016-wands-benchmark-embedding-hybrid-rerank.md) | Embedding model, hybrid and rerank chosen on WANDS by rules written first | Accepted | Used: Cohere Embed v4, vector only, no rerank; Titan hybrid was not adopted |
| [0017](0017-app-level-guardrails-for-v1.md) | App-level guardrails for v1; Amazon Bedrock Guardrails measured offline and not enabled | Accepted | Used: application-level guardrails only |

Format: Status, Date, Context, Decision, Evidence where a measurement decided
it, Alternatives considered, Consequences, Revisit when. A superseded record
stays in place and is marked as such, with a link to the record that replaces
it.
