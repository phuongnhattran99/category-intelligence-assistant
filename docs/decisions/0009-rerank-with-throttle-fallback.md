# 0009. Keep Bedrock Rerank, with a fallback to the unreranked order when throttled

- Status: Accepted 2026-11-14; reversed for the app on 2026-11-19 by the
  week-4 benchmark (ADR 0016). `search_documents` runs with rerank off; the
  fallback path and the `use_rerank` switch stay in the code
- Date: 2026-11-14

## Context

Cohere Rerank 3.5 runs in-region in us-west-2. Measured on this account:

- **3 requests per minute, for the whole account** (the AWS default is 250).
- The Rerank API (`bedrock-agent-runtime`) has its own quota of 10 per second,
  but the model's quota applies on top of it. Four calls in a row with SDK
  retries off: the fourth was throttled after 2.7 s. An earlier conclusion that
  the Rerank API escapes the model quota was read from the quota's name, and
  this test showed it was wrong.
- At $2.00 per 1,000 queries (up to 100 documents each), a rerank costs
  $0.0020 per request. That is more than generating the answer with
  `gpt-oss-120b`, at about $0.0015.

## Decision

- Rerank the top 50 candidates down to 8, with SDK retries off and a 5-second
  timeout (`app/retrieval/search.py`).
- **If rerank is throttled, times out or fails, retrieval does not fail.** It
  keeps the dense order (the fused order once the lexical branch exists) and
  writes `rerank: skipped` and the reason into the trace.
- Retrieval returns all 50 candidates in distance order next to the final 8,
  so one search measures both orders without spending a second rerank call.
- A support case asking for 60 per minute was filed on 2026-11-14 and
  refused on 2026-11-16.

## Evidence

Week-2 milestone, 10 company-level questions on the FY2025 10-K, both orders
from the same searches:

| | Distance order | After rerank |
|---|---|---|
| Answer in top 8 | 9/10 | 10/10 |
| Answer ranked first | 3/10 | 6/10 |
| MRR | 0.545 | 0.767 |

One question was rescued only by rerank. Ten questions, written by the person
who built the system, are a signal, not a verdict.

**Week 4, on WANDS** (2026-11-19, 479 queries, rule written first: keep rerank
only for a gain of at least 2.0 points of NDCG@10). Cohere hybrid with rerank
against Cohere hybrid, on the same 50 candidates: −0.60 points [−2.02;
+0.79]. On labelled products only, an upper bound, +1.56 [+0.72; +2.42].
Both sit under the bar, so rerank left the app (ADR 0016). Rerank was not
measured on Titan hybrid, which finished later.

## Alternatives considered

- **A self-hosted cross-encoder in Lambda:** a heavier image, longer cold
  starts and CPU inference, for quality nobody has measured.
- **Drop rerank:** under constant throttling the fallback already is that.
- **Rotate across Regions to add up quotas:** this evades a quota and adds
  latency. ca-central-1 was also cut to 3 per minute once the account was
  verified there.

## Consequences

- Under load, answer quality depends on load: the fourth question in a minute
  gets the unreranked order. The trace says so, so nothing is hidden.
- The fallback doubles as the "no rerank" arm of the evaluation.
- Rerank is the largest per-request cost, which raises the bar it must clear.

- Since 2026-11-20 the app does not call rerank, so none of the above applies
  to a live request; the golden set's 10-K questions are measured without it
  (evidence hit 0.825 on step E, ADR 0015).

## Revisit when

- Rerank is measured on Titan hybrid, or on the golden set's 10-K questions:
  MRR with and without, and which passages leave the top 8 (ADR 0016).
- The account's rerank quota rises above 3 a minute.
