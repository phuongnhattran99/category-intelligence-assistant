# 0001. Choose the Region by model catalogue, and keep the Bedrock Region separate

- Status: Accepted
- Date: 2026-11-11 (the two-variable split dates from 2026-10-17)

## Context

The project started in ap-southeast-1 (Singapore), the Region closest to where
it is built. Three times, a model the design needed was missing there:

| Date | Missing in Singapore | Workaround |
|---|---|---|
| 2026-10-17 | Titan Text Embeddings | Use Cohere Embed instead |
| 2026-10-17 | Bedrock Rerank | Call another Region, self-host, or drop rerank |
| 2026-11-11 | `gpt-oss` | None: it has no cross-Region inference profile, so it can only be called where it is hosted |

Two more lessons came out of the same weeks:

- **Bedrock quotas are per Region.** A tokens-per-day quota of 0 looked like an
  account problem and cost two weeks of support correspondence. The same
  quota was non-zero in us-west-2 from the first call.
- **A limit has a scope** (account, Region, model, or API) and the scope decides
  the remedy. GPT 5.4+ returns `AccessDeniedException` in every Region: that is
  an entitlement, and no Region change fixes it.

## Decision

- **us-west-2 for both the infrastructure and the models.** It has `gpt-oss`
  in-region, Cohere Embed v4 and Rerank 3.5, and the Titan family.
- **Two settings, `aws_region` and `bedrock_region`**, even while they hold the
  same value. A model gap is then one changed default, not a redesign: the move
  to us-west-2 changed two lines.
- **No third setting for a component not yet decided.** A `rerank_region`
  variable was proposed on 2026-10-17 and rejected: adding it later costs one
  line. Moving to us-west-2 would have made it dead code.
- **Before opening a support case about a service limit, make the same call in
  at least two Regions.**

## Alternatives considered

- **Stay in Singapore and patch each gap.** Three patches for one cause, and the
  third had no patch.
- **ap-southeast-2 (Sydney).** It hosts `gpt-oss` in-region, but its catalogue is
  narrower than Oregon's.
- **Choose by latency.** Latency is easy to measure, so it is easy to over-weight.
  The catalogue gaps cost more time than the extra round trip ever will.

## Consequences

- About 150 ms more round trip from Vietnam (estimate). The measured transport
  floor on a warm function is about 0.6-0.7 s: TLS, the Vietnam-Oregon leg, Lambda and the
  web adapter. That leaves about 1.7 s of the 2.5 s time-to-first-token budget for the model.
- US retailer data, hosted in a US Region.
- "In-region" is not universal. Cohere Embed v4 in us-west-2 is callable only
  through the `us.` cross-Region inference profile, which routes within
  us-east-1, us-east-2 and us-west-2. The model id is a setting
  (`embed_model_id`), not a constant.
- The account's quotas in us-west-2 are 1-4% of the AWS defaults (Rerank 3
  requests/min, Embed v4 20 requests/min). Another Region did not help:
  ca-central-1 showed the defaults before account verification and the same
  reductions after it.

## Revisit when

Measured round trip from Vietnam to the origin exceeds 400 ms, or a data
residency requirement points elsewhere.
