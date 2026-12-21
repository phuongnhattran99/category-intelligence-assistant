# 0005. Every number in an answer must trace to a tool result

- Status: Accepted
- Date: 2026-11-11

## Context

The product's promise is that numbers come from data and the model only
interprets them. Models produce plausible numbers, and a citation does not
stop a fabricated figure from sitting next to a real source.

## Decision

A `validate` node runs **after** `generate` and **before** anything reaches the
user (`app/agent/validators.py`):

1. Extract every number in the draft: money, percentages, magnitudes
   (`$1,234`, `8.2%`, `1.2M`).
2. Check each against the values the tools returned, plus derived values: the
   difference and percent change between pairs.
3. If any number is ungrounded, regenerate **once** and name the numbers that
   failed. If they still fail, delete the sentences that contain them. If
   nothing remains, say that plainly instead of returning an empty answer.

Supporting rules:

- **Percentages scale one way only.** "8.2%" is grounded by 8.2 or 0.082, never
  by 820. Allowing the other direction would let any percentage borrow an
  unrelated large value.
- **The graph routes on an explicit completion flag,** not on whether the
  answer is empty. A legitimately empty answer would otherwise loop until the
  recursion limit.
- **`traceability_rate` is reported per request and gates releases** in the
  evaluation harness. 0 checked out of 0 counts as 1.0, so it must be read with
  the number of values checked.
- The validator is pure Python with no model call, so it runs on every request.

## Evidence

On 2026-11-11, adversarial tests found four ways the validator passed claims
it should have caught, while all 69 existing tests were green:

- Every "number followed by a word" fell out of the grounding set.
- "5 min" was read as 5 million.
- Any percentage under 5% was grounded by a near-zero value, and so was
  "0.03%" after the first fix.

All four are fixed and pinned by `tests/test_regressions_week1.py`. A broken
check is worse than no check, because it still reports green.

## Alternatives considered

- **Citations only.** They show where a number could have come from, not that
  it did.
- **An LLM judge on every answer.** It costs money and adds latency on every
  request, and its verdict is itself unverifiable.

## Consequences

- An answer can lose sentences. That is the intended trade: a shorter answer
  over an unsupported one.
- Regeneration costs one more model call on the requests that fail.
- The derived-value search is quadratic in the number of grounded values and
  is capped.

## Revisit when

Week-4 evaluation shows sentence deletion removing correct content, or the
answer formats in use need derived values beyond pairwise differences.
