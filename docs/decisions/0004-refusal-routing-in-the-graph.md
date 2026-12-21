# 0004. Refuse forecasts, verdicts and out-of-scope questions in the graph, before any model call

- Status: Accepted. Refusal patterns have their own list since 2026-11-17;
  the classifier that feeds it is still known to be weak
- Date: 2026-11-11

## Context

Category managers will ask for things this system must not provide: forecasts
("what will revenue be next quarter?"), verdicts ("should we delist this
SKU?"), and answers about data it does not hold. An instruction in the system
prompt can be argued around, cannot be tested as a property, and costs a model
call per refusal.

## Decision

`classify_intent` is the first node of the LangGraph state machine
(`app/agent/graph.py`) that decides anything. Only `start_turn` runs before
it, and that node resets the turn and calls nothing (ADR 0014). Three intents
(forecast, decision and out of scope) route straight to `finalize` with a fixed
refusal message, which `finalize` records in the conversation. The nodes that
plan, call tools, generate and validate never run, so the LLM provider is
never called. Tests assert exactly that: `provider.calls == []`.

## Evidence

On AWS, 2026-11-14, the difference is visible on the wire:

| | In-scope question | "Forecast revenue next quarter" |
|---|---|---|
| Nodes emitted | classify, plan, execute, generate, validate | classify only |
| SSE lines | 16 | 8 |
| Time at the server | 59.58 ms | 12.35 ms |

With the real model on the private Lambda function (2026-11-18), the
milestone's negative control was refused in 0.23 s at the client, with no
model call. The control is a follow-up sent alone on a new thread.

## Alternatives considered

- **Ask the model to refuse.** It depends on prompt adherence, it is open to
  prompt injection, and every refusal costs a model call.
- **A model-based classifier now.** Keyword routing is deterministic, free and
  testable. A model replaces it only once the evaluation harness shows that the
  model routes better.

## Consequences

- Refusal is cheap, deterministic and immune to prompt injection, for every
  question the classifier catches.
- **The guarantee is only as good as the classifier.** The keyword patterns
  miss 4 of 7 adversarial phrasings, for example "Will we need more stock next
  month?" (routed to inventory) and "Which SKU would you cut?" (routed to
  assortment). All four are `xfail` in `tests/test_regressions_week1.py`, so
  the suite reports the gap instead of hiding it.
- **Refusal wins by structure since 2026-11-17.** The refusal patterns are a
  list of their own, checked first and on the current question alone. The
  scope patterns and the follow-up rule (ADR 0014) come after. Before that,
  refusal won only because its patterns came first in `_INTENT_PATTERNS`,
  where the first match decided.
- Stems that ended in `\b` never matched an inflected word. `declin\b` missed
  "declined", so "Sofas declined in Q4" was routed out of scope (measured
  2026-11-16). The stems are now open: `declin\w*`, `delist\w*`, `skus?`.
- The follow-up rule has a cost. A question with no keyword, in a thread that
  already has an in-scope turn, reaches the planner even when it is off topic,
  and gets a question back instead of a refusal (ADR 0014).

## Revisit when

Week-4 evaluation measures routing accuracy on the red-team set. Switch to a
model-based classifier only if it wins there.
