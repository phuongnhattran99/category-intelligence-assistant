# 0014. Multi-turn state: what a turn resets, what it carries, and where it is kept

- Status: Accepted. Built 2026-11-17; the milestone passed across a server
  restart on 2026-11-18
- Date: 2026-11-17

## Context

A LangGraph checkpointer saves the state of a thread's last turn. That alone
does not make the graph a conversation. Two turns on one thread, run with the
week-2 graph and `InMemorySaver` on 2026-11-15, showed three holes:

| Measured | Result |
|---|---|
| `messages` after two turns | 0: nothing recorded the conversation |
| `regeneration_attempts` at the start of turn 2 | 1, carried over from turn 1, so turn 2 could not regenerate |
| The keyword classifier on three follow-ups: "How does that compare with Area Rugs?", "What about the same quarter last year?", "And for rugs?" | All three refused as out of scope |

The state also has to survive a restart and move between Lambda instances.
And a session needs a turn cap before the public URL can reach a paid model
(ADR 0011).

## Decision

- **Two nodes bracket every turn** (`app/agent/graph.py`):
  - `start_turn` resets the 17 per-turn fields and the turn's usage, and
    appends the question as a `HumanMessage`. When the graph runs its own
    tools, it also clears `tool_results`.
  - `finalize` appends the answer as an `AIMessage`, including refusals and
    questions back: after "Which category do you mean?", the reply "Area Rugs"
    means nothing without it.
  - On a planned turn, `finalize` also stores `last_plan`: the queries the
    model asked for itself, without the carried ones, so the carried set does
    not grow from turn to turn. A question back leaves `last_plan` unchanged.
  - `finalize` stores `last_intent` unless the turn was refused.
- **Only `messages`, `last_plan` and `last_intent` live across turns.** No
  figure does. An answer's grounding set is this turn's tool results only. The
  previous turn's queries run again instead (ADR 0013), so every figure is
  cited from the turn that states it.
- **The follow-up rule** decides intent in this order:
  1. Refusal patterns, a list of their own, checked first and on the current
     question alone (ADR 0004).
  2. The scope keywords.
  3. Neither matched: the question inherits the intent of the thread's last
     in-scope turn (`last_intent`), and the planner resolves "that" from the
     last six messages. A new thread has no `last_intent`, so the same
     question sent alone is refused.
- **Storage.** `STATE_BACKEND` is `memory` by default (CI and tests) or
  `dynamodb`, which uses `DynamoDBSaver` (ADR 0006). `/chat` runs with
  LangGraph's `durability="exit"`: the state is written once, as the turn ends,
  also when the turn fails.
- **Sessions** (`app/sessions.py`, table `ci-dev-sessions`). There is one item
  per thread, holding the turn count, tokens in and out, cost, and creation and
  expiry times. The expiry is a Number of epoch seconds and the table's TTL
  attribute. It slides to seven days after each turn.
  - The turn cap (10) is taken before the graph runs, with one conditional
    `UpdateItem`, so two instances cannot both take a thread's last turn. A
    turn that fails still counts, because it may already have cost money.
  - An expired item that TTL has not yet deleted counts as absent: a
    conditional `PutItem` starts the session over.
  - `ReturnValuesOnConditionCheckFailure=ALL_OLD` puts the old item in the
    error. The code learns whether the cap or the expiry refused the turn
    without a second read.
  - Usage is added with `ADD` only when the item exists. On a missing item,
    `ADD` would create one with no expiry, which TTL would never delete.
  - The role may call `UpdateItem` and `PutItem` on this table, and nothing
    else.

## Evidence

- **Writes per turn**, counted offline with a recording client on 2026-11-17
  (`tests/test_checkpointer.py`). LangGraph's default durability, `async`,
  wrote 96 DynamoDB items per turn: 9 checkpoints, 48 chunks and 39 write
  records. `exit` wrote 2.
- **Time per turn on the real table**, from the Mac
  (`scripts/check_state_store.py`, median of five): 8,777 ms with `async`,
  1,046 ms with `exit`. With `exit`, the writes land after the `answer` event.
  On the private Lambda function on 2026-11-18, reading the session and the
  checkpoint before the graph took 0.02-0.08 s, and writing the state about
  0.02 s.
- **The milestone across a restart** (Mac, 2026-11-18). The server was
  restarted between turns 2 and 3 and came back as a new instance. Turn 3
  still carried the Sofas query, so the context came from DynamoDB. Turn 3
  sent alone on a new thread was refused, and its plan held no Sofas.
- **`check_state_store.py` on the real tables** (2026-11-17): a fresh saver
  read a thread back and continued it; the turn cap held; an expired item
  started over; usage added up.
- **Tests:** 49 new ones, and 20 deliberate mutations, all caught. Among the
  mutations: keeping the regeneration count, no `AIMessage` after a refusal,
  `last_plan` including the carried queries, the follow-up rule checked before
  the refusal list, a refused turn writing `last_intent`, and restarting an
  expired session without a condition.

## Alternatives considered

- **Give the answer step the whole history.** That invites the model to
  restate figures from earlier answers, which this turn's results do not
  ground.
- **Let the previous turn's gated figures into the grounding set.** The set
  would grow with every turn, and derived values would match by accident more
  often. Carried queries made it unnecessary (ADR 0013).
- **LangGraph's default `async` durability.** It cost 96 writes and 8.8 s per
  turn from the Mac, and nothing reads a checkpoint in the middle of a turn.
- **A model that detects follow-ups.** The keyword rule is deterministic and
  free. The week-4 evaluation decides whether a model routes better
  (ADR 0004).
- **Read the session, then write it.** Two instances could both pass the
  check. One conditional update cannot.

## Consequences

- **An off-topic question can reach the planner.** If it has no keyword and
  the thread already has an in-scope turn, it costs a model call and gets a
  question back rather than a refusal. A test pins this behaviour.
- **`exit` writes nothing until the turn ends.** That is safe only while
  nothing needs a checkpoint in the middle of a turn: the graph has no
  interrupts and no human-in-the-loop step. A failed turn is still written
  (LangGraph 1.2.0: `_suppress_interrupt` calls `_put_checkpoint`).
- **The answer step does not see what "that" refers to.** It sees the current
  question and the results, so turn 3 did not compare Area Rugs with Sofas
  (ADR 0013).
- **The session counters are written but not yet read.** Tokens and cost per
  session feed the spend circuit breaker of week 5.
- **Seven days, for both kinds of state.** Checkpoints (`ttl`) and sessions
  (expiry) both expire seven days after the last turn. Deletion by TTL can lag
  by days, which the code tolerates.

## Revisit when

- An interrupt or a human-in-the-loop step is added: `exit` durability no
  longer fits.
- The week-4 evaluation measures follow-ups beyond the milestone and the
  classifier.
- The week-5 spend breaker starts reading the session counters.
