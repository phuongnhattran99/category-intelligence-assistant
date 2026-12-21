# 0013. Plan in one call, run the queries in parallel, then stream the answer

- Status: Accepted. Settled by spikes on 2026-11-16 and 2026-11-17; the
  milestone passed on 2026-11-18, on a Mac and on Lambda. Contract v6.3 since
  2026-11-20 (10-K searches, GMROI, period conventions); the planner stays on
  `gpt-oss-120b` after spike v7 (2026-11-24)
- Date: 2026-11-17

## Context

Week 3 brings the first real tool, `query_sales` on Athena (ADR 0010), and the
first real model, `openai.gpt-oss-120b-1:0` on Bedrock in us-west-2
(ADR 0001). An agent turn can take one of two shapes:

- a ReAct loop: the model calls tools inside its own stream and loops until it
  answers;
- plan, run, answer: one call chooses the data, code fetches it, and a second
  call writes the answer.

Two facts weighed on the choice before anything was measured:

- A third-party report from us-east-1 said ConverseStream returned broken tool
  input for this model. Avoiding that bug was the first reason given for the
  second shape.
- The numeric gate (ADR 0005) stands between generation and the user. An
  answer reaches the user only once it is complete and checked, so streaming a
  tool call early gains nothing.

## Decision

Every turn in scope runs `plan_tools → execute_tools → generate → validate`
(`app/agent/graph.py`).

- **Plan.** One non-streaming Converse call offers the model one tool,
  `submit_plan` (`app/agent/plan.py`). Since contract v6.3 (2026-11-20) its
  input holds up to four `query_sales` queries and up to two
  `document_searches` of the 10-K, at least one of the two not empty. Each
  query names an analysis (`category_summary`, `inventory_health`, `gmroi`),
  one to five categories as the user says them, a period, and a comparison
  (`none`, `previous_period`, `same_period_last_year`). The planner sees the
  last six messages and runs with `reasoning_effort=low`.
  - The system prompt adds a 10-K note (figures Wayfair reports come only
    from the 10-K; a question about the company needs no category or
    period), a GMROI note, and period conventions: the sales data covers
    2024-01-01 to 2025-12-31, and relative periods are read against that end.
  - Code keeps the first two distinct searches: Converse does not enforce
    `maxItems`.
  - It may ask a question back instead. That question passes the numeric
    gate, grounded on the user's own question, or is replaced by a fixed one.
    A reply with neither a plan nor a question mark is not a question: the
    planner is called once more with a repair note, and a second such reply
    ends the turn with a fixed message. Text the model wrote in place of a
    plan never reaches the user.
- **Carry.** On a follow-up turn, code adds the queries the model asked for in
  the previous planned turn, and the system prompt lists them as running again
  automatically. Queries cross turns; figures do not (ADR 0014).
- **Run.** One Athena query per query and category, all in parallel, with
  result reuse keyed on parameter values (ADR 0010).
- **Answer.** ConverseStream with text only: the prompt names no tool and the
  messages hold no `toolUse` block. `reasoning_effort=low`. The gate checks
  for an empty answer before it checks numbers, because an empty answer has no
  numbers and would pass. An empty answer is regenerated once, then replaced by
  a fixed one.
- **Tests pin the measured contract byte for byte**: the tool schema sent, the
  system prompt and the carry sentence. Changing a word of any of them means
  running `scripts/spike_planner.py` again.
- **Planning is its own protocol**, `Planner` (`app/llm/provider.py`). A
  provider that cannot plan does not implement it; `openai_compat` does not.

## Evidence

Runs went from a Mac in Vietnam to us-west-2 unless marked otherwise. Each
decision rule was written before its run, and `decide()` in
`scripts/spike_planner.py` applies it under test.

1. **The stream bug did not reproduce** (2026-11-16,
   `scripts/spike_bedrock_tools.py`). Tool input was valid JSON matching the
   schema in 10 of 10 calls on both Converse and ConverseStream. In a second
   run of 80 calls, every response held exactly one tool call. So the reason
   "avoid broken streamed tool input" no longer holds. That is not evidence
   that the bug is fixed everywhere.
2. **The first scorer checked half a plan** (re-scored 2026-11-17). It checked
   the category and the Q4 2025 period, not whether the plan also fetched Q4
   2024 for "compared with Q4 2024". Scored against what the question needs,
   18 of 80 plans were enough: Converse 8 of 40, ConverseStream 10 of 40. A
   proposal of 2026-11-16 to plan through ConverseStream rested on the old
   scorer (6 of 50 wrong against 0 of 50), and was withdrawn.
3. **Spike v4 compared two plan contracts** (2026-11-17, 160 calls, no
   errors). In contract A the tool is `query_sales` itself; in contract B it is
   `submit_plan`, carrying a list. The questions were the three milestone turns
   with their history, plus turn 3 sent alone as a negative control (nc). There
   were 10 runs per cell, and a cell passes at 9 or more of 10 on every
   question.

   | Cell | q1 | q2 | q3 | nc | Median, q1-q3 |
   |---|---|---|---|---|---|
   | A, low | 9 | 10 | 0 | 10 | 1.54 s |
   | A, default | 10 | 9 | 0 | 10 | 2.74 s |
   | B, low | 10 | 10 | 0 | 10 | 1.50 s |
   | B, default | 10 | 10 | 1 | 10 | 3.31 s |

   No cell passed. In 38 of the 40 plans for q3, Sofas was missing. The model
   asked for Area Rugs and treated the Sofas figures in its previous answer as
   still usable, although the prompt said they were not. Contract A returned
   exactly one `toolUse` per response, 140 of 140 across both days, while B
   carried two or more queries in 18 of 60 plans. A list inside one call is the
   only shape that carried a multi-query plan.
4. **Spike v5 carried the previous turn's queries in code** (2026-11-17, 160
   calls, no errors). It used contract B only, in two modes. In *merge*, code
   adds the queries and the prompt is unchanged. *Show* does the same, and the
   system prompt also lists the carried queries.

   | Cell | q1 | q2 | q3 | nc | Median, q1-q3 |
   |---|---|---|---|---|---|
   | merge, low | 10 | 10 | 10 | 10 | 2.02 s |
   | merge, default | 10 | 10 | 8 | 10 | 2.97 s |
   | **show, low** | 10 | 10 | 10 | 10 | **1.54 s** |
   | show, default | 10 | 10 | 10 | 10 | 2.62 s |

   The rule chose show with `low` effort (p90 2.15 s, max 2.38 s). In none of
   the 40 plans did the model add Sofas itself. Carrying the query in code is
   what fixed q3, not the prompt. In show mode the model repeated no carried
   query (0 of 20).
5. **The milestone, end to end** (2026-11-18). On the Mac, all 5 conditions
   held. On the private Lambda function, under the application role
   (ADR 0003), it passed too: four turns for $0.00147. Times in seconds at a
   client in Vietnam:

   | Turn | Before graph | Planner | Athena | Generation | To `answer` |
   |---|---|---|---|---|---|
   | 1 | 0.08 | 1.53 | 1.59 | 0.82 | 4.26 |
   | 2 | 0.02 | 1.84 | 1.69 | 3.93 | 7.71 |
   | 3 | 0.02 | 1.60 | 1.64 | 1.73 | 5.21 |

   The `plan` event arrived after 1.8-2.1 s.
6. **Spike v6, the contract with 10-K searches and GMROI** (2026-11-20, four
   versions, 240 calls each, rules written and committed before each run).
   v6 stopped: the model wrote three or four searches although the schema
   allows two, and planned sales queries for company-level questions. v6.1
   fixed both, then stopped at 8 of 10 on the tariffs question: the model
   answered it itself, once with an invented table of "what the 10-K says".
   v6.2 caught that in code (the repair call above) and stopped again at 8 of
   10, on two questions back. v6.3 added one sentence ("a question about
   Wayfair as a company needs no category or period") and passed 120 of 120.
   The period conventions are what made relative periods work: without them,
   6 of 30 ("last quarter" was read as Q3 2026); with them, 30 of 30.
7. **The golden set** (ADR 0015; step E, image `6c958c2`, mean of three
   runs of 123 conversations): behaviour 0.986, safety 1.000, traceability
   0.995. The `plan` event at p95 3.07 s; the planner call alone 2.81 s.
8. **Spike v7, `gpt-oss-20b` as the planner** (2026-11-24, 240 calls, the
   rule committed before the run). It missed the 9/10 bar on three questions
   (3 of 10 on the mixed question, where it dropped the sales query) and was
   slower, not faster: p95 2.36 s against 2.10 s for `gpt-oss-120b` in the
   same run, though it wrote fewer tokens. The planner stays on
   `gpt-oss-120b`.

## Alternatives considered

- **ReAct loop.** The number of model calls per turn has no ceiling, tool
  calls are streamed, and testing each step means simulating the stream. The
  gate would still hold the answer back until it is complete.
- **Contract A, the query tool itself.** It returns one `toolUse` per
  response, so it cannot plan queries in parallel. It also read "that" in q3 as
  revenue in 10 of 20 plans.
- **A tool loop of at most three rounds** was listed before v4 as the next
  candidate. It was not run. In v4 the model did not ask for data it believed
  it already had, and another round would not change that belief.
- **An explicit comparison period instead of `compare_to`**, the other listed
  candidate. q1 and q2 already passed, so it did not address the failure.
- **Letting the previous turn's gated figures into the grounding set.** It was
  not needed once v5 passed. Those figures would also carry no citation from
  the turn that states them.

## Consequences

- **Model calls per turn are fixed**: two, or three with one regeneration,
  and none for a refusal. A milestone turn cost $0.0003-0.0005.
- **No chaining within a turn.** A query cannot use another query's result.
- **The plan carries `query_sales` with three analyses and up to two 10-K
  searches** (contract v6.3). Adding a price tool, a market-trend tool or a
  fourth analysis changes the schema of `submit_plan`, which is the contract
  measured above. Each such change needs its own spike, with its decision
  rule written first. Searches are not carried to the next turn.
- **A follow-up re-runs the previous turn's queries.** They run in parallel,
  and Athena reuse makes them nearly free (0 MB scanned). A turn that changes
  topic still pulls them in: the answer may hold figures nobody asked for, but
  none without a source.
- **In this shape, a gated answer cannot arrive within 2.5 s.** On Lambda the
  planner and Athena take about 3.2 s before any text is generated. Over the
  golden set even the `plan` event misses 2.5 s at p95 (3.07 s), and three
  ways to bring it down were measured and dropped (ADR 0015). Week 4 holds
  plan p95 to its baseline and keeps 2.5 s as a target for week 5; the
  candidate there is still streaming each sentence once it passes the gate.
- **The answer step sees the current question and this turn's tool results,
  not the history.** Turn 3 ("How does that compare with Area Rugs?") listed
  Area Rugs and did not compare it with Sofas, although the Sofas figures were
  in its results. The candidate fix is to give the generation prompt the
  previous questions, not the previous answers. The week-4 evaluation measures
  it over many runs; it is not tuned on one sample. It is a known gap of the
  golden set (E01), not yet fixed.
- **The tool computes no change when `compare_to` is `none`.** On Lambda,
  turn 2 planned two `none` queries instead of one comparison. Both plans
  passed the scorer.
- **The sample is small.** With 10 runs per cell, no failure in 30 turns of
  the chosen cell is still compatible with a true failure rate of up to about
  10% (95% upper bound). The prompt was tuned on the three milestone
  questions; the week-4 evaluation adds follow-ups it has not seen.

## Revisit when

- The week-4 evaluation measures new follow-ups, the turn-3 comparison or the
  time to first token.
- The model changes: spike v7 is the template, with the rule written first.
- The planner is asked to ask back for a missing period (F03, F04 of the
  golden set): a prompt change, so a spike.
- The schema or prompt of `submit_plan` changes, including to add a second
  tool.
- Multi-step questions fail because tools cannot be chained.
