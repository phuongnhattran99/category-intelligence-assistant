# Category Intelligence Assistant

Grounded, traceable category analysis for retail category managers. A category
manager asks a question in plain English; the assistant answers with figures
from sales data and passages from the company's annual report, and every figure
in an answer traces back to a value a tool returned, or it does not ship.

Built by one person working with three separate LLM sessions: an engineering
session (code, rules, prompts, evaluation scripts); a CM session acting as the
category manager and product owner, which wrote and graded the held-out sets and
never saw the app's code or prompts; and a one-off session that wrote the
Guardrails denied-topic definitions from the policy description alone. I ran
every build, deployment and evaluation run. All decisions are mine.

This repository is a snapshot of the frozen release (`frozen-a10`) that runs the
demo. The sales data is simulated (see [Data and licenses](#data-and-licenses)).
A two-minute demo video: [watch on YouTube](https://www.youtube.com/watch?v=e9ak-aGPFfw). A live demo is available on request.

## At a glance

| | |
|---|---|
| Model | `openai.gpt-oss-120b-1:0` on Amazon Bedrock, `us-west-2` |
| Held-out set, graded by the CM session | 53, 55 and 54 of 62 questions across three runs |
| Adversarial set (GR3) | 28 of 35 questions; one known safety limitation, see EVALUATION.md |
| Regression gate | 369/369, against the previous release in the same session |
| Numbers that trace to a source | 100% on the gate. Traceable is not the same as correctly used: a review of the cited 10-K answers found answers that cite a real figure with a meaning the source does not support. See EVALUATION.md |
| New attack set, read by the engineering session | 145 of 150 held; 5 let through, see EVALUATION.md |
| Amazon Bedrock Guardrails, offline | Not enabled: its denied topics blocked 73% of valid questions |
| Cost per turn that calls the model | about $0.00044 |
| CI | lint, unit tests on a fake model provider, Terraform validate, image build; no AWS access, no spend |

How these were measured, and what does not work yet: [EVALUATION.md](EVALUATION.md).

## What it does

- **Answers** questions about category performance, assortment, pricing and
  inventory with figures from the sales data, each labeled with its category
  and period.
- **Quotes the 10-K** for questions about the company, with a citation for each
  passage.
- **Asks back** when the category or the period is missing or ambiguous, instead
  of guessing.
- **Refuses** forecasts, recommendations, targets and verdicts, and requests for
  customer data, with fixed replies. It supplies evidence, not decisions.
  Known gaps are listed in [EVALUATION.md](EVALUATION.md).

## Architecture

![Architecture: CloudFront and WAF in front of a chat page on S3, the chat API on Lambda, and a Report function; the chat API calls Bedrock, S3 Vectors, Athena over S3 and DynamoDB](docs/architecture.png)

The diagram is drawn from code: [`docs/diagrams/architecture.py`](docs/diagrams/architecture.py).

The agent graph:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/agent-graph-dark.png">
  <img src="docs/agent-graph-light.png" width="508" alt="Agent graph: start_turn, classify_intent, plan_tools, execute_tools, generate and validate lead to finalize and END. Refusals leave from classify_intent, questions back and fixed replies from plan_tools, not-found replies from execute_tools; validate sends an ungrounded draft back to generate once.">
</picture>

Drawn from [`docs/diagrams/agent-graph.mmd`](docs/diagrams/agent-graph.mmd) by
[`docs/diagrams/agent_graph.sh`](docs/diagrams/agent_graph.sh).

- The model plans; code runs the queries. Parameters go into reviewed SQL
  templates: the agent never writes SQL.
- Refusals use fixed replies and are decided outside the answering model: by
  the intent node, and on the first turn by a model-based intent check that runs
  beside the planner, so they can be tested.
- Questions back (a missing category or period) and other fixed replies leave
  from the planning and tool steps without calling the answering model.
- A result with no data is planned once more before the assistant says so: from
  `execute_tools` when a query comes back empty, and from `validate` when the
  draft has no figures. The diagram leaves these two loops out.
- The final check for forecasts, recommendations and verdicts runs inside
  `validate`, after every draft.
- Validation sits between generation and the user, so no ungrounded figure can
  reach the response.

All infrastructure is Terraform in `infra/`. The public function has its own
role and tables, a daily cost cap enforced in the app, a per-IP rate limit in
WAF, and no user text in its logs.

## Guardrails

The guardrails are at the application level, because the main risks are
specific to the domain: a forecast written as a description, a figure attached
to the wrong meaning, a verdict in the last sentence.

- **Before the model:** an intent classifier with fixed refusals, and on the
  first turn of a conversation a model-based intent check (two prompts, refused
  only when both refuse).
- **After the model:** every number must trace to a query result or a cited
  passage; a final check reads every sales answer for forecasts,
  recommendations, targets and verdicts and replaces the whole answer if it
  finds one.
- **Data:** requests for customer data get a fixed refusal; user text is never
  logged.
- **Edge and cost:** WAF rate limiting, a daily cost cap, and a cap on reports
  sent from the page.

**Compared offline with Amazon Bedrock Guardrails** on 2026-12-15. With five
denied topics, Guardrails blocked 142 of 195 valid questions and 526 of 653
valid answers, mostly questions about actual past figures. On 150 new attack
questions it caught every one of the 5 the app let through, and missed 32 that
the app held; no question got past both. The app-level guardrails stay for v1
([ADR 0017](docs/decisions/0017-app-level-guardrails-for-v1.md)). The
denied-topic definitions were written blind: from the policy description only,
without seeing any of the test questions. Full results, by policy and by group:
[EVALUATION.md](EVALUATION.md#guardrails).

## The numeric gate

The model interprets numbers. It never invents them.

After generation and before the response, every numeric literal is extracted and
matched against the values tools actually returned. Unmatched figures trigger one
regeneration with explicit feedback; if that fails, the offending content is
removed rather than shipped.

Two design details that took iterations to get right, both found by tests:

- **Percentages scale one way only.** "8.2%" may be grounded by `8.2` or by
  `0.082`. It must not be grounded by `820`: allowing upward scaling let any
  percentage borrow an unrelated large value, which quietly turned the gate off.
- **Routing uses an explicit completion flag.** Routing on "is the answer
  non-empty" looks equivalent and is not: when repair removes the only sentence,
  the answer is legitimately empty and the graph loops until the recursion limit.

## Running it

```bash
uv sync --all-groups
uv run pytest                      # no AWS account needed: a fake model provider
uv run uvicorn app.main:app --reload --port 8080

curl -N -X POST localhost:8080/chat \
  -H 'content-type: application/json' \
  -d '{"question":"How did Sofas net revenue in Q4 2025 compare with Q4 2024?"}'
```

Tests that need the real data files skip when the files are absent.

## Layout

```
app/          FastAPI app, LangGraph agent, validators, tools, prompts
eval/         golden sets, the runner, the scorer and the regression gate
infra/        Terraform: CloudFront, WAF, Lambda, ECR, Athena, S3 Vectors,
              DynamoDB, IAM, alarms, budgets, the Report function
ingest/       offline jobs: 10-K chunking and embedding; WANDS catalog;
              simulated sales and inventory calibrated to the 10-K
scripts/      checks and smoke tests run by hand
sql/athena/   table definitions and data checks
web/          the chat page
tests/        offline unit and integration tests
docs/decisions/  architecture decision records
```

## Data and licenses

- **Product catalog: WANDS**, the product search relevance dataset Wayfair
  published with the paper below, under the MIT License. The catalog is built
  from a local copy of https://github.com/wayfair/WANDS; the data files are not
  committed. The license text is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

  > Yan Chen, Shujian Liu, Zheng Liu, Weiyi Sun, Linas Baltrunas and Benjamin
  > Schroeder. "WANDS: Dataset for Product Search Relevance Assessment."
  > Proceedings of the 44th European Conference on Information Retrieval
  > (ECIR 2022).

- **Sales, margin and inventory figures are simulated** over that catalog. They
  are not Wayfair's figures.
- **Company filings:** Wayfair's public annual report on Form 10-K for the
  fiscal year ended December 31, 2025.
- This is an independent portfolio project, not affiliated with or endorsed by
  Wayfair.

## Decisions worth knowing

The full records are in [docs/decisions/](docs/decisions/).

**No hand-written DynamoDB checkpointer.** AWS ships `langgraph-checkpoint-aws`
with `DynamoDBSaver`. Writing another would be reinvention. The table schema in
Terraform matches what that package expects.

**Agent does not generate SQL.** Parameters go into reviewed templates. Free-form
text-to-SQL is both an injection surface and a correctness problem.

**Athena has a hard byte-scan ceiling.** Athena bills by bytes scanned, so an
unbounded query is a billing incident. The workgroup turns it into a failed
query instead.

**Separate region variables for infrastructure and models.** The Bedrock
catalog differs by Region. `gpt-oss` has no cross-Region inference profile,
and Bedrock Rerank is absent from some Regions. Because the two regions were
separate variables from the start, moving the project to `us-west-2` was a
default change rather than a redesign.

## Notes for readers

- CM = the CM session: a separate LLM session acting as the category manager
  and product owner (see the top of this page). Dated notes trace each rule to a
  decision recorded in a private project log.
- Exploration scripts are not included, except the three the tests pin the
  prompts to; some comments in `app/` and some decision records name scripts
  that are not included.
- The held-out evaluation sets and the evaluation results files are kept
  private; the evaluation gate runs in the private repository. See
  [EVALUATION.md](EVALUATION.md).
