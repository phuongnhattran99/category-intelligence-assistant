# 0011. A fake LLM provider is the default; CI and the public URL cost nothing

- Status: Accepted. The `bedrock` provider was wired on 2026-11-17 and runs
  only locally and on a private function (ADR 0003). Since week 4, CI also
  gates on committed eval results, still without credentials (ADR 0015)
- Date: 2026-11-11

## Context

The graph talks to models through one interface, a `stream` protocol
(`app/llm/provider.py`). Planning is a second protocol, `Planner`, which
`bedrock` and `fake` implement (ADR 0013). There are three implementations:

| Provider | Use |
|---|---|
| `fake` | Deterministic, no network |
| `openai_compat` | Local models through LM Studio or Ollama |
| `bedrock` | `openai.gpt-oss-120b-1:0` in us-west-2; wired 2026-11-17 |

## Decision

- **`LLM_PROVIDER` defaults to `fake`.** The whole test suite and CI run on it.
- **The deployed Lambda pins `LLM_PROVIDER = "fake"` in Terraform**
  (`infra/lambda.tf`). It is a literal value, not a variable. The function
  sits behind a public URL, and a public URL does not reach a paid model until
  rate limits (WAF on CloudFront) and per-session token caps exist. The two
  budget alarms already in place report spending; they do not stop it.

## Consequences

- CI needs no AWS credentials and costs nothing per run, and its results do not
  depend on a model's mood.
- Everything except the model itself has been proven end to end on AWS
  without a single model call: the graph, refusal routing (ADR 0004), the
  numeric gate (ADR 0005) and streaming (ADR 0003).
- The fake model's answers are cleaner than a real model's. The real model
  now runs locally and on the private function `ci-dev-api-private`, which
  answers only signed requests (ADR 0003), and never behind the public URL.
  First numbers, from 2026-11-18: the three milestone answers passed the gate
  at the first attempt with no ungrounded figure, and on Lambda a gated answer
  arrived 4.3-7.7 s after the request (ADR 0013). The week-4 evaluation
  measures grounding and refusal behaviour across many questions.
- **CI measures the real model without calling it** (ADR 0015). The eval runs
  three times against the private function from the Mac, and the merged
  results file is committed. The `eval-gate` job reads that file with
  `python3 -m eval.gate`: standard library only, no AWS credentials, no model
  call. CI still costs nothing per run; each change to `app/` costs a deploy
  and three eval runs, about $0.45, before CI can be green.
- Settings are read from `.env`, and `tests/test_api.py` starts the app
  through its lifespan, which reads them. So `LLM_PROVIDER=bedrock` goes on the
  command line or into the private function's Terraform, never into `.env`;
  otherwise those tests would call a paid model.
- Switching the public URL to a real model is one deliberate change in
  Terraform, made only after the protections above are in place.

## Revisit when

CloudFront, WAF and per-session caps are in place: switch the public URL. CI
stays on `fake` for good.
