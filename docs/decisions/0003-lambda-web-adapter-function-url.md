# 0003. Serve the API from Lambda through the Lambda Web Adapter and a Function URL

- Status: Accepted. Measured 2026-11-14; managed by Terraform since
  2026-11-15; a second, private function with IAM auth since 2026-11-18
- Date: 2026-11-11

## Context

The API is FastAPI and streams answers as server-sent events. App Runner,
the first choice, stopped accepting new customers. The open risk was
streaming itself. Lambda response streaming is native only on Node.js, so
Python needs the Lambda Web Adapter (LWA). A community report also described
Lambda holding small chunks until about 100 KB had built up, which would break
event-by-event streaming whatever sat in front of it.

## Decision

- A container image on Lambda (arm64, 1024 MB) with the Lambda Web Adapter,
  served through a Function URL in `RESPONSE_STREAM` mode.
- **Streaming needs two switches that agree:** the `AWS_LWA_INVOKE_MODE`
  environment variable and the Function URL's invoke mode. Both are set in
  `infra/lambda.tf`, side by side.
- The URL points at the alias `live`, not at `$LATEST`. A rollback moves the
  alias, and SnapStart, which runs only on published versions, stays possible
  without changing the URL.
- **Decided by measurement** (`spike_measure.py`), not by documentation.

## Evidence

Every event carries the server's own timestamp, so the client can compute
how long each one took to arrive. A buffer that accumulates makes that offset
grow event after event, until it flushes.

| 2026-11-14, 20 events 500 ms apart | Run 1 | Run 2 |
|---|---|---|
| Time to first event | 0.772 s | 0.687 s |
| Change in client-server offset over 10 s | -3 ms | -3 ms |

Re-measured on 2026-11-15 on the Terraform-managed alias URL: `STREAMING`, a
warm time to first byte of 0.6 s, and events arriving 410-590 ms apart.

## Alternatives considered

- **ECS Express Mode (Fargate behind a load balancer):** about $23.6/month at
  its smallest size. It was the fallback if streaming failed; it is not needed.
- **API Gateway:** not ruled out technically. Proxy integration supports
  streaming, and the REST API's 29-second timeout can be raised. Not chosen
  because it adds a service and a per-request fee, while CloudFront is needed
  anyway: WAF cannot attach to a Function URL.

## Consequences

- Idle cost is $0, and demo traffic fits inside the Lambda free tier.
- **Cold start is the cost.** The first call on a new host spent 9,404 ms in
  init against a 10,000 ms limit; in week 1 the same path hit the limit. With
  the image cached, init takes 1,803 ms (week 1: 2,060 ms), and a warm request
  takes 12-60 ms at the server. Memory stays at 1024 MB although about 125 MB
  is used: CPU scales with memory, and init is CPU-bound. Lazy imports, a
  smaller image and SnapStart (available for container images since
  2026-09-02) are week-5 options.
- **The first init on a new host has now failed two times in three.** On
  2026-11-18 the first call to the new private function timed out in init
  (9,999 ms). Lambda ran init again inside the request, which took 6.2 s
  longer. The series so far: week 1 timeout, week 2 9.4 s, week 3 timeout. The
  init log shows four boto3 clients created at start-up in about 1.4 s
  (Bedrock, Athena, checkpoints, sessions), so creating them lazily joins the
  week-5 options. The milestone runner now waits up to 90 s for `/ready` and
  records how long the wait took.
- The URL is public (auth type NONE). What bounds the damage is that the
  function reaches no paid model (ADR 0011) and that the account's concurrency
  quota is small (10 at the time of writing).
- **A second, private function** (`infra/lambda_private.tf`,
  `ci-dev-api-private`) runs the same image under the same role, with the real
  model and DynamoDB state.
  - Its Function URL uses `AWS_IAM` auth in `RESPONSE_STREAM` mode. Only
    signed requests from principals of this account that hold both
    `lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` get through; an
    unsigned request got 403. `scripts/run_milestone.py --sigv4` signs with
    SigV4 for the `lambda` service.
  - It exists to run the milestone under the application role, since local
    runs use admin credentials and hide a missing permission, and to time a
    turn from inside the region.
  - Streaming works the same behind `AWS_IAM`: the milestone's `plan` event
    arrived 2-6 s before its answer.
  - Its image tag is a separate variable, so a new image can be tried there
    while the public URL keeps its own.
- Terraform declares no `aws_lambda_permission`. From provider 6.28, creating
  a Function URL with auth type NONE also adds both resource-policy statements
  it needs. Image tags are immutable and equal the commit's short SHA.
- **Not yet proven: CloudFront in front.** It has its own compression and
  buffering. Run `spike_measure.py` again when it is added.

## Revisit when

- CloudFront is added (week 5). The same change can put origin access control
  in front of the private `AWS_IAM` URL.
- Cold start is worked on (week 5). The first call after a deploy timed out in
  init again on 2026-11-18.
- Streaming degrades on the real model path.
