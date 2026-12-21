#!/usr/bin/env python3
"""Confirm the Bedrock Rerank API works standalone, how fast it is, and how often it may be called.

Five things this settles before any retrieval code depends on them:

1. The Rerank API (bedrock-agent-runtime) is callable without a Knowledge
   Base, with inline text sources.
2. The calling identity holds bedrock:Rerank. It is an IAM action of its own,
   separate from bedrock:InvokeModel (which is also required), and the
   application role lacks it.
3. The model separates relevant text from irrelevant text. One source answers
   the query and one deliberately does not. If they scored alike, a reranker
   would add latency and cost to the pipeline without adding order.
4. Latency. Money is not what rerank costs this project (about $3 a month);
   time inside the 2.5 s time-to-first-token budget is. The calls run in one
   process: the first pays for connection and credential setup, the rest
   reuse the connection, which is what a warm Lambda function does. Measured
   from this machine every figure also includes the network path to the
   region, so it is an upper bound for a function calling from inside it.
5. Rate. The account lists two quotas that could apply: "Rerank requests per
   second" (10) and "On-demand model inference requests per minute for Cohere
   Rerank 3.5" (3, not adjustable). Which one binds this API decides how many
   questions per minute the application can rerank. The default four calls
   run back to back, so a 3-per-minute quota refuses the fourth and a
   10-per-second quota refuses none. Wait a minute after any earlier run,
   or its calls count against this one.

Retries are switched off. botocore otherwise retries a throttled call several
times with backoff, which would hide the throttle and inflate the latency.

Permissions: bedrock:Rerank and bedrock:InvokeModel. Cohere Rerank is sold
through AWS Marketplace, so the first invocation in an AWS account also needs
aws-marketplace:Subscribe, Unsubscribe and ViewSubscriptions, once.

Usage:
    uv run python scripts/check_rerank.py
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from typing import NoReturn

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

MODEL_ID = "cohere.rerank-v3-5:0"
NO_RETRIES = Config(retries={"mode": "standard", "total_max_attempts": 1})

QUERY = "Why did Wayfair's net revenue grow in 2025?"
RELEVANT = (
    "Net revenue increased primarily due to higher average order value "
    "resulting from brand and consumer mix shifts."
)
IRRELEVANT = "The three-seat sofa is upholstered in grey performance linen."

ACCESS_DENIED_HINT = """\
Three causes produce this:
  - Missing bedrock:Rerank. It is a separate IAM action, not part of
    bedrock:InvokeModel.
  - Missing bedrock:InvokeModel on the rerank model.
  - First Cohere Rerank call in this account: enabling it through AWS
    Marketplace needs aws-marketplace:Subscribe, Unsubscribe and
    ViewSubscriptions for that one call. Run it once as an administrator."""


def fail(error: ClientError) -> NoReturn:
    code = error.response["Error"]["Code"]
    message = error.response["Error"]["Message"]
    hint = ACCESS_DENIED_HINT if code == "AccessDeniedException" else ""
    sys.exit(f"{code}: {message}\n\n{hint}".rstrip())


def text_source(text: str) -> dict:
    return {
        "type": "INLINE",
        "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": text}},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--calls", type=int, default=4)
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be at least 1")

    client = boto3.client("bedrock-agent-runtime", region_name=args.region, config=NO_RETRIES)
    model_arn = f"arn:aws:bedrock:{args.region}::foundation-model/{MODEL_ID}"
    sources = (RELEVANT, IRRELEVANT)
    request = {
        "queries": [{"type": "TEXT", "textQuery": {"text": QUERY}}],
        "sources": [text_source(s) for s in sources],
        "rerankingConfiguration": {
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {"modelArn": model_arn},
                "numberOfResults": len(sources),
            },
        },
    }

    response = None
    latencies_ms: list[float] = []
    throttled_on = None
    first_started = time.perf_counter()
    for call in range(1, args.calls + 1):
        started = time.perf_counter()
        try:
            response = client.rerank(**request)
        except ClientError as error:
            if error.response["Error"]["Code"] != "ThrottlingException":
                fail(error)
            throttled_on = call
            throttled_after_s = started - first_started
            break
        latencies_ms.append((time.perf_counter() - started) * 1000)

    if response is None:
        sys.exit("ThrottlingException on the first call. Wait a minute and run again.")

    print(f"{MODEL_ID} via the Rerank API in {args.region}\n")
    # Printed with the text, not just the index, so the mapping from result to
    # source is visible rather than assumed.
    scores = {}
    for result in response["results"]:
        index = result["index"]
        scores[index] = result["relevanceScore"]
        print(f"  index {index}  score {result['relevanceScore']:.4f}  {sources[index][:48]}")

    first, warm = latencies_ms[0], latencies_ms[1:]
    print(f"\n  latency, first call: {first:.0f} ms (connection and credential setup included)")
    if warm:
        print(
            f"  latency, warm calls: median {statistics.median(warm):.0f} ms,"
            f" range {min(warm):.0f}-{max(warm):.0f} ms over {len(warm)} calls"
        )
    print(f"  Both include the network path from this machine to {args.region}.\n")

    if scores[0] > scores[1]:
        print("  OK: reachable, bedrock:Rerank granted, and the relevant source ranks first.")
    else:
        print("  PROBLEM: the irrelevant source scored at least as high as the relevant one.")

    if throttled_on is not None:
        print(
            f"\n  RATE: call {throttled_on} was throttled, {len(latencies_ms)} calls succeeded"
            f" in the {throttled_after_s:.1f} s before it, retries off."
        )
        print("  A 10-per-second quota would not refuse that pace; a 3-per-minute quota would.")
    elif args.calls > 3:
        print(f"\n  RATE: all {args.calls} calls succeeded back to back. The 3-per-minute")
        print("  model quota does not bind this API.")


if __name__ == "__main__":
    main()
