#!/usr/bin/env python3
"""Smoke-test the Cohere Embed v4 path, and check whether smaller dimensions are prefixes of 1536.

The project embeds at a fixed 1536 dimensions, so this script decides nothing
about the corpus. It is the first Cohere call in the account, and it exercises
what the ingestion code will depend on: the model ID, the permissions,
input_type, and the shape of the embeddings response.

It also answers one question that neither the Amazon Bedrock nor the Cohere
documentation answers for v4 (Cohere documents Matryoshka training for v5):
is the 256-dimension vector of a text the first 256 values of its
1536-dimension vector? If it is, a dimension-versus-quality curve comes free
later, by truncating the stored vectors.

The comparison is built so that it can fail. Every prefix is also compared
with the native vector of a *different* text: if an unrelated pair scored as
high as a matching one, the "same text" column would not mean anything.

Cosine is used because it ignores scale. If the service re-normalises
truncated vectors, a true prefix still scores 1.0.

Model ID. In us-west-2, Cohere Embed v4 has no in-Region on-demand
throughput: it is reachable only through a cross-Region inference profile,
and the bare model ID fails with a ValidationException that asks for one. The
default is the US geographic profile, which routes to us-east-1, us-east-2 or
us-west-2 and keeps requests inside the US.

Permissions. bedrock:InvokeModel on the inference profile and on the
foundation model in every Region the profile routes to. Cohere models are
sold through AWS Marketplace, so the very first invocation in an AWS account
also enables the model for that account, and that one call additionally needs
aws-marketplace:Subscribe, Unsubscribe and ViewSubscriptions. Once the model
is enabled, any identity with bedrock:InvokeModel can call it. Amazon models
(Titan, Nova) are not sold through Marketplace and never need this step.

Credentials. With `aws login`, boto3 needs the AWS CRT (botocore[crt]).
Exporting the credentials into the shell instead works only briefly: aws login
issues credentials that expire after 15 minutes, and an exported copy cannot
refresh itself.

Usage:
    uv run python scripts/check_matryoshka.py
    uv run python scripts/check_matryoshka.py --model-id global.cohere.embed-v4:0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import NoReturn

import boto3
from botocore.exceptions import ClientError

DEFAULT_MODEL_ID = "us.cohere.embed-v4:0"
FULL_DIM = 1536
SMALLER_DIMS = (1024, 512, 256)

# Three registers the corpus will really contain: filing narrative, a catalog
# listing, and a domain definition. A property that held for one of them and
# not the others is worth knowing before embedding 43,000 products.
SAMPLES = (
    "Net revenue increased primarily due to higher average order value.",
    "Mid-century walnut sideboard with brass handles, 60 inches wide.",
    "GMROI measures gross margin returned per dollar of average inventory.",
)

PREFIX_AT_LEAST = 0.9999
NOT_PREFIX_BELOW = 0.99

ACCESS_DENIED_HINT = """\
Two causes produce this, and they need different fixes:
  - First Cohere call in this account: Bedrock is also enabling the model
    through AWS Marketplace, which needs aws-marketplace:Subscribe,
    Unsubscribe and ViewSubscriptions for that one call. Run it once as an
    administrator; afterwards bedrock:InvokeModel alone is enough.
  - Model already enabled: this identity lacks bedrock:InvokeModel."""


def fail(error: ClientError) -> NoReturn:
    code = error.response["Error"]["Code"]
    message = error.response["Error"]["Message"]
    hint = ACCESS_DENIED_HINT if code == "AccessDeniedException" else ""
    sys.exit(f"{code}: {message}\n\n{hint}".rstrip())


def embed(client, model_id: str, texts: tuple[str, ...], dim: int) -> list[list[float]]:
    body = {
        "texts": list(texts),
        "input_type": "search_document",
        "embedding_types": ["float"],
        "output_dimension": dim,
    }
    try:
        response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    except ClientError as error:
        fail(error)
    embeddings = json.loads(response["body"].read())["embeddings"]
    # With embedding_types set, the response is keyed by type; without it, it
    # is a bare list. Accept both rather than depend on which shape ships.
    if isinstance(embeddings, dict):
        embeddings = embeddings["float"]
    for vector in embeddings:
        if len(vector) != dim:
            # The one way this script could pass vacuously: a service that
            # ignored output_dimension would hand back the full vector, and
            # truncating that here would turn every comparison into a perfect,
            # meaningless match.
            sys.exit(f"asked for {dim} dimensions, received {len(vector)}")
    return embeddings


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    args = parser.parse_args()

    client = boto3.client("bedrock-runtime", region_name=args.region)
    full = embed(client, args.model_id, SAMPLES, FULL_DIM)
    n = len(SAMPLES)

    print(f"{args.model_id} from {args.region}, {n} texts\n")
    print(f"  {'dim':>5}  {'same text, min':>15}  {'other text, max':>16}")
    print(f"  {'-' * 5}  {'-' * 15}  {'-' * 16}")

    worst_same = 1.0
    best_other = -1.0
    for dim in SMALLER_DIMS:
        native = embed(client, args.model_id, SAMPLES, dim)
        same = [cosine(full[i][:dim], native[i]) for i in range(n)]
        other = [cosine(full[i][:dim], native[(i + 1) % n]) for i in range(n)]
        worst_same = min(worst_same, *same)
        best_other = max(best_other, *other)
        print(f"  {dim:>5}  {min(same):>15.6f}  {max(other):>16.6f}")

    print()
    if best_other >= NOT_PREFIX_BELOW:
        print("  VERDICT: UNCLEAR. Unrelated texts score as high as matching ones,")
        print("  so this comparison cannot separate the two cases.")
    elif worst_same >= PREFIX_AT_LEAST:
        print("  VERDICT: PREFIX. Smaller dimensions are truncations of 1536.")
        print("  A dimension curve comes free: truncate the stored 1536 vectors.")
    elif worst_same < NOT_PREFIX_BELOW:
        print("  VERDICT: NOT A PREFIX. Each dimension is its own projection.")
        print("  No free dimension curve; the corpus is still embedded once, at 1536.")
    else:
        print("  VERDICT: CLOSE, NOT EXACT. Prefixes sit near the native vectors")
        print("  without matching them. Do not build a dimension curve on truncation.")


if __name__ == "__main__":
    main()
