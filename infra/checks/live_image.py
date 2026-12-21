"""Hourly check that each function's `live` alias can start (infra/live_check.tf).

06/12: the image a function's alias pointed at had expired from ECR. Lambda
keeps a function on an image digest, so the function went Inactive and could
not start again (State Inactive, reason ImageDeleted), and nothing said so
until a request failed. This check publishes, per function, 1 when the alias
is not Active or its image digest is no longer in the repository, else 0. The
alarm fires on 1, and on a missing data point: a check that did not run proves
nothing.

Runs in its own small Lambda with boto3 from the runtime; no dependencies.
"""

from __future__ import annotations

import json
import os
from typing import Any

NAMESPACE = os.environ.get("METRIC_NAMESPACE", "CategoryIntelligence/dev")
METRIC = "LiveNotReady"


def check_function(lambda_client: Any, ecr_client: Any, repository: str, function: str) -> dict:
    """The state of `function:live` and whether its image digest is still in `repository`."""
    got = lambda_client.get_function(FunctionName=function, Qualifier="live")
    config, code = got["Configuration"], got.get("Code", {})
    state = config.get("State", "Unknown")
    reason = config.get("StateReasonCode", "")
    resolved = code.get("ResolvedImageUri", "")
    digest = resolved.split("@", 1)[1] if "@" in resolved else ""
    image_found = False
    if digest:
        try:
            ecr_client.describe_images(
                repositoryName=repository, imageIds=[{"imageDigest": digest}]
            )
            image_found = True
        except ecr_client.exceptions.ImageNotFoundException:
            image_found = False
    not_ready = state != "Active" or not image_found
    return {
        "function": function,
        "state": state,
        "reason": reason,
        "digest": digest,
        "image_found": image_found,
        "not_ready": int(not_ready),
    }


def publish(cloudwatch_client: Any, results: list[dict]) -> None:
    cloudwatch_client.put_metric_data(
        Namespace=NAMESPACE,
        MetricData=[
            {
                "MetricName": METRIC,
                "Dimensions": [{"Name": "FunctionName", "Value": r["function"]}],
                "Value": r["not_ready"],
                "Unit": "Count",
            }
            for r in results
        ],
    )


def handler(event: dict | None = None, context: Any = None) -> dict:
    import boto3

    repository = os.environ["REPOSITORY"]
    functions = [f for f in os.environ["FUNCTIONS"].split(",") if f]
    lambda_client, ecr_client = boto3.client("lambda"), boto3.client("ecr")
    results = [check_function(lambda_client, ecr_client, repository, f) for f in functions]
    publish(boto3.client("cloudwatch"), results)
    print(json.dumps({"msg": "live image check", "results": results}))
    return {"results": results}
