"""Ask IAM what the application role may do (SimulatePrincipalPolicy).

Local runs use your own credentials, so a permission the role lacks shows up
only after a deploy - the way two DynamoDB batch actions went missing (D2).
The policy simulator evaluates the role's identity policies without assuming
the role: every call the app makes must be allowed, and a few it must never
make must be denied, so that "allowed" is not just "allows everything".

Run it before `terraform apply` to see what is missing, and after to see it
fixed. Changes nothing; needs iam:SimulatePrincipalPolicy and
sts:GetCallerIdentity. Account numbers are masked in the output.

    uv run python scripts/check_role_policy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

# (action, resource, should the role be allowed)
CASES = [
    # Checkpoints: what DynamoDBSaver calls (infra/main.tf, CheckpointSaver).
    ("dynamodb:Query", "checkpoints", True),
    ("dynamodb:GetItem", "checkpoints", True),
    ("dynamodb:BatchGetItem", "checkpoints", True),
    ("dynamodb:PutItem", "checkpoints", True),
    ("dynamodb:BatchWriteItem", "checkpoints", True),
    ("dynamodb:UpdateItem", "checkpoints", False),
    ("dynamodb:Scan", "checkpoints", False),
    # Sessions: what app/sessions.py calls.
    ("dynamodb:UpdateItem", "sessions", True),
    ("dynamodb:PutItem", "sessions", True),
    ("dynamodb:DeleteItem", "sessions", False),
    # Athena, its result location, and the data it reads.
    ("athena:StartQueryExecution", "workgroup", True),
    ("athena:GetQueryExecution", "workgroup", True),
    ("athena:GetQueryResults", "workgroup", True),
    ("athena:StopQueryExecution", "workgroup", True),
    ("athena:StartQueryExecution", "other_workgroup", False),
    ("glue:GetTable", "glue_table", True),
    ("s3:GetBucketLocation", "bucket", True),
    ("s3:ListBucket", "bucket", True),
    ("s3:ListBucketMultipartUploads", "bucket", True),
    ("s3:PutObject", "results_object", True),
    ("s3:AbortMultipartUpload", "results_object", True),
    ("s3:ListMultipartUploadParts", "results_object", True),
    ("s3:GetObject", "data_object", True),
    ("s3:PutObject", "data_object", False),
    # The model: Converse and ConverseStream are authorised as these two.
    ("bedrock:InvokeModel", "model", True),
    ("bedrock:InvokeModelWithResponseStream", "model", True),
]


def resources(settings, account: str) -> dict[str, str]:
    region, prefix = settings.aws_region, f"ci-{settings.environment}"
    bucket = f"arn:aws:s3:::{prefix}-data-{account}"
    dynamodb = f"arn:aws:dynamodb:{region}:{account}:table"
    athena = f"arn:aws:athena:{region}:{account}:workgroup"
    return {
        "role": f"arn:aws:iam::{account}:role/{prefix}-app",
        "checkpoints": f"{dynamodb}/{settings.checkpoint_table}",
        "sessions": f"{dynamodb}/{settings.session_table}",
        "workgroup": f"{athena}/{settings.athena_workgroup}",
        "other_workgroup": f"{athena}/primary",
        "glue_table": f"arn:aws:glue:{region}:{account}:table/{settings.athena_database}/fact_sales",
        "bucket": bucket,
        "results_object": f"{bucket}/athena-results/check.csv",
        "data_object": f"{bucket}/curated/fact_sales/year=2025/month=10/part-0.parquet",
        "model": (
            f"arn:aws:bedrock:{settings.bedrock_region}::foundation-model/{settings.llm_model_id}"
        ),
    }


def main() -> int:
    settings = get_settings()
    account = boto3.client("sts").get_caller_identity()["Account"]
    arns = resources(settings, account)
    iam = boto3.client("iam")

    print(f"role {arns['role'].replace(account, '<account>')}\n")
    print("| action | resource | expected | IAM says | ok |")
    print("|---|---|---|---|---|")
    failures = 0
    for action, name, allowed in CASES:
        result = iam.simulate_principal_policy(
            PolicySourceArn=arns["role"], ActionNames=[action], ResourceArns=[arns[name]]
        )["EvaluationResults"][0]
        decision = result["EvalDecision"]
        ok = (decision == "allowed") == allowed
        failures += not ok
        print(
            f"| {action} | {name} | {'allow' if allowed else 'deny'} | {decision} | "
            f"{'yes' if ok else 'NO'} |"
        )
    print(f"\n{'PASS' if failures == 0 else f'{failures} case(s) not as expected'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
