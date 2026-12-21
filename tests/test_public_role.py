"""The public function has its own tables and role (CM, 07/12): its role reaches only
those tables and the models the image calls; the private role never reaches them."""

import re
from pathlib import Path

from app.agent import intent
from app.config import Settings

INFRA = Path(__file__).resolve().parents[1] / "infra"
PUBLIC = (INFRA / "lambda.tf").read_text(encoding="utf-8")
PRIVATE = (INFRA / "lambda_private.tf").read_text(encoding="utf-8")
STATE = (INFRA / "public_state.tf").read_text(encoding="utf-8")
MAIN = (INFRA / "main.tf").read_text(encoding="utf-8")
VARIABLES = (INFRA / "variables.tf").read_text(encoding="utf-8")


def _block(text, header):
    start = text.index(header)
    return text[start : text.index("\n}\n", start)]


def _default(name):
    (value,) = re.findall(rf'variable "{name}" {{[^}}]*?default = "([^"]+)"', VARIABLES, re.S)
    return value


def test_the_public_function_has_its_own_role_tables_and_a_day_of_state():
    fn = _block(PUBLIC, 'resource "aws_lambda_function" "api"')
    assert "role = aws_iam_role.public.arn" in re.sub(r"\s+=", " =", fn)
    assert "CHECKPOINT_TABLE = aws_dynamodb_table.public_checkpoints.name" in fn
    assert "SESSION_TABLE    = aws_dynamodb_table.public_sessions.name" in fn
    assert 'STATE_TTL_SECONDS = "86400"' in fn
    assert 'LOG_USER_TEXT = "false"' in fn
    assert 'STATE_BACKEND      = "dynamodb"' in fn
    assert "aws_iam_role_policy.public" in fn


def test_the_private_function_keeps_the_app_role_and_its_tables():
    fn = _block(PRIVATE, 'resource "aws_lambda_function" "api_private"')
    assert "aws_iam_role.app.arn" in fn
    assert "aws_dynamodb_table.checkpoints.name" in fn and "aws_dynamodb_table.sessions.name" in fn
    assert "public" not in fn


def test_the_private_role_never_reaches_the_public_tables_or_logs():
    policy = _block(MAIN, 'resource "aws_iam_role_policy" "app"')
    assert "public_checkpoints" not in policy and "public_sessions" not in policy
    assert "aws_cloudwatch_log_group.api.arn" not in policy
    assert "aws_cloudwatch_log_group.api_private.arn" in policy


def test_the_public_role_is_the_least_the_image_needs():
    policy = _block(STATE, 'resource "aws_iam_role_policy" "public"')
    assert "aws_dynamodb_table.public_checkpoints.arn" in policy
    assert "aws_dynamodb_table.public_sessions.arn" in policy
    assert (
        "aws_dynamodb_table.checkpoints" not in policy
        and "aws_dynamodb_table.sessions" not in policy
    )
    # No wildcard resource, no rerank, no SSM, no writes to vectors.
    assert 'Resource = "*"' not in policy
    for action in (
        "bedrock:Rerank",
        "ssm:",
        "s3vectors:PutVectors",
        "dynamodb:DeleteItem",
        "dynamodb:Scan",
    ):
        assert action not in policy
    assert "Resource = local.public_model_arns" in policy
    assert "aws_cloudwatch_log_group.api.arn" in policy
    assert "api_private" not in policy


def test_the_models_in_the_role_are_the_models_the_image_calls():
    settings = Settings(_env_file=None)
    assert _default("llm_model_id") == settings.llm_model_id == intent.MODEL
    assert _default("embed_model_id") == settings.embed_model_id
    arns = _block(STATE, "public_model_arns = [")
    assert "foundation-model/${var.llm_model_id}" in arns
    assert "inference-profile/${var.embed_model_id}" in arns


def test_the_public_tables_expire_what_their_writers_stamp():
    checkpoints = _block(STATE, 'resource "aws_dynamodb_table" "public_checkpoints"')
    sessions = _block(STATE, 'resource "aws_dynamodb_table" "public_sessions"')
    assert 'attribute_name = "ttl"' in checkpoints
    assert 'attribute_name = "expires_at"' in sessions
