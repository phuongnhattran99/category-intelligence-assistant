# Private API (week3-plan D2(b)): the same image as ci-dev-api, with the real
# model and DynamoDB state, behind a Function URL that answers only requests
# signed with SigV4 (AWS_IAM). It exists to run the milestone under the
# application role - local runs use admin credentials and hide a missing
# permission - and to time a turn from inside the region. The public URL stays
# on the fake provider (ADR 0011).
#
# Who can call it: an IAM principal of this account that has both
# lambda:InvokeFunctionUrl and lambda:InvokeFunction. No resource policy is
# declared here, so no other account can, and nothing grants public access.
#
# Its image tag is separate from the public function's, so a new image can be
# tried here while the public URL keeps the one it has:
#
#   terraform apply -var='image_tag=<public tag>' -var='private_image_tag=<new tag>'

locals {
  private_image_tag = var.private_image_tag != "" ? var.private_image_tag : var.image_tag
}

resource "aws_cloudwatch_log_group" "api_private" {
  name              = "/aws/lambda/${local.prefix}-api-private"
  retention_in_days = 14
}

resource "aws_lambda_function" "api_private" {
  function_name = "${local.prefix}-api-private"
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.app.repository_url}:${local.private_image_tag}"
  role          = aws_iam_role.app.arn
  architectures = ["arm64"]
  memory_size   = 1024
  timeout       = 120
  publish       = true

  environment {
    variables = {
      ENVIRONMENT = var.environment

      # The two settings that make this function private in what it does, not
      # only in who may call it: a paid model and state that outlives a turn.
      LLM_PROVIDER  = "bedrock"
      STATE_BACKEND = "dynamodb"

      # The eval reads the draft an answer replaced when it forecast or advised
      # (A8; CM, 29/11). Only here: the function testers use
      # never sets it, so they never receive a replaced draft.
      EXPOSE_BLOCKED_DRAFT = "1"

      LLM_MODEL_ID     = var.llm_model_id
      BEDROCK_REGION   = var.bedrock_region
      CHECKPOINT_TABLE = aws_dynamodb_table.checkpoints.name
      SESSION_TABLE    = aws_dynamodb_table.sessions.name
      ATHENA_DATABASE  = aws_glue_catalog_database.main.name
      ATHENA_WORKGROUP = aws_athena_workgroup.main.name
      VECTOR_BUCKET    = aws_s3vectors_vector_bucket.main.vector_bucket_name
      VECTOR_INDEX     = aws_s3vectors_index.filings.index_name

      AWS_LWA_INVOKE_MODE          = "RESPONSE_STREAM"
      AWS_LWA_READINESS_CHECK_PATH = "/health"
    }
  }

  lifecycle {
    precondition {
      condition     = local.private_image_tag != "" && local.private_image_tag != "latest"
      error_message = "Set image_tag (or private_image_tag) to a pushed tag, the commit's short SHA."
    }
  }

  depends_on = [aws_cloudwatch_log_group.api_private, aws_iam_role_policy.app]
}

resource "aws_lambda_alias" "live_private" {
  name             = "live"
  function_name    = aws_lambda_function.api_private.function_name
  function_version = aws_lambda_function.api_private.version
}

# AWS_IAM: every request must be signed (scripts/run_milestone.py --sigv4).
# Streaming needs the same two switches as the public URL: this invoke_mode and
# AWS_LWA_INVOKE_MODE above.
resource "aws_lambda_function_url" "api_private" {
  function_name      = aws_lambda_function.api_private.function_name
  qualifier          = aws_lambda_alias.live_private.name
  authorization_type = "AWS_IAM"
  invoke_mode        = "RESPONSE_STREAM"
}

output "private_function_url" {
  value = aws_lambda_function_url.api_private.function_url
}
