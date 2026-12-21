# API hosting: one Lambda function behind a Function URL, with responses
# streamed through the Lambda Web Adapter (week2-plan §6). This is the week-1
# streaming spike, declared: the same image, settings and URL mode that the
# spike measured as STREAMING.
#
# Deploying takes two applies, because the function needs an image that is
# already in the repository this file creates. Both applies also take the
# usual -var flags:
#
#   1. terraform apply -target=aws_ecr_repository.app
#   2. build and push the image, tagged with the commit's short SHA
#   3. terraform apply -var='image_tag=<that SHA>'

# ---------------------------------------------------------------------------
# Image registry
# ---------------------------------------------------------------------------

# Named for what it holds, not after the IAM role. A repository and a role that
# shared one name once led to a proposal to delete the wrong one.
resource "aws_ecr_repository" "app" {
  name = "${local.prefix}-images"

  # A tag names one image for good. Lambda turns the tag into a digest when the
  # function is updated, so re-pushing a mutable tag would leave the function on
  # the old image while Terraform reports no changes.
  image_tag_mutability = "IMMUTABLE"

  # Images are build output, rebuilt from any commit in minutes. Without this,
  # `terraform destroy` stops at a repository that still holds one. The vector
  # bucket makes the opposite choice because refilling it is not free.
  force_delete = true
}

# Images are expired past the ten most recent, except images that carry a
# second tag naming what they are kept for:
#
#   live-<sha>     the image an alias `live` points at. Lambda keeps a function
#                  on a digest; once that image is gone, a function that goes
#                  Inactive cannot start again (state ImageDeleted).
#   control-<sha>  the control image of a measurement
#   frozen-<name>  a frozen release and rollback point, e.g. frozen-a9
#
# Tags are immutable, so a tag is added to an image, never moved: put-image
# with the manifest batch-get-image returns for the image, then a check that
# the new tag resolves to the digest the image already has. batch-delete-image
# on such a tag removes only the tag while the image keeps its commit tag.
#
# ECR never expires an image through a rule of lower priority than one whose
# tags it matches, and every pattern of one rule must match, so each kept tag
# has a rule of its own, ahead of the count. The count still sees kept images,
# so the ten most recent include them.
locals {
  ecr_keep_tags = ["live-*", "control-*", "frozen-*"]
}

resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name

  policy = jsonencode({
    rules = concat(
      [for i, pattern in local.ecr_keep_tags : {
        rulePriority = i + 1
        description  = "Keep every image tagged ${pattern}"
        selection = {
          tagStatus      = "tagged"
          tagPatternList = [pattern]
          countType      = "imageCountMoreThan"
          countNumber    = 1000
        }
        action = { type = "expire" }
      }],
      [{
        rulePriority = length(local.ecr_keep_tags) + 1
        description  = "Expire images past the 10 most recent, except those kept above"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 10
        }
        action = { type = "expire" }
      }]
    )
  })
}

# ---------------------------------------------------------------------------
# Function
# ---------------------------------------------------------------------------

# Created by Terraform before the function exists, and the role may not create
# log groups at all (see WriteOwnLogs in main.tf). Otherwise Lambda creates the
# group on the first invocation with retention "Never expire", outside
# Terraform, and `terraform destroy` leaves it behind with everything in it.
resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.prefix}-api"
  retention_in_days = 14
}

resource "aws_lambda_function" "api" {
  function_name = "${local.prefix}-api"
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.app.repository_url}:${var.image_tag}"
  # Its own role and tables since 07/12 (public_state.tf): the private
  # function's role cannot read a visitor's conversation.
  role          = aws_iam_role.public.arn
  architectures = ["arm64"]
  memory_size   = 1024
  timeout       = 120

  # Every code or configuration change publishes a numbered version, and the
  # alias below moves to it. The URL hangs off the alias, so rolling back means
  # pointing the alias at an older version, and SnapStart, which runs only on
  # published versions, stays an option that does not change the URL.
  publish = true

  environment {
    variables = {
      ENVIRONMENT = var.environment

      # var.demo_provider, not var.llm_provider: "fake" until the edge
      # protections are checked on it (week5-plan §5.4), "bedrock" after.
      # Setting it back to "fake" is the off switch.
      LLM_PROVIDER = var.demo_provider

      # Spend cap per UTC day (week5-plan D4), read before every turn. It is
      # a counter in the sessions table, so the turn cap and the spend cap hold
      # across instances only with the DynamoDB state backend - which also keeps
      # a visitor's conversation when Lambda moves it to another instance.
      DAILY_COST_CAP_USD = tostring(var.daily_cost_cap_usd)
      STATE_BACKEND      = "dynamodb"

      # A visitor's words stay out of the logs: category names not found are
      # counted, not written, and a failed turn is logged as the error's type
      # and place in the code (app/config.py, log_user_text).
      LOG_USER_TEXT = "false"

      # A visitor's conversation is kept 24 hours, not the default seven days
      # (CM, 07/12): a checkpoint's `ttl` and a session's `expires_at`.
      STATE_TTL_SECONDS = "86400"

      # AWS_REGION is set by Lambda itself and may not be overridden.
      BEDROCK_REGION   = var.bedrock_region
      CHECKPOINT_TABLE = aws_dynamodb_table.public_checkpoints.name
      SESSION_TABLE    = aws_dynamodb_table.public_sessions.name
      VECTOR_BUCKET    = aws_s3vectors_vector_bucket.main.vector_bucket_name
      VECTOR_INDEX     = aws_s3vectors_index.filings.index_name

      # Streaming needs two switches that agree: this one makes the adapter
      # stream, and invoke_mode on the URL makes Lambda pass the stream on.
      # The image sets the same two values. They are repeated here so that
      # both switches can be checked in one file.
      AWS_LWA_INVOKE_MODE          = "RESPONSE_STREAM"
      AWS_LWA_READINESS_CHECK_PATH = "/health"
    }
  }

  lifecycle {
    precondition {
      condition     = var.image_tag != "" && var.image_tag != "latest"
      error_message = "Set image_tag to the tag that was pushed, the commit's short SHA: -var='image_tag=<sha>'."
    }
  }

  # The function must never run before its log group exists or before its role
  # may write to it.
  depends_on = [aws_cloudwatch_log_group.api, aws_iam_role_policy.public]
}

resource "aws_lambda_alias" "live" {
  name             = "live"
  function_name    = aws_lambda_function.api.function_name
  function_version = aws_lambda_function.api.version
}

# ---------------------------------------------------------------------------
# URL, reachable only through CloudFront (edge.tf), since 26/11
#
# Auth type AWS_IAM: a request must be signed, and the only signer allowed is
# the distribution's origin access control (two aws_lambda_permission in
# edge.tf). Until 26/11 the URL was NONE, and the provider had added the two
# public resource-policy statements such a URL needs, on the alias:
#
#   FunctionURLAllowPublicAccess   lambda:InvokeFunctionUrl
#   FunctionURLAllowInvokeAction   lambda:InvokeFunction, only through the URL
#
# Neither is in the state, so neither `plan` nor the switch to AWS_IAM removes
# them; they were removed by hand (week5-plan §5.2). Never declare them as
# aws_lambda_permission: that collides with them or adds a public duplicate.
# ---------------------------------------------------------------------------

resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  qualifier          = aws_lambda_alias.live.name
  authorization_type = "AWS_IAM"
  invoke_mode        = "RESPONSE_STREAM"
}

output "function_url" {
  value = aws_lambda_function_url.api.function_url
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}
