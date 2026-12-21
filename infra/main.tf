terraform {
  required_version = ">= 1.9"
  required_providers {
    aws = {
      source = "hashicorp/aws"
      # 6.28 is the first release whose aws_lambda_function_url adds the
      # lambda:InvokeFunction statement that a public URL needs (lambda.tf).
      version = "~> 6.28"
    }
    # Zips the hourly live-image check (live_check.tf).
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.7"
    }
  }
}

provider "aws" {
  region = var.aws_region
  default_tags {
    tags = {
      Project     = "category-intelligence"
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

locals {
  prefix = "ci-${var.environment}"
}

# ---------------------------------------------------------------------------
# Storage
#
# One bucket, prefixed by purpose. Separate buckets would add no isolation here
# and would multiply the policy surface for no benefit at this size.
# ---------------------------------------------------------------------------

resource "aws_s3_bucket" "data" {
  bucket = "${local.prefix}-data-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_versioning" "data" {
  bucket = aws_s3_bucket.data.id
  versioning_configuration {
    status = "Enabled"
  }
}

# Athena spills query output to S3 and never cleans it up. Without this rule the
# bucket grows forever on results nobody reads again.
resource "aws_s3_bucket_lifecycle_configuration" "data" {
  bucket = aws_s3_bucket.data.id

  rule {
    id     = "expire-athena-results"
    status = "Enabled"
    filter {
      prefix = "athena-results/"
    }
    expiration {
      days = 7
    }
    # Versioning is on, so `expiration` only writes a delete marker and the
    # object itself becomes a noncurrent version that is still billed. Without
    # this block the bucket grows forever on query output nobody reads twice.
    noncurrent_version_expiration {
      noncurrent_days = 7
    }
  }

  # Same trap, bucket-wide: every overwritten snapshot or re-ingested file
  # leaves a paid-for noncurrent version behind. 30 days is long enough to
  # recover from a bad ingest and short enough that the cost stays flat.
  rule {
    id     = "expire-old-versions"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }

  # Batch inference files are copies (batch.tf): the input is rebuilt from the
  # JSONL in seconds, and the vectors are collected into Parquet on disk. Two
  # weeks is enough to collect a job and check it again.
  rule {
    id     = "expire-batch-files"
    status = "Enabled"
    filter {
      prefix = "batch/"
    }
    expiration {
      days = 14
    }
    noncurrent_version_expiration {
      noncurrent_days = 1
    }
  }

  rule {
    id     = "abort-incomplete-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}

# Encryption at rest is configured above; this closes encryption in transit.
# Without it the bucket accepts plain HTTP, which is the first finding of every
# security review and costs nothing to prevent.
resource "aws_s3_bucket_policy" "data" {
  bucket = aws_s3_bucket.data.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "DenyNonTLSRequests"
        Effect    = "Deny"
        Principal = "*"
        Action    = "s3:*"
        Resource = [
          aws_s3_bucket.data.arn,
          "${aws_s3_bucket.data.arn}/*",
        ]
        Condition = {
          Bool = {
            "aws:SecureTransport" = "false"
          }
        }
      },
    ]
  })
}

# ---------------------------------------------------------------------------
# State: checkpoints and sessions
# ---------------------------------------------------------------------------

# Schema follows langgraph-checkpoint-aws DynamoDBSaver, which expects a
# composite PK/SK. Writing a bespoke checkpointer was considered and dropped:
# AWS now ships this one, so hand-rolling it would be reinvention, not depth.
resource "aws_dynamodb_table" "checkpoints" {
  name         = "${local.prefix}-checkpoints"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "PK"
  range_key    = "SK"

  attribute {
    name = "PK"
    type = "S"
  }
  attribute {
    name = "SK"
    type = "S"
  }

  # "ttl" is the attribute DynamoDBSaver writes (langgraph-checkpoint-aws 1.2.0,
  # checkpoint/dynamodb/storage_strategy.py). "expires_at" belongs to the
  # package's DynamoDBStore, a different class; with it here, checkpoints
  # would never expire and nothing would report an error. Re-check on every
  # upgrade of the package.
  ttl {
    attribute_name = "ttl"
    enabled        = true
  }

  point_in_time_recovery {
    enabled = var.environment == "prod"
  }
}

# Per-session turn and token counters. The spend circuit breaker reads this, so
# it is on the request path and must stay single-digit-millisecond.
resource "aws_dynamodb_table" "sessions" {
  name         = "${local.prefix}-sessions"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "session_id"

  attribute {
    name = "session_id"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

# ---------------------------------------------------------------------------
# Athena
# ---------------------------------------------------------------------------

resource "aws_athena_workgroup" "main" {
  name = local.prefix

  configuration {
    enforce_workgroup_configuration = true

    # A hard ceiling on bytes scanned per query. Athena bills by scan, so an
    # agent that builds an unbounded query is a billing incident; this turns it
    # into a failed query instead.
    bytes_scanned_cutoff_per_query = var.athena_bytes_scanned_cutoff

    result_configuration {
      output_location = "s3://${aws_s3_bucket.data.bucket}/athena-results/"
      encryption_configuration {
        encryption_option = "SSE_S3"
      }
    }
  }

  force_destroy = true
}

resource "aws_glue_catalog_database" "main" {
  name = replace("${local.prefix}_catalog", "-", "_")
}

# Read by the data jobs (ingest.athena, `aws s3 sync`), so that no command has
# to rebuild a name that carries the account number.
output "data_bucket_name" {
  value = aws_s3_bucket.data.bucket
}

output "glue_database_name" {
  value = aws_glue_catalog_database.main.name
}

output "athena_workgroup_name" {
  value = aws_athena_workgroup.main.name
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Parameter Store standard tier, not Secrets Manager: standard parameters are
# free, and Secrets Manager would cost $0.40 per secret per month for no
# capability this project uses.
resource "aws_ssm_parameter" "llm_provider" {
  name  = "/${local.prefix}/llm_provider"
  type  = "String"
  value = var.llm_provider
}

resource "aws_ssm_parameter" "llm_model_id" {
  name  = "/${local.prefix}/llm_model_id"
  type  = "String"
  value = var.llm_model_id
}

resource "aws_ssm_parameter" "bedrock_region" {
  name  = "/${local.prefix}/bedrock_region"
  type  = "String"
  value = var.bedrock_region
}

# ---------------------------------------------------------------------------
# Application role
# ---------------------------------------------------------------------------

resource "aws_iam_role" "app" {
  name = "${local.prefix}-app"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = var.app_runtime_principal }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "app" {
  name = "${local.prefix}-app"
  role = aws_iam_role.app.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadData"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"]
      },
      {
        Sid    = "WriteAthenaResultsOnly"
        Effect = "Allow"
        # Athena writes results as multipart uploads and aborts the ones that
        # fail; the AWS Knowledge Center policy for Athena's output location
        # lists these with PutObject.
        Action = [
          "s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts",
        ]
        Resource = "${aws_s3_bucket.data.arn}/athena-results/*"
      },
      {
        Sid    = "AthenaResultsBucket"
        Effect = "Allow"
        # The bucket-level half of the same list. Local runs use admin
        # credentials, so they cannot show these missing (week3-plan §5.4).
        Action   = ["s3:GetBucketLocation", "s3:ListBucketMultipartUploads"]
        Resource = aws_s3_bucket.data.arn
      },
      {
        Sid    = "CheckpointSaver"
        Effect = "Allow"
        # The five calls DynamoDBSaver makes in langgraph-checkpoint-aws 1.2.7:
        # Query, GetItem and BatchGetItem to read; PutItem and BatchWriteItem to
        # write and to delete a thread. Re-check on every upgrade of the
        # package, like the ttl attribute name.
        Action = [
          "dynamodb:GetItem", "dynamodb:Query", "dynamodb:BatchGetItem",
          "dynamodb:PutItem", "dynamodb:BatchWriteItem",
        ]
        Resource = aws_dynamodb_table.checkpoints.arn
      },
      {
        Sid    = "Sessions"
        Effect = "Allow"
        # app/sessions.py: one conditional UpdateItem per turn, and a PutItem
        # to start an expired session over; the daily spend counter is read and
        # added to with UpdateItem too. Nothing else touches this table.
        Action   = ["dynamodb:UpdateItem", "dynamodb:PutItem"]
        Resource = aws_dynamodb_table.sessions.arn
      },
      {
        Sid    = "QueryOwnWorkgroupOnly"
        Effect = "Allow"
        Action = [
          "athena:StartQueryExecution", "athena:GetQueryExecution",
          "athena:GetQueryResults", "athena:StopQueryExecution",
        ]
        Resource = aws_athena_workgroup.main.arn
      },
      {
        Sid      = "ReadCatalogMetadata"
        Effect   = "Allow"
        Action   = ["glue:GetDatabase", "glue:GetTable", "glue:GetTables", "glue:GetPartitions"]
        Resource = "*"
      },
      {
        Sid    = "InvokeModels"
        Effect = "Allow"
        # Converse is authorised as bedrock:InvokeModel and ConverseStream as
        # bedrock:InvokeModelWithResponseStream. "bedrock:Converse" and
        # "bedrock:ConverseStream" are not IAM actions: Access Analyzer reported
        # both as INVALID_ACTION (16/11).
        Action = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
        # Global inference profiles resolve to a region chosen at call time, so
        # this cannot be pinned to one region ARN without breaking them.
        Resource = "*"
      },
      {
        Sid      = "ReadOwnConfig"
        Effect   = "Allow"
        Action   = ["ssm:GetParameter", "ssm:GetParameters", "ssm:GetParametersByPath"]
        Resource = "arn:aws:ssm:${var.aws_region}:${data.aws_caller_identity.current.account_id}:parameter/${local.prefix}/*"
      },
      {
        Sid    = "WriteOwnLogs"
        Effect = "Allow"
        # No logs:CreateLogGroup, on purpose. The groups belong to Terraform
        # (lambda.tf, lambda_private.tf); a role that may create groups lets
        # Lambda create one with no retention the moment a function is renamed.
        # The private function's group only: the public function writes with
        # its own role (public_state.tf).
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.api_private.arn}:*"
      },
      {
        Sid    = "Rerank"
        Effect = "Allow"
        # Rerank is an action of its own. It also needs bedrock:InvokeModel on
        # the rerank model, which InvokeModels above already grants.
        Action   = ["bedrock:Rerank"]
        Resource = "*"
      },
      {
        Sid    = "QueryFilingsIndex"
        Effect = "Allow"
        # QueryVectors alone returns keys and distances only. GetVectors is
        # also needed to return metadata or apply a filter, and
        # search_documents always returns metadata. No PutVectors: loading the
        # index is the ingest job's work, run with admin credentials, never
        # something the public URL can do.
        Action   = ["s3vectors:QueryVectors", "s3vectors:GetVectors"]
        Resource = aws_s3vectors_index.filings.index_arn
      },
    ]
  })
}

# ---------------------------------------------------------------------------
# Cost guardrails
#
# Created in the same apply as everything else so a budget can never be the
# thing someone meant to add later.
# ---------------------------------------------------------------------------

resource "aws_budgets_budget" "monthly_true_cost" {
  name         = "${local.prefix}-true-cost"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  # Credits excluded: this is the number that reaches the card once credits are
  # gone, and it is the number worth being alerted on.
  cost_types {
    include_credit = false
    include_refund = false
  }

  dynamic "notification" {
    for_each = var.budget_alert_thresholds
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value
      threshold_type             = "PERCENTAGE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = [var.alert_email]
    }
  }
}

# Credit burn tracked separately: credits run out silently otherwise, and on the
# Free plan an exhausted balance closes the account.
resource "aws_budgets_budget" "credit_burn" {
  name         = "${local.prefix}-credit-burn"
  budget_type  = "COST"
  limit_amount = var.credit_budget_usd
  limit_unit   = "USD"
  time_unit    = "ANNUALLY"

  cost_types {
    include_credit = true
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
}
