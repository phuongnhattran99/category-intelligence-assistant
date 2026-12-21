# The public function's own state and its own role (CM, 07/12).
#
# Until 07/12 both functions shared the role `aws_iam_role.app` and the two
# tables in main.tf. Separate tables alone would leave the private function -
# the one the eval drives - able to read a visitor's conversation through the
# shared role, so the tables and the role are split together:
#
#   - the public function keeps its conversations in the two tables below, for
#     24 hours (STATE_TTL_SECONDS in lambda.tf), and its role reaches only
#     these two tables, never the private function's;
#   - the private function keeps `aws_iam_role.app` and the tables in main.tf,
#     and that role has no statement on the two tables below.
#
# The public role is the least the image needs (CM): its two tables; Athena,
# Glue and the result prefix for the sales queries; S3 Vectors read-only for the
# 10-K; Bedrock only for the models it calls; its own log group. No rerank: the
# 10-K tool searches with use_rerank=False (app/tools/documents.py). No SSM:
# the image reads its settings from the environment.

resource "aws_dynamodb_table" "public_checkpoints" {
  name         = "${local.prefix}-public-checkpoints"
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

  # The attribute DynamoDBSaver writes, as on the private table (main.tf).
  ttl {
    attribute_name = "ttl"
    enabled        = true
  }

  point_in_time_recovery {
    enabled = var.environment == "prod"
  }
}

resource "aws_dynamodb_table" "public_sessions" {
  name         = "${local.prefix}-public-sessions"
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

resource "aws_iam_role" "public" {
  name = "${local.prefix}-public"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = var.app_runtime_principal }
      Action    = "sts:AssumeRole"
    }]
  })
}

locals {
  account_id = data.aws_caller_identity.current.account_id
  glue_db    = aws_glue_catalog_database.main.name

  # The models the image calls: the planner, the answer and the intent check
  # (one in-Region model, app/agent/intent.py names the same one), and the
  # 10-K embedding through the US inference profile, which may route to any
  # region of that profile, so the model ARN has no region.
  public_model_arns = [
    "arn:aws:bedrock:${var.bedrock_region}::foundation-model/${var.llm_model_id}",
    "arn:aws:bedrock:${var.bedrock_region}:${local.account_id}:inference-profile/${var.embed_model_id}",
    "arn:aws:bedrock:*::foundation-model/${trimprefix(var.embed_model_id, "us.")}",
  ]
}

resource "aws_iam_role_policy" "public" {
  name = "${local.prefix}-public"
  role = aws_iam_role.public.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "OwnTablesOnly"
        Effect = "Allow"
        # The calls of the private role's CheckpointSaver and Sessions
        # statements (main.tf), on the public tables.
        Action = [
          "dynamodb:GetItem", "dynamodb:Query", "dynamodb:BatchGetItem",
          "dynamodb:PutItem", "dynamodb:BatchWriteItem", "dynamodb:UpdateItem",
        ]
        Resource = [
          aws_dynamodb_table.public_checkpoints.arn,
          aws_dynamodb_table.public_sessions.arn,
        ]
      },
      {
        Sid      = "ReadData"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"]
      },
      {
        Sid      = "WriteAthenaResultsOnly"
        Effect   = "Allow"
        Action   = ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]
        Resource = "${aws_s3_bucket.data.arn}/athena-results/*"
      },
      {
        Sid      = "AthenaResultsBucket"
        Effect   = "Allow"
        Action   = ["s3:GetBucketLocation", "s3:ListBucketMultipartUploads"]
        Resource = aws_s3_bucket.data.arn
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
        Sid    = "ReadOwnCatalogOnly"
        Effect = "Allow"
        Action = ["glue:GetDatabase", "glue:GetTable", "glue:GetTables", "glue:GetPartitions"]
        Resource = [
          "arn:aws:glue:${var.aws_region}:${local.account_id}:catalog",
          "arn:aws:glue:${var.aws_region}:${local.account_id}:database/${local.glue_db}",
          "arn:aws:glue:${var.aws_region}:${local.account_id}:table/${local.glue_db}/*",
        ]
      },
      {
        Sid      = "InvokeOwnModelsOnly"
        Effect   = "Allow"
        Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
        Resource = local.public_model_arns
      },
      {
        Sid      = "QueryFilingsIndex"
        Effect   = "Allow"
        Action   = ["s3vectors:QueryVectors", "s3vectors:GetVectors"]
        Resource = aws_s3vectors_index.filings.index_arn
      },
      {
        Sid      = "WriteOwnLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.api.arn}:*"
      },
    ]
  })
}
