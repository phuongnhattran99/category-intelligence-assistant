# ---------------------------------------------------------------------------
# Bedrock batch inference (week 4)
#
# Titan Text Embeddings V2 takes one text per request, and this account may
# send 60 requests a minute, so the 42,994 WANDS products would take about
# 12 hours on demand. One batch job takes them all: the account's batch quota
# allows 100,000 records per job (measured 2026-11-18). ingest/titan_batch.py
# writes the input under batch/input/<run>/ and reads the output from
# batch/output/<run>/.
#
# Bedrock assumes this role to read the input and write the output. The
# application role gets nothing new: only a person running the ingest job
# submits batch jobs, and that needs iam:PassRole on this role, which the
# admin identity already holds.
#
# No KMS permissions: the data bucket uses SSE-S3 (AES256, main.tf). With a
# customer managed key the job would be accepted and then fail a few minutes
# later with a message about S3, not KMS.
# ---------------------------------------------------------------------------

locals {
  batch_prefixes = ["batch/input/", "batch/output/"]
}

resource "aws_iam_role" "bedrock_batch" {
  name = "${local.prefix}-bedrock-batch"

  # Both conditions come from the AWS guide for this role: only batch
  # inference jobs of this account may assume it (confused deputy).
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "bedrock.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = {
        StringEquals = {
          "aws:SourceAccount" = data.aws_caller_identity.current.account_id
        }
        ArnLike = {
          "aws:SourceArn" = "arn:aws:bedrock:${var.bedrock_region}:${data.aws_caller_identity.current.account_id}:model-invocation-job/*"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "bedrock_batch" {
  name = "${local.prefix}-bedrock-batch"
  role = aws_iam_role.bedrock_batch.id

  # The AWS guide grants GetObject, PutObject and ListBucket on the input and
  # output locations. Same actions here; objects are limited to the two batch
  # prefixes. ListBucket stays on the whole bucket, as in the guide: a missing
  # permission only shows 10-15 minutes after submit, and object names in this
  # bucket are not sensitive (the application role can list them too).
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "BatchObjects"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = [for p in local.batch_prefixes : "${aws_s3_bucket.data.arn}/${p}*"]
      },
      {
        Sid      = "ListDataBucket"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.data.arn
      },
    ]
  })
}

output "batch_role_arn" {
  value = aws_iam_role.bedrock_batch.arn
}
