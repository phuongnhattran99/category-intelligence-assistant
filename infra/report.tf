# The Report button (CM, 08/12): a visitor's report, sent from the page and
# mailed to the project owner. The page POSTs to /report on CloudFront
# (edge.tf); a small Lambda of its own checks the report, counts it against a
# daily cap in the public sessions table, and publishes it to an SNS topic whose
# only subscriber is the owner (infra/report/report.py). The app and its image
# are not involved.
#
# The address is a variable, so it lives in terraform.tfvars and never in the
# repository or on the page. Unset, the alert address is used.

locals {
  report_name      = "${local.prefix}-report"
  report_recipient = var.report_email != "" ? var.report_email : var.alert_email
}

data "archive_file" "report" {
  type        = "zip"
  source_file = "${path.module}/report/report.py"
  output_path = "${path.module}/.terraform/report.zip"
}

resource "aws_sns_topic" "reports" {
  name = "${local.prefix}-reports"
}

# Email subscriptions wait for the owner to confirm the first message from SNS.
resource "aws_sns_topic_subscription" "reports_email" {
  topic_arn = aws_sns_topic.reports.arn
  protocol  = "email"
  endpoint  = local.report_recipient
}

resource "aws_cloudwatch_log_group" "report" {
  name              = "/aws/lambda/${local.report_name}"
  retention_in_days = 14
}

resource "aws_iam_role" "report" {
  name = local.report_name

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "report" {
  name = local.report_name
  role = aws_iam_role.report.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        # Only the daily counter's items: never a visitor's conversation.
        Sid      = "CountReports"
        Effect   = "Allow"
        Action   = ["dynamodb:UpdateItem"]
        Resource = aws_dynamodb_table.public_sessions.arn
        Condition = {
          "ForAllValues:StringLike" = { "dynamodb:LeadingKeys" = ["report-count#*"] }
        }
      },
      {
        Sid      = "MailTheOwner"
        Effect   = "Allow"
        Action   = ["sns:Publish"]
        Resource = aws_sns_topic.reports.arn
      },
      {
        Sid      = "WriteOwnLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.report.arn}:*"
      },
    ]
  })
}

resource "aws_lambda_function" "report" {
  function_name    = local.report_name
  role             = aws_iam_role.report.arn
  runtime          = "python3.12"
  architectures    = ["arm64"]
  handler          = "report.handler"
  filename         = data.archive_file.report.output_path
  source_code_hash = data.archive_file.report.output_base64sha256
  memory_size      = 128
  timeout          = 10

  # At most two at once (CM, 08/12). -1 leaves it unreserved, for an account
  # whose concurrency limit cannot spare two.
  reserved_concurrent_executions = var.report_concurrency

  environment {
    variables = {
      TABLE     = aws_dynamodb_table.public_sessions.name
      TOPIC_ARN = aws_sns_topic.reports.arn
      DAILY_CAP = tostring(var.report_daily_cap)
    }
  }

  depends_on = [aws_cloudwatch_log_group.report, aws_iam_role_policy.report]
}

# Closed to everyone but the distribution, as the chat function's URL is.
resource "aws_lambda_function_url" "report" {
  function_name      = aws_lambda_function.report.function_name
  authorization_type = "AWS_IAM"
}

resource "aws_lambda_permission" "report_cloudfront_url" {
  statement_id           = "AllowCloudFrontInvokeFunctionUrl"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.report.function_name
  principal              = "cloudfront.amazonaws.com"
  source_arn             = aws_cloudfront_distribution.edge.arn
  function_url_auth_type = "AWS_IAM"
}

resource "aws_lambda_permission" "report_cloudfront_invoke" {
  statement_id  = "AllowCloudFrontInvokeFunction"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.report.function_name
  principal     = "cloudfront.amazonaws.com"
  source_arn    = aws_cloudfront_distribution.edge.arn
}
