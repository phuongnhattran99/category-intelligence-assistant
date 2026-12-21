# An alarm when a function's `live` alias cannot start: the function is not
# Active, or the image digest it runs is no longer in the repository (06/12,
# State Inactive, reason ImageDeleted). A small Lambda checks both functions
# every hour and publishes LiveNotReady = 0 or 1 per function
# (infra/checks/live_image.py). The alarm also fires when no data point
# arrives: a check that did not run proves nothing. It mails the same topic
# as the intent alarm (alarms.tf).

locals {
  live_check_name      = "${local.prefix}-live-check"
  live_check_functions = [aws_lambda_function.api.function_name, aws_lambda_function.api_private.function_name]
}

# Built at plan time under .terraform/, which git ignores, like the providers.
data "archive_file" "live_check" {
  type        = "zip"
  source_file = "${path.module}/checks/live_image.py"
  output_path = "${path.module}/.terraform/live_image.zip"
}

resource "aws_cloudwatch_log_group" "live_check" {
  name              = "/aws/lambda/${local.live_check_name}"
  retention_in_days = 14
}

resource "aws_iam_role" "live_check" {
  name = local.live_check_name

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "live_check" {
  name = local.live_check_name
  role = aws_iam_role.live_check.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "ReadTheTwoFunctions"
        Effect = "Allow"
        Action = ["lambda:GetFunction"]
        Resource = flatten([for f in [aws_lambda_function.api, aws_lambda_function.api_private] : [
          f.arn, "${f.arn}:*",
        ]])
      },
      {
        Sid      = "FindTheImage"
        Effect   = "Allow"
        Action   = ["ecr:DescribeImages"]
        Resource = aws_ecr_repository.app.arn
      },
      {
        Sid      = "PublishTheMetric"
        Effect   = "Allow"
        Action   = ["cloudwatch:PutMetricData"]
        Resource = "*"
        Condition = {
          StringEquals = { "cloudwatch:namespace" = local.intent_namespace }
        }
      },
      {
        Sid      = "WriteOwnLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.live_check.arn}:*"
      },
    ]
  })
}

resource "aws_lambda_function" "live_check" {
  function_name    = local.live_check_name
  role             = aws_iam_role.live_check.arn
  runtime          = "python3.12"
  architectures    = ["arm64"]
  handler          = "live_image.handler"
  filename         = data.archive_file.live_check.output_path
  source_code_hash = data.archive_file.live_check.output_base64sha256
  memory_size      = 128
  timeout          = 30

  environment {
    variables = {
      REPOSITORY       = aws_ecr_repository.app.name
      FUNCTIONS        = join(",", local.live_check_functions)
      METRIC_NAMESPACE = local.intent_namespace
    }
  }

  depends_on = [aws_cloudwatch_log_group.live_check, aws_iam_role_policy.live_check]
}

resource "aws_cloudwatch_event_rule" "live_check" {
  name                = local.live_check_name
  description         = "Check every hour that each function's live alias can start."
  schedule_expression = "rate(1 hour)"
}

resource "aws_cloudwatch_event_target" "live_check" {
  rule = aws_cloudwatch_event_rule.live_check.name
  arn  = aws_lambda_function.live_check.arn
}

resource "aws_lambda_permission" "live_check" {
  statement_id  = "AllowHourlyRule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.live_check.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.live_check.arn
}

resource "aws_cloudwatch_metric_alarm" "live_not_ready" {
  for_each = toset(local.live_check_functions)

  alarm_name          = "${each.value}-live-not-ready"
  alarm_description   = "${each.value}:live is not Active, or its image is no longer in ECR, or the hourly check did not run."
  namespace           = local.intent_namespace
  metric_name         = "LiveNotReady"
  dimensions          = { FunctionName = each.value }
  statistic           = "Maximum"
  period              = 3600
  evaluation_periods  = 2
  datapoints_to_alarm = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = 1
  # Two hours with no data point means the check stopped: alarm.
  treat_missing_data = "breaching"
  alarm_actions      = [aws_sns_topic.alerts.arn]
  ok_actions         = [aws_sns_topic.alerts.arn]
}
