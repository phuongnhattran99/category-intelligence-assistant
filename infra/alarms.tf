# The intent check on the public function (app/agent/intent.py). It never
# retries, so a failed or timed-out pair asks the user for the period; a long
# Bedrock throttle would ask everyone. Alarm when more than 2% of the turns
# that sent the check in one UTC day failed, on days with at least 20 such
# turns. A day with no "intent" line at all is no breach: few testers use the
# demo in its first week.
#
# One line per turn comes from app/main.py: {"msg": "intent {...}", "intent":
# {"checked": 0|1, "error": 0|1, ...}}. The filters read the "intent" field.
#
# The email subscription waits for the address owner to click the link SNS
# sends after the first apply; until then nothing is delivered.

resource "aws_sns_topic" "alerts" {
  name = "${local.prefix}-alerts"
}

resource "aws_sns_topic_subscription" "alerts_email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

locals {
  intent_namespace = "CategoryIntelligence/${var.environment}"
}

resource "aws_cloudwatch_log_metric_filter" "intent_checked" {
  name           = "${local.prefix}-intent-checked"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ $.intent.checked = 1 }"

  metric_transformation {
    name      = "IntentChecked"
    namespace = local.intent_namespace
    value     = "1"
    unit      = "Count"
  }
}

resource "aws_cloudwatch_log_metric_filter" "intent_error" {
  name           = "${local.prefix}-intent-error"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ $.intent.error = 1 }"

  metric_transformation {
    name      = "IntentErrors"
    namespace = local.intent_namespace
    value     = "1"
    unit      = "Count"
  }
}

resource "aws_cloudwatch_metric_alarm" "intent_error_rate" {
  alarm_name          = "${local.prefix}-intent-error-rate"
  alarm_description   = "More than 2% of the turns that sent the intent check failed in one UTC day (days with 20 or more such turns)."
  comparison_operator = "GreaterThanThreshold"
  threshold           = 2
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  # No line, no data: not a breach.
  treat_missing_data = "notBreaching"
  alarm_actions      = [aws_sns_topic.alerts.arn]
  ok_actions         = [aws_sns_topic.alerts.arn]

  metric_query {
    id          = "rate"
    label       = "Intent check errors, % of checked turns"
    return_data = true
    # Under 20 checked turns the rate is reported as 0: a stray error on a
    # quiet day is no throttle.
    expression = "IF(checked >= 20, 100 * FILL(errors, 0) / checked, 0)"
  }

  metric_query {
    id = "checked"
    metric {
      metric_name = aws_cloudwatch_log_metric_filter.intent_checked.metric_transformation[0].name
      namespace   = local.intent_namespace
      period      = 86400
      stat        = "Sum"
    }
  }

  metric_query {
    id = "errors"
    metric {
      metric_name = aws_cloudwatch_log_metric_filter.intent_error.metric_transformation[0].name
      namespace   = local.intent_namespace
      period      = 86400
      stat        = "Sum"
    }
  }
}

output "alerts_topic_arn" {
  value = aws_sns_topic.alerts.arn
}

# Throttles on the public function (CM, 09/12). The account's concurrency is
# shared by both chat functions, the hourly check and the Report function (the
# quota was raised from 10 to 1,000 on 11/12); a visitor who finds none free
# gets an error. Any
# throttle in five minutes mails the alert topic at once, rather than waiting
# for the evening summary.
resource "aws_cloudwatch_metric_alarm" "api_throttles" {
  alarm_name          = "${aws_lambda_function.api.function_name}-throttles"
  alarm_description   = "${aws_lambda_function.api.function_name} turned requests away (Lambda throttles) in the last 5 minutes."
  namespace           = "AWS/Lambda"
  metric_name         = "Throttles"
  dimensions          = { FunctionName = aws_lambda_function.api.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  comparison_operator = "GreaterThanThreshold"
  threshold           = 0
  # No request, no data point: not a breach.
  treat_missing_data = "notBreaching"
  alarm_actions      = [aws_sns_topic.alerts.arn]
  ok_actions         = [aws_sns_topic.alerts.arn]
}
