"""The Report endpoint's infrastructure (infra/report.tf, edge.tf): its own role that
reaches only the daily counter and its topic, a URL only CloudFront can call, the
limits CM approved, and no address in the repository or on the page."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INFRA = ROOT / "infra"
REPORT = (INFRA / "report.tf").read_text(encoding="utf-8")
EDGE = (INFRA / "edge.tf").read_text(encoding="utf-8")
VARIABLES = (INFRA / "variables.tf").read_text(encoding="utf-8")

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _block(text, header):
    start = text.index(header)
    return text[start : text.index("\n}\n", start)]


def test_the_role_reaches_only_the_counter_the_topic_and_its_logs():
    policy = _block(REPORT, 'resource "aws_iam_role_policy" "report"')
    actions = re.findall(r"Action\s+=\s+\[([^\]]*)\]", policy)
    assert [a.strip() for a in actions] == [
        '"dynamodb:UpdateItem"',
        '"sns:Publish"',
        '"logs:CreateLogStream", "logs:PutLogEvents"',
    ]
    assert '"dynamodb:LeadingKeys" = ["report-count#*"]' in policy
    assert "aws_dynamodb_table.public_sessions.arn" in policy
    assert "checkpoints" not in policy and "bedrock" not in policy.lower()
    assert "aws_sns_topic.reports.arn" in policy and "alerts" not in policy


def test_the_function_keeps_cms_limits():
    fn = _block(REPORT, 'resource "aws_lambda_function" "report"')
    assert "reserved_concurrent_executions = var.report_concurrency" in fn
    assert "DAILY_CAP = tostring(var.report_daily_cap)" in fn
    assert re.search(r'variable "report_concurrency" \{[^}]*default = 2', VARIABLES, re.S)
    assert re.search(r'variable "report_daily_cap" \{[^}]*default = 30', VARIABLES, re.S)


def test_the_url_is_signed_and_only_the_distribution_may_call_it():
    url = _block(REPORT, 'resource "aws_lambda_function_url" "report"')
    assert 'authorization_type = "AWS_IAM"' in url
    for name in ("report_cloudfront_url", "report_cloudfront_invoke"):
        perm = _block(REPORT, f'resource "aws_lambda_permission" "{name}"')
        assert '"cloudfront.amazonaws.com"' in perm
        assert "source_arn" in perm and "aws_cloudfront_distribution.edge.arn" in perm


def test_the_distribution_routes_report_and_stays_within_five_behaviours():
    (paths,) = re.findall(r"api_paths = \[([^\]]*)\]", EDGE)
    api_paths = re.findall(r'"([^"]+)"', paths)
    assert api_paths == ["/chat", "/ready", "/health"]
    assert EDGE.count('path_pattern             = "/report"') == 1
    assert 'target_origin_id         = "report"' in EDGE
    assert 'origin_id                = "report"' in EDGE
    behaviours = 1 + len(api_paths) + 1  # default, the api paths, /report
    assert behaviours <= 5


def test_no_address_is_in_the_repository_or_on_the_page():
    for path in [*INFRA.glob("*.tf"), INFRA / "report" / "report.py", *(ROOT / "web").iterdir()]:
        if path.name == "terraform.tfvars" or not path.is_file():
            continue
        found = EMAIL.findall(path.read_text(encoding="utf-8"))
        assert found == [], (path.name, found)
    assert "endpoint  = local.report_recipient" in REPORT


def test_a_chat_throttle_mails_the_alert_topic_within_five_minutes():
    alarms = (INFRA / "alarms.tf").read_text(encoding="utf-8")
    alarm = _block(alarms, 'resource "aws_cloudwatch_metric_alarm" "api_throttles"')
    assert 'namespace           = "AWS/Lambda"' in alarm
    assert 'metric_name         = "Throttles"' in alarm
    assert "FunctionName = aws_lambda_function.api.function_name" in alarm
    assert 'statistic           = "Sum"' in alarm and "period              = 300" in alarm
    assert 'comparison_operator = "GreaterThanThreshold"' in alarm
    assert "threshold           = 0" in alarm
    assert 'treat_missing_data = "notBreaching"' in alarm
    assert "alarm_actions      = [aws_sns_topic.alerts.arn]" in alarm


def test_the_page_allows_three_reports_per_conversation():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "const REPORTS_PER_CONVERSATION = 3;" in js
    assert (
        "const REPORT_LIMIT_TITLE = `You've sent ${REPORTS_PER_CONVERSATION} reports in this "
        "conversation, the most allowed.`;" in js
    )
    assert 'const REPORT_LIMIT_HINT = "To report another answer, start a new conversation.";' in js
    assert "REPORT_LIMIT_MESSAGE" not in js
