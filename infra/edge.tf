# The public edge (week5-plan §5): CloudFront in front of the public function
# and of a static site, with WAF, and the function's URL closed to everyone but
# this distribution (origin access control). Spec §3.1: WAF cannot attach to a
# Lambda Function URL, so CloudFront is the only place a rate limit can live.
#
#   /*                    -> S3 bucket "web" (private, OAC type s3)
#   /chat /ready /health  -> ci-dev-api:live (AWS_IAM URL, OAC type lambda)
#   /report               -> ci-dev-report (AWS_IAM URL, OAC type lambda; report.tf)
#
# Kept inside the limits of the CloudFront flat-rate Free plan (week5-plan
# §5.2), so var.cloudfront_plan can move between "free" and "payg" in one apply:
# AWS managed cache and origin request policies only, five cache behaviours,
# two WAF rules, no custom rule group, no logging configuration.
#
# Through OAC, a POST or PUT must carry the SHA-256 of its body in
# x-amz-content-sha256; Lambda does not accept unsigned payloads. The browser
# page computes it (week5-plan §6).

provider "aws" {
  alias  = "edge"
  region = var.edge_region
  default_tags {
    tags = {
      Project     = "category-intelligence"
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

# ---------------------------------------------------------------------------
# Static site
# ---------------------------------------------------------------------------

resource "aws_s3_bucket" "web" {
  bucket = "${local.prefix}-web-${data.aws_caller_identity.current.account_id}"

  # The site is build output from web/ in the repository; nothing in it is
  # unique to the bucket.
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "web" {
  bucket                  = aws_s3_bucket.web.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "web" {
  bucket = aws_s3_bucket.web.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_policy" "web" {
  bucket = aws_s3_bucket.web.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "ReadThroughThisDistributionOnly"
        Effect    = "Allow"
        Principal = { Service = "cloudfront.amazonaws.com" }
        Action    = "s3:GetObject"
        Resource  = "${aws_s3_bucket.web.arn}/*"
        Condition = {
          StringEquals = { "AWS:SourceArn" = aws_cloudfront_distribution.edge.arn }
        }
      },
      {
        Sid       = "DenyNonTLSRequests"
        Effect    = "Deny"
        Principal = "*"
        Action    = "s3:*"
        Resource  = [aws_s3_bucket.web.arn, "${aws_s3_bucket.web.arn}/*"]
        Condition = { Bool = { "aws:SecureTransport" = "false" } }
      },
    ]
  })

  depends_on = [aws_s3_bucket_public_access_block.web]
}

# The site's files are not Terraform's: scripts/deploy_web.py uploads web/
# (index.html, app.js, styles.css) with `Cache-Control: no-cache`. The
# placeholder page that stood here until 27/11 was taken out of state with
# `terraform state rm`, so removing it deleted nothing from the bucket.

# ---------------------------------------------------------------------------
# Origin access control
# ---------------------------------------------------------------------------

resource "aws_cloudfront_origin_access_control" "web" {
  name                              = "${local.prefix}-web"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

resource "aws_cloudfront_origin_access_control" "api" {
  name                              = "${local.prefix}-api"
  origin_access_control_origin_type = "lambda"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

# The two statements CloudFront needs on the alias the URL hangs off. They are
# not the two public statements spec §8 forbids declaring: those have principal
# "*" and are added by the provider while the URL is NONE. These name
# cloudfront.amazonaws.com and only this distribution.
resource "aws_lambda_permission" "cloudfront_url" {
  statement_id           = "AllowCloudFrontInvokeFunctionUrl"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  qualifier              = aws_lambda_alias.live.name
  principal              = "cloudfront.amazonaws.com"
  source_arn             = aws_cloudfront_distribution.edge.arn
  function_url_auth_type = "AWS_IAM"
}

resource "aws_lambda_permission" "cloudfront_invoke" {
  statement_id  = "AllowCloudFrontInvokeFunction"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.api.function_name
  qualifier     = aws_lambda_alias.live.name
  principal     = "cloudfront.amazonaws.com"
  source_arn    = aws_cloudfront_distribution.edge.arn
}

# ---------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------

data "aws_cloudfront_cache_policy" "optimized" {
  name = "Managed-CachingOptimized"
}

data "aws_cloudfront_cache_policy" "disabled" {
  name = "Managed-CachingDisabled"
}

# Everything the viewer sent except Host: the function URL answers only to its
# own host name.
data "aws_cloudfront_origin_request_policy" "all_but_host" {
  name = "Managed-AllViewerExceptHostHeader"
}

locals {
  api_domain = trimsuffix(trimprefix(aws_lambda_function_url.api.function_url, "https://"), "/")

  # Three behaviours here, /report below, plus the default: the Free plan's
  # limit is five. /spike, kept for the SSE measurement of week5-plan §5.3,
  # gave its place to /report (08/12).
  api_paths = ["/chat", "/ready", "/health"]

  report_domain = trimsuffix(trimprefix(aws_lambda_function_url.report.function_url, "https://"), "/")
}

resource "aws_cloudfront_distribution" "edge" {
  enabled             = true
  comment             = "${local.prefix} public edge"
  default_root_object = "index.html"
  http_version        = "http2and3"
  is_ipv6_enabled     = true
  web_acl_id          = aws_wafv2_web_acl.edge.arn

  # The demo's own name once its certificate is issued (domain.tf).
  aliases = local.domain_attach ? [local.custom_domain] : []

  origin {
    origin_id                = "web"
    domain_name              = aws_s3_bucket.web.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.web.id
  }

  origin {
    origin_id                = "api"
    domain_name              = local.api_domain
    origin_access_control_id = aws_cloudfront_origin_access_control.api.id

    custom_origin_config {
      http_port              = 80
      https_port             = 443
      origin_protocol_policy = "https-only"
      origin_ssl_protocols   = ["TLSv1.2"]
    }
  }

  # The Report function (report.tf), signed by the same origin access control.
  origin {
    origin_id                = "report"
    domain_name              = local.report_domain
    origin_access_control_id = aws_cloudfront_origin_access_control.api.id

    custom_origin_config {
      http_port              = 80
      https_port             = 443
      origin_protocol_policy = "https-only"
      origin_ssl_protocols   = ["TLSv1.2"]
    }
  }

  default_cache_behavior {
    target_origin_id       = "web"
    viewer_protocol_policy = "redirect-to-https"
    allowed_methods        = ["GET", "HEAD"]
    cached_methods         = ["GET", "HEAD"]
    cache_policy_id        = data.aws_cloudfront_cache_policy.optimized.id
    compress               = true
  }

  dynamic "ordered_cache_behavior" {
    for_each = local.api_paths
    content {
      path_pattern             = ordered_cache_behavior.value
      target_origin_id         = "api"
      viewer_protocol_policy   = "https-only"
      allowed_methods          = ["DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"]
      cached_methods           = ["GET", "HEAD"]
      cache_policy_id          = data.aws_cloudfront_cache_policy.disabled.id
      origin_request_policy_id = data.aws_cloudfront_origin_request_policy.all_but_host.id

      # One of the two places SSE could be buffered (week5-plan §5.3).
      compress = false
    }
  }

  ordered_cache_behavior {
    path_pattern             = "/report"
    target_origin_id         = "report"
    viewer_protocol_policy   = "https-only"
    allowed_methods          = ["DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"]
    cached_methods           = ["GET", "HEAD"]
    cache_policy_id          = data.aws_cloudfront_cache_policy.disabled.id
    origin_request_policy_id = data.aws_cloudfront_origin_request_policy.all_but_host.id
    compress                 = false
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  # Default *.cloudfront.net certificate until the custom name is attached;
  # then the ACM certificate, SNI only (no dedicated IP, no extra cost).
  viewer_certificate {
    cloudfront_default_certificate = !local.domain_attach
    acm_certificate_arn            = local.domain_attach ? aws_acm_certificate_validation.edge[0].certificate_arn : null
    ssl_support_method             = local.domain_attach ? "sni-only" : null
    minimum_protocol_version       = local.domain_attach ? "TLSv1.2_2021" : null
  }
}

# ---------------------------------------------------------------------------
# WAF — scope CLOUDFRONT, which lives in us-east-1
# ---------------------------------------------------------------------------

resource "aws_wafv2_web_acl" "edge" {
  provider = aws.edge
  name     = "${local.prefix}-edge"
  scope    = "CLOUDFRONT"

  default_action {
    allow {}
  }

  # Every request from one IP counts, not only /chat. The first version had a
  # scope-down on the URI path /chat, and the Free plan refused the web ACL on
  # 26/11 ("not eligible for this subscription tier"); matching URI paths is a
  # Business-tier WAF feature. Rule decided beforehand (week5-plan §5.2): stay
  # on Free with a higher limit, because one page load is 6-8 requests. Money
  # is held by the daily cost cap in code, not here.
  rule {
    name     = "RateLimit"
    priority = 0

    action {
      block {}
    }

    statement {
      rate_based_statement {
        limit                 = var.rate_limit
        evaluation_window_sec = 300
        aggregate_key_type    = "IP"
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "${local.prefix}-rate-limit"
      sampled_requests_enabled   = true
    }
  }

  rule {
    name     = "IpReputation"
    priority = 1

    override_action {
      none {}
    }

    statement {
      managed_rule_group_statement {
        vendor_name = "AWS"
        name        = "AWSManagedRulesAmazonIpReputationList"
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "${local.prefix}-ip-reputation"
      sampled_requests_enabled   = true
    }
  }

  visibility_config {
    cloudwatch_metrics_enabled = true
    metric_name                = "${local.prefix}-edge"
    sampled_requests_enabled   = true
  }
}

# ---------------------------------------------------------------------------
# Pricing plan (week5-plan §5.2, decided 25/11)
#
# "free": the flat-rate Free plan, $0 for CloudFront and WAF. "payg": no plan,
# WAF billed by the hour (~$7/month). Free cancels at once when destroyed, so
# moving to payg is one apply and changes neither the distribution nor the URL.
# While the plan is on, a change that replaces the web ACL or deletes the
# distribution fails: move to payg first.
# ---------------------------------------------------------------------------

resource "aws_pricingplanmanager_subscription" "edge" {
  count    = var.cloudfront_plan == "free" ? 1 : 0
  provider = aws.edge

  plan_family = "CloudFront"
  plan_tier   = "FREE"
  resource_arns = [
    aws_cloudfront_distribution.edge.arn,
    aws_wafv2_web_acl.edge.arn,
  ]
}

output "cloudfront_url" {
  value = "https://${aws_cloudfront_distribution.edge.domain_name}"
}

output "web_bucket" {
  value = aws_s3_bucket.web.id
}
