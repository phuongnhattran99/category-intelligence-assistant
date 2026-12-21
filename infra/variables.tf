variable "environment" {
  type    = string
  default = "dev"
  validation {
    condition     = contains(["dev", "prod"], var.environment)
    error_message = "environment must be dev or prod."
  }
}

# Infrastructure region. Oregon, not Singapore: the Bedrock catalogue is the
# deciding factor, not proximity to the developer. gpt-oss has no cross-Region
# inference profile and is in-Region only in us-west-2 and ap-southeast-2, and
# Bedrock Rerank is absent from ap-southeast-1 entirely. The extra ~150ms of
# round trip is a few percent of a multi-second streamed answer, and CloudFront
# terminates near the viewer anyway.
variable "aws_region" {
  type    = string
  default = "us-west-2"
}

# Model region, kept separate from the infrastructure region because the
# Bedrock catalogue differs by region. This project has already lost time to
# assuming otherwise with Titan Embeddings. The separation is what made the
# move out of Singapore a one-line change rather than a redesign.
variable "bedrock_region" {
  type    = string
  default = "us-west-2"
}

variable "llm_provider" {
  type    = string
  default = "fake"
  validation {
    condition     = contains(["fake", "bedrock", "openai_compat"], var.llm_provider)
    error_message = "llm_provider must be fake, bedrock or openai_compat."
  }
}

// gpt-oss is in-Region in us-west-2 and needs no inference profile prefix. The
// frontier GPT models are not entitled to this account, so one of them as the
// default would publish an uncallable model id into Parameter Store.
variable "llm_model_id" {
  type    = string
  default = "openai.gpt-oss-120b-1:0"
}

# The 10-K embedding model, through the US inference profile. The image does
# not read this variable: it uses the same default in app/config.py
# (embed_model_id). It is here for the public role, which may call only the
# models the image calls (public_state.tf); a test keeps the two equal.
variable "embed_model_id" {
  type    = string
  default = "us.cohere.embed-v4:0"
}

# The runtime that assumes the application role. The week-1 streaming spike
# chose Lambda (lambda.tf). It stays a variable because the same image also
# runs on ECS, so moving there starts with this one value.
variable "app_runtime_principal" {
  type    = string
  default = "lambda.amazonaws.com"
}

# The image the function runs: the short SHA of the commit it was built from.
# Empty by default so that `apply -target=aws_ecr_repository.app` works before
# any image exists. The function's precondition refuses an empty tag, so a
# plan that would deploy an unnamed image fails instead of guessing.
variable "image_tag" {
  type    = string
  default = ""
}

# The image of the private function (lambda_private.tf). Empty means the same
# tag as image_tag. Set it to try a new image behind IAM auth first, while the
# public URL keeps the image it runs.
variable "private_image_tag" {
  type    = string
  default = ""
}

# Athena bills per byte scanned. 1 GiB is far above anything this dataset needs
# and far below anything that could produce a surprising bill.
variable "athena_bytes_scanned_cutoff" {
  type    = number
  default = 1073741824
}

variable "monthly_budget_usd" {
  type    = string
  default = "20"
}

variable "credit_budget_usd" {
  type    = string
  default = "200"
}

variable "budget_alert_thresholds" {
  type    = list(number)
  default = [50, 80, 100]
}

variable "alert_email" {
  type        = string
  description = "Where budget alarms are sent. No default: an unset alert address is a silent failure."
}

# The public function's model (lambda.tf). "fake" until the edge protections
# are checked on it (week5-plan §5.4); back to "fake" is the off switch.
variable "demo_provider" {
  type    = string
  default = "fake"
  validation {
    condition     = contains(["fake", "bedrock"], var.demo_provider)
    error_message = "demo_provider must be fake or bedrock."
  }
}

# The demo's spend cap per UTC day, in USD (week5-plan Q3 and D4): $1 is about
# 2,400 turns at $0.0004. Checked on fake with a tiny cap before the real model
# goes on (§5.4): -var='daily_cost_cap_usd=0.000001'.
variable "daily_cost_cap_usd" {
  type    = number
  default = 1
  validation {
    condition     = var.daily_cost_cap_usd > 0
    error_message = "daily_cost_cap_usd must be above 0."
  }
}

# CloudFront pricing (edge.tf, week5-plan §5.2): "free" subscribes the
# distribution and its web ACL to the flat-rate Free plan; "payg" leaves them
# on pay-as-you-go. One apply moves between the two.
variable "cloudfront_plan" {
  type    = string
  default = "free"
  validation {
    condition     = contains(["free", "payg"], var.cloudfront_plan)
    error_message = "cloudfront_plan must be free or payg."
  }
}

# Requests per IP per 5 minutes, any path, before WAF blocks. 50 on /chat was
# decided 25/11; the Free plan refused the /chat scope-down on 26/11, so the
# limit covers every request and is higher (week5-plan §5.2). WAF applies it
# approximately.
variable "rate_limit" {
  type    = number
  default = 150
}

# Third region variable: WAF for CloudFront (scope CLOUDFRONT) and the pricing
# plan live in us-east-1, whatever the infrastructure region. Same reason as
# the other two: one value per region constraint.
variable "edge_region" {
  type    = string
  default = "us-east-1"
}

# The Report button (report.tf). Where reports are mailed: set it in
# terraform.tfvars, never in the repository; empty sends them to alert_email.
variable "report_email" {
  type    = string
  default = ""
}

# Reports mailed per UTC day before the page says reports are closed (CM, 08/12).
variable "report_daily_cap" {
  type    = number
  default = 30
  validation {
    condition     = var.report_daily_cap >= 1
    error_message = "report_daily_cap must be at least 1."
  }
}

# Report functions running at once (CM, 08/12: two). -1 leaves the function
# unreserved, for an account whose concurrency limit cannot spare two.
variable "report_concurrency" {
  type    = number
  default = 2
  validation {
    condition     = var.report_concurrency == -1 || var.report_concurrency >= 1
    error_message = "report_concurrency must be -1 or at least 1."
  }
}

# The demo's own name (domain.tf), e.g. category-intel.<domain>. Set it in
# terraform.tfvars, not in the repository. Empty: no certificate, no alias.
variable "custom_domain" {
  type    = string
  default = ""
}

# Step 2 of domain.tf: attach the name once its validation record is in DNS.
variable "custom_domain_attach" {
  type    = bool
  default = false
  validation {
    condition     = !var.custom_domain_attach || trimspace(var.custom_domain) != ""
    error_message = "custom_domain_attach needs custom_domain."
  }
}
