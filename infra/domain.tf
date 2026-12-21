# The demo's own address (CM, 12/12): category-intel.<domain>, registered at
# Cloudflare and served by this distribution. Cloudflare holds the name and the
# DNS records, set to "DNS only" so traffic goes straight to CloudFront: WAF
# keeps counting each viewer's own IP, and SSE is not buffered by a second CDN.
#
# Two steps, so nothing waits on a DNS record that is not there yet:
#   1. custom_domain set, custom_domain_attach false: the certificate is
#      requested (us-east-1, where CloudFront reads certificates) and the
#      validation record is printed as an output, to add in Cloudflare.
#   2. custom_domain_attach true: Terraform waits for the certificate to be
#      issued, then adds the name to the distribution. Until a certificate is
#      issued CloudFront refuses the alias, so the distribution keeps its old
#      configuration and the cloudfront.net address keeps working throughout.
#
# The name lives in terraform.tfvars, not in the repository. Empty, nothing here
# exists and the distribution keeps its default certificate.

locals {
  custom_domain = trimspace(var.custom_domain)
  domain_wanted = local.custom_domain != ""
  domain_attach = local.domain_wanted && var.custom_domain_attach
}

resource "aws_acm_certificate" "edge" {
  count             = local.domain_wanted ? 1 : 0
  provider          = aws.edge
  domain_name       = local.custom_domain
  validation_method = "DNS"

  lifecycle {
    create_before_destroy = true
  }
}

# Waits until ACM sees the validation record in Cloudflare and issues the
# certificate (usually minutes). Only in step 2.
resource "aws_acm_certificate_validation" "edge" {
  count           = local.domain_attach ? 1 : 0
  provider        = aws.edge
  certificate_arn = aws_acm_certificate.edge[0].arn

  timeouts {
    create = "30m"
  }
}

# The record to add in Cloudflare, "DNS only". Not a secret: it proves control
# of the name and is public in DNS once added.
output "acm_validation_record" {
  value = local.domain_wanted ? [
    for o in aws_acm_certificate.edge[0].domain_validation_options : {
      name  = o.resource_record_name
      type  = o.resource_record_type
      value = o.resource_record_value
    }
  ] : []
}

output "custom_domain_url" {
  value = local.domain_attach ? "https://${local.custom_domain}" : ""
}
