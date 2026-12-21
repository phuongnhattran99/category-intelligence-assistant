"""The demo's own address (infra/domain.tf): the certificate in us-east-1, two
steps so nothing waits on a missing DNS record, the default certificate kept
until the name is attached, and no domain name in the repository."""

import re
from pathlib import Path

INFRA = Path(__file__).resolve().parents[1] / "infra"
DOMAIN = (INFRA / "domain.tf").read_text(encoding="utf-8")
EDGE = (INFRA / "edge.tf").read_text(encoding="utf-8")
VARIABLES = (INFRA / "variables.tf").read_text(encoding="utf-8")


def _block(text, header):
    start = text.index(header)
    return text[start : text.index("\n}\n", start)]


def test_by_default_nothing_changes():
    assert re.search(r'variable "custom_domain" \{[^}]*default = ""', VARIABLES, re.S)
    assert re.search(r'variable "custom_domain_attach" \{.*?default = false', VARIABLES, re.S)
    cert = _block(DOMAIN, 'resource "aws_acm_certificate" "edge"')
    assert "count             = local.domain_wanted ? 1 : 0" in cert


def test_the_certificate_lives_where_cloudfront_reads_it():
    cert = _block(DOMAIN, 'resource "aws_acm_certificate" "edge"')
    assert "provider          = aws.edge" in cert
    assert 'validation_method = "DNS"' in cert
    assert "create_before_destroy = true" in cert


def test_the_wait_and_the_alias_only_come_in_step_two():
    validation = _block(DOMAIN, 'resource "aws_acm_certificate_validation" "edge"')
    assert "count           = local.domain_attach ? 1 : 0" in validation
    assert "aliases = local.domain_attach ? [local.custom_domain] : []" in EDGE
    assert "local.domain_attach = " not in DOMAIN  # derived, not set directly
    assert "domain_attach = local.domain_wanted && var.custom_domain_attach" in DOMAIN


def test_the_distribution_keeps_its_default_certificate_until_attached():
    cert = EDGE[EDGE.index("viewer_certificate {") :]
    cert = cert[: cert.index("}")]
    assert "cloudfront_default_certificate = !local.domain_attach" in cert
    assert "aws_acm_certificate_validation.edge[0].certificate_arn" in cert
    assert 'ssl_support_method             = local.domain_attach ? "sni-only" : null' in cert
    assert '"TLSv1.2_2021"' in cert


def test_no_domain_name_is_written_in_the_repository():
    # The name is set in terraform.tfvars. A quoted host on a personal-domain
    # TLD in any .tf file would mean it leaked into the repository.
    for path in INFRA.glob("*.tf"):
        text = path.read_text(encoding="utf-8")
        assert "tranphuong" not in text.lower(), path.name
        found = re.findall(r'"[^"\n]*[a-z0-9-]\.(?:dev|app|me|io|ai)"', text)
        assert found == [], (path.name, found)
