"""Images a function runs, a measurement's control and frozen releases are kept
whatever their age: each tag that keeps an image has a rule ahead of the count."""

import re
from pathlib import Path

LAMBDA = (Path(__file__).resolve().parents[1] / "infra" / "lambda.tf").read_text(encoding="utf-8")


def _policy():
    start = LAMBDA.index('resource "aws_ecr_lifecycle_policy" "app"')
    return LAMBDA[start : LAMBDA.index("\n}\n", start)]


def test_the_three_kept_tags():
    (tags,) = re.findall(r"ecr_keep_tags = \[(.*?)\]", LAMBDA)
    assert re.findall(r'"([^"]+)"', tags) == ["live-*", "control-*", "frozen-*"]


def test_each_kept_tag_has_a_rule_of_its_own():
    policy = _policy()
    assert "for i, pattern in local.ecr_keep_tags" in policy
    assert "tagPatternList = [pattern]" in policy
    assert "tagPrefixList" not in policy


def test_the_count_comes_last_and_counts_every_image():
    policy = _policy()
    assert "rulePriority = length(local.ecr_keep_tags) + 1" in policy
    assert policy.count('tagStatus   = "any"') == 1
    assert policy.index('tagStatus      = "tagged"') < policy.index('tagStatus   = "any"')
