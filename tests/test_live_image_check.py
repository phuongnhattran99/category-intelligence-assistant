"""The hourly check: 1 when a function's live alias is not Active or its image is gone."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "live_image", ROOT / "infra" / "checks" / "live_image.py"
)
live_image = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(live_image)

DIGEST = "sha256:" + "a" * 64


class ImageNotFound(Exception):
    pass


class FakeEcr:
    class exceptions:
        ImageNotFoundException = ImageNotFound

    def __init__(self, digests):
        self.digests = set(digests)
        self.asked = []

    def describe_images(self, repositoryName, imageIds):
        self.asked.append((repositoryName, imageIds))
        if imageIds[0]["imageDigest"] not in self.digests:
            raise ImageNotFound()
        return {"imageDetails": [{"imageDigest": imageIds[0]["imageDigest"]}]}


class FakeLambda:
    def __init__(self, state, reason="", resolved=f"repo/images@{DIGEST}"):
        self.state, self.reason, self.resolved = state, reason, resolved
        self.asked = []

    def get_function(self, FunctionName, Qualifier):
        self.asked.append((FunctionName, Qualifier))
        return {
            "Configuration": {"State": self.state, "StateReasonCode": self.reason},
            "Code": {"ResolvedImageUri": self.resolved},
        }


class FakeCloudWatch:
    def __init__(self):
        self.sent = []

    def put_metric_data(self, Namespace, MetricData):
        self.sent.append((Namespace, MetricData))


@pytest.mark.parametrize(
    ("state", "reason", "digests", "not_ready"),
    [
        ("Active", "", [DIGEST], 0),
        ("Inactive", "ImageDeleted", [], 1),
        ("Inactive", "Idle", [DIGEST], 1),
        ("Active", "", [], 1),
        ("Failed", "ImageAccessDenied", [DIGEST], 1),
    ],
)
def test_ready_only_when_active_and_the_image_is_there(state, reason, digests, not_ready):
    lam, ecr = FakeLambda(state, reason), FakeEcr(digests)
    got = live_image.check_function(lam, ecr, "ci-dev-images", "ci-dev-api")
    assert got["not_ready"] == not_ready and got["state"] == state and got["digest"] == DIGEST
    assert lam.asked == [("ci-dev-api", "live")]
    assert ecr.asked == [("ci-dev-images", [{"imageDigest": DIGEST}])]


def test_no_digest_is_not_ready():
    got = live_image.check_function(FakeLambda("Active", resolved=""), FakeEcr([]), "r", "f")
    assert got["not_ready"] == 1 and got["image_found"] is False


def test_one_data_point_per_function():
    cw = FakeCloudWatch()
    live_image.publish(cw, [{"function": "a", "not_ready": 0}, {"function": "b", "not_ready": 1}])
    ((namespace, data),) = cw.sent
    assert namespace == live_image.NAMESPACE
    assert [(d["Dimensions"][0]["Value"], d["Value"], d["MetricName"]) for d in data] == [
        ("a", 0, "LiveNotReady"),
        ("b", 1, "LiveNotReady"),
    ]


def test_the_alarm_watches_both_functions_and_a_check_that_did_not_run():
    tf = (ROOT / "infra" / "live_check.tf").read_text(encoding="utf-8")
    assert (
        "aws_lambda_function.api.function_name, aws_lambda_function.api_private.function_name" in tf
    )
    assert 'treat_missing_data = "breaching"' in tf
    assert 'schedule_expression = "rate(1 hour)"' in tf
    assert "alarm_actions      = [aws_sns_topic.alerts.arn]" in tf
    assert 'metric_name         = "LiveNotReady"' in tf
