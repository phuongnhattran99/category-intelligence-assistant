"""The milestone runner's own judgement: what counts as an answer through the
gate, and how a request to the private Function URL is signed. Offline.

The gate check once counted a refusal as gated: the answer event always has an
`ungrounded_count` key, set to None unless the validator ran. Pinned here.
"""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import botocore.auth
import httpx
from botocore.credentials import Credentials

from app.agent.graph import UNGROUNDED_ANSWER_FALLBACK

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_milestone.py"
spec = importlib.util.spec_from_file_location("run_milestone", SCRIPT)
run_milestone = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_milestone)


def turn(answer_text, ungrounded):
    events = [
        {"event": "start", "at": 0.0, "data": {}},
        {
            "event": "answer",
            "at": 1.0,
            "data": {
                "text": answer_text,
                "traceability_rate": None,
                "ungrounded_count": ungrounded,
            },
        },
        {"event": "done", "at": 1.5, "data": {}},
    ]
    return {"events": events, "first": {e["event"]: e for e in events}}


class TestGate:
    def test_a_validated_answer_is_gated(self):
        row = run_milestone.summary(turn("Sofas fell 8.6%.", 0))
        assert row["gated"] is True and row["fallback"] is False

    def test_a_refusal_is_not_gated(self):
        row = run_milestone.summary(turn("That is outside what this assistant covers.", None))
        assert row["gated"] is False

    def test_a_fallback_is_gated_but_is_not_an_answer(self):
        row = run_milestone.summary(turn(UNGROUNDED_ANSWER_FALLBACK, 1))
        assert row["gated"] is True and row["fallback"] is True


SOFAS_Q4 = {
    "categories": ["Sofas"],
    "period_start": "2025-10-01",
    "period_end": "2025-12-31",
    "compare_to": "same_period_last_year",
}


def plan_turn(kind, queries, searches=()):
    plan = {"kind": kind, "queries": queries, "carried": [], "searches": list(searches)}
    events = [{"event": "plan", "at": 0.5, "data": plan}]
    return {"events": events, "first": {"plan": events[0]}}


class TestPlanScore:
    """Scored as spike v6.3 scored: a GMROI query next to the needed one passes."""

    def score(self, key, turn):
        row = run_milestone.summary(turn)
        return run_milestone.score(run_milestone.planned(row), run_milestone.QUESTIONS[key])

    def test_q2_with_an_extra_gmroi_query_passes(self):
        queries = [
            {"analysis": "inventory_health", **SOFAS_Q4},
            {"analysis": "gmroi", **SOFAS_Q4},
            {"analysis": "category_summary", **SOFAS_Q4},
        ]
        assert self.score("q2", plan_turn("plan", queries)).passed

    def test_a_10k_search_in_a_data_question_fails(self):
        queries = [{"analysis": "category_summary", **SOFAS_Q4}]
        result = self.score("q1", plan_turn("documents", queries, ["sofa demand"]))
        assert not result.passed and "10-K search in a data question" in result.problems

    def test_a_question_back_is_no_plan(self):
        assert run_milestone.planned(run_milestone.summary(plan_turn("clarify", []))) is None
        assert self.score("nc", plan_turn("clarify", [])).passed


class TestSigV4:
    URL = "https://abc123.lambda-url.us-west-2.on.aws/chat"

    def sign(self, request):
        auth = run_milestone.SigV4(Credentials("test-key-id", "test-key"), "us-west-2")
        return next(auth.auth_flow(request))

    def test_signed_for_lambda_in_the_region(self):
        signed = self.sign(httpx.Request("POST", self.URL, json={"question": "Why?"}))
        authorization = signed.headers["authorization"]
        assert authorization.startswith("AWS4-HMAC-SHA256 Credential=test-key-id/")
        assert "/us-west-2/lambda/aws4_request" in authorization
        assert "SignedHeaders=content-type;host;x-amz-date" in authorization
        assert signed.headers["x-amz-date"]

    def test_the_body_is_part_of_the_signature(self, monkeypatch):
        # One fixed clock for both, so only the body differs between them.
        moment = datetime(2026, 11, 18, 0, 0, tzinfo=UTC)
        monkeypatch.setattr(botocore.auth, "get_current_datetime", lambda: moment)
        one = self.sign(httpx.Request("POST", self.URL, json={"question": "a"}))
        same = self.sign(httpx.Request("POST", self.URL, json={"question": "a"}))
        two = self.sign(httpx.Request("POST", self.URL, json={"question": "b"}))
        assert one.headers["authorization"] == same.headers["authorization"]
        assert one.headers["authorization"] != two.headers["authorization"]


class TestFirstReady:
    def client(self, statuses):
        replies = iter(statuses)

        def handler(request):
            status = next(replies)
            body = {"status": "ready", "provider": "bedrock", "instance": "i1"}
            return httpx.Response(status, json=body if status == 200 else {})

        return httpx.Client(base_url="https://x", transport=httpx.MockTransport(handler))

    def test_waits_through_a_cold_start(self, monkeypatch):
        monkeypatch.setattr(run_milestone.time, "sleep", lambda s: None)
        state, _ = run_milestone.first_ready(self.client([502, 503, 200]), limit_s=60)
        assert state == {"status": "ready", "provider": "bedrock", "instance": "i1"}

    def test_gives_up_at_the_limit(self, monkeypatch):
        monkeypatch.setattr(run_milestone.time, "sleep", lambda s: None)
        state, elapsed = run_milestone.first_ready(self.client([503] * 1000), limit_s=0.05)
        assert state is None and elapsed >= 0.05
