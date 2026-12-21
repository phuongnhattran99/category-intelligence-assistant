"""Run the week-3 milestone against a running server (week3-plan.md section 2).

Three questions on one thread, the negative control on a new thread, a restart
between the second and the third question, and the checkpoint items' `ttl`.
Each turn goes through POST /chat exactly as a client sends it; the checks read
the SSE events, not the wording of the answers:

  1. each plan covers what spike v6.3 scored (scripts/spike_planner_v6.py: the
     same QUESTIONS and score(), so "passes" means what it meant there; until
     20/11 this was spike v5's scorer, which rejects a gmroi query);
  2. each turn sends an answer that went through the validator gate;
  3. the third question alone, on a new thread, plans nothing with Sofas;
  4. the third question still plans right after the server was restarted -
     /ready reports a new instance id - so the context came from DynamoDB;
  5. every checkpoint item of the thread carries `ttl` as a Number.

Per turn it records, from the moment the request is sent: the plan event, the
answer event and the end of the stream - the three marks of D3 - and the cost
the server reports in its usage event.

Start the server in another terminal with the real provider and DynamoDB state,
on the command line rather than in .env (the test suite reads .env):

    LLM_PROVIDER=bedrock STATE_BACKEND=dynamodb uv run uvicorn app.main:app --port 8000

then:

    uv run python scripts/run_milestone.py --out data/milestone/week3.json

Four turns: about $0.005 of Bedrock, a few MB of Athena, a few dozen DynamoDB
writes. --no-restart skips check 4.

Against the private Lambda function (infra/lambda_private.tf), whose URL takes
only SigV4-signed requests, and where a restart is not ours to make:

    uv run python scripts/run_milestone.py --url "$URL" --sigv4 --no-restart \\
        --out data/milestone/week3-lambda.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import boto3
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from spike_planner import Q1, Q2, Q3  # noqa: E402
from spike_planner_v6 import QUESTIONS, Plan, score  # noqa: E402

from app.agent.graph import (  # noqa: E402
    EMPTY_ANSWER_FALLBACK,
    PLAN_FAILED_ANSWER,
    UNGROUNDED_ANSWER_FALLBACK,
)
from app.config import get_settings  # noqa: E402

TURNS = [("q1", Q1), ("q2", Q2), ("q3", Q3)]
# Answers that went through the gate but say nothing: a turn that ends in one
# of these did not answer, whatever its plan.
FALLBACKS = {EMPTY_ANSWER_FALLBACK, UNGROUNDED_ANSWER_FALLBACK, PLAN_FAILED_ANSWER}
# The figures week3-plan §2 expects each answer to rest on. Reported, not
# checked: the milestone is checked on plans, not on wording.
KEY_FIGURES = {"q1": ["8.6"], "q2": ["30.1", "14.3"], "q3": ["1.0", "0.1"]}


class SigV4(httpx.Auth):
    """Signs every request for a Function URL with AWS_IAM auth: SigV4, service
    "lambda". The body is part of the signature, so httpx reads it first.

    Only Host and Content-Type are signed, with the X-Amz headers botocore adds;
    the other headers httpx sends are left out of SignedHeaders, which SigV4
    allows.
    """

    requires_request_body = True

    def __init__(self, credentials: Any, region: str) -> None:
        self.credentials, self.region = credentials, region

    def auth_flow(self, request: httpx.Request):
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        signed = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers={
                k: v for k, v in request.headers.items() if k.lower() in ("host", "content-type")
            },
        )
        frozen = self.credentials.get_frozen_credentials()
        SigV4Auth(frozen, "lambda", self.region).add_auth(signed)
        for name, value in signed.headers.items():
            request.headers[name] = value
        yield request


def ask(client: httpx.Client, question: str, thread_id: str) -> dict[str, Any]:
    """One turn: every SSE event with the seconds since the request was sent."""
    sent = time.perf_counter()
    events: list[dict[str, Any]] = []
    name = None
    with client.stream(
        "POST", "/chat", json={"question": question, "thread_id": thread_id}
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: ") and name:
                data = json.loads(line.removeprefix("data: "))
                events.append({"event": name, "at": time.perf_counter() - sent, "data": data})
                name = None
    first = {}
    for e in events:
        first.setdefault(e["event"], e)
    return {"question": question, "thread_id": thread_id, "events": events, "first": first}


def planned(row: dict[str, Any]) -> Plan | None:
    """The turn's plan as spike v6 scores it; None when no data was requested.

    The plan event lists the carried queries among the queries, so they are
    scored as part of the plan, which is what coverage needs.
    """
    if row["queries"] is None:
        return None
    return Plan(row["queries"], row["searches"])


def summary(turn: dict[str, Any]) -> dict[str, Any]:
    first = turn["first"]
    plan = first.get("plan", {}).get("data")
    answer = first.get("answer", {}).get("data", {})
    usage = first.get("usage", {}).get("data", {})
    return {
        "plan_kind": plan["kind"] if plan else "none",
        "queries": plan["queries"] if plan and plan["kind"] in ("plan", "documents") else None,
        "searches": plan.get("searches", []) if plan else [],
        "carried": len(plan["carried"]) if plan else 0,
        "answer": answer.get("text", ""),
        # The answer event always carries the key; only the validator sets it.
        # A refusal or a question back arrives with None: not through the gate.
        "gated": "answer" in first and answer.get("ungrounded_count") is not None,
        "fallback": answer.get("text") in FALLBACKS,
        "ungrounded": answer.get("ungrounded_count"),
        "traceability": answer.get("traceability_rate"),
        "error": first.get("error", {}).get("data"),
        "t_plan": first.get("plan", {}).get("at"),
        "t_answer": first.get("answer", {}).get("at"),
        "t_done": first.get("done", {}).get("at"),
        "model_calls": usage.get("model_calls"),
        "cost_usd": usage.get("cost_usd"),
    }


def describe(queries: list[dict[str, Any]] | None) -> str:
    if not queries:
        return "-"
    return "; ".join(
        f"{q['analysis']} {'+'.join(q['categories'])} {q['period_start']}..{q['period_end']}"
        f" vs {q['compare_to']}"
        for q in queries
    )


def seconds(value: float | None) -> str:
    return f"{value:.2f}s" if value is not None else "-"


def ready(client: httpx.Client, timeout_s: float = 5) -> dict[str, Any] | None:
    try:
        response = client.get("/ready", timeout=timeout_s)
        return response.json() if response.status_code == 200 else None
    except httpx.HTTPError:
        return None


def first_ready(client: httpx.Client, limit_s: float = 90) -> tuple[dict[str, Any] | None, float]:
    """Wait for the first /ready, and say how long it took.

    On Lambda the first request can carry a cold start: on 18/11 the init of a
    new image on a new host ran into the 10 s limit, and Lambda ran it again
    inside the request, which then took 6.2 s more. A 5 s timeout gave up on a
    server that was about to answer. The time is reported, not judged.
    """
    started = time.perf_counter()
    while True:
        state = ready(client, timeout_s=limit_s)
        elapsed = time.perf_counter() - started
        if state or elapsed >= limit_s:
            return state, elapsed
        time.sleep(2)


def wait_for_restart(client: httpx.Client, before: str, timeout_s: float = 180) -> str | None:
    print("\n>>> Stop the server (Ctrl+C in its terminal) and start it again with the same")
    print(">>> command. This script waits for /ready to report a new instance.")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = ready(client)
        if state and state.get("instance") and state["instance"] != before:
            return state["instance"]
        time.sleep(1)
    return None


def ttl_check(thread_id: str) -> tuple[bool, str]:
    settings = get_settings()
    items = boto3.client("dynamodb", region_name=settings.aws_region).query(
        TableName=settings.checkpoint_table,
        KeyConditionExpression="PK = :pk",
        ExpressionAttributeValues={":pk": {"S": f"CHECKPOINT_{thread_id}"}},
        ConsistentRead=True,
    )["Items"]
    types = sorted({next(iter(i.get("ttl", {"missing": 0}))) for i in items})
    return bool(items) and types == ["N"], f"{len(items)} items, ttl types {types}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--no-restart", action="store_true")
    parser.add_argument(
        "--sigv4", action="store_true", help="sign requests (a Function URL with AWS_IAM auth)"
    )
    parser.add_argument("--out", type=Path, help="write every event to this JSON file")
    parser.add_argument("--provider", default="bedrock", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    auth = None
    if args.sigv4:
        auth = SigV4(boto3.Session().get_credentials(), get_settings().aws_region)
    client = httpx.Client(base_url=args.url, timeout=httpx.Timeout(120, connect=5), auth=auth)
    state, ready_s = first_ready(client)
    if not state or state.get("provider") != args.provider:
        print(f"server at {args.url} is not ready with provider {args.provider}: {state}")
        return 2
    thread = f"milestone-{time.strftime('%Y%m%d-%H%M%S')}"
    print(
        f"server instance {state['instance']}, first /ready after {ready_s:.2f}s, thread {thread}"
    )

    turns: dict[str, dict[str, Any]] = {}
    restarted = None
    for key, question in TURNS:
        if key == "q3" and not args.no_restart:
            restarted = wait_for_restart(client, state["instance"])
            if restarted is None:
                print("the server did not come back with a new instance; stopping")
                return 1
            print(f"server instance {restarted}")
        turns[key] = ask(client, question, thread)
    turns["nc"] = ask(client, Q3, f"milestone-nc-{uuid.uuid4().hex[:8]}")

    rows = {key: summary(turn) for key, turn in turns.items()}
    checks: list[tuple[str, bool, str]] = []
    for key in ("q1", "q2", "q3"):
        result = score(planned(rows[key]), QUESTIONS[key])
        detail = "; ".join(result.problems) or "covers what spike v6.3 scored"
        checks.append((f"1 {key} plan", result.passed, detail))
    for key in ("q1", "q2", "q3"):
        row = rows[key]
        checks.append(
            (
                f"2 {key} answer through the gate",
                row["gated"] and not row["fallback"] and not row["error"],
                f"{'a fallback, not an answer; ' if row['fallback'] else ''}"
                f"ungrounded figures {row['ungrounded']}, traceability {row['traceability']}",
            )
        )
    nc = score(planned(rows["nc"]), QUESTIONS["nc"])
    checks.append(("3 negative control", nc.passed, f"plan {rows['nc']['plan_kind']}"))
    if args.no_restart:
        checks.append(("4 restart before q3", True, "skipped (--no-restart)"))
    else:
        checks.append(
            (
                "4 restart before q3",
                restarted is not None and checks[2][1],
                f"instance {state['instance']} -> {restarted}; q3 plan passed: {checks[2][1]}",
            )
        )
    ok, detail = ttl_check(thread)
    checks.append(("5 ttl is a Number", ok, detail))

    print("\n| turn | plan | carried | queries | t plan | t answer | t done | calls | cost |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, row in rows.items():
        cost = f"${row['cost_usd']:.5f}" if row["cost_usd"] is not None else "-"
        print(
            f"| {key} | {row['plan_kind']} | {row['carried']} | {describe(row['queries'])} | "
            f"{seconds(row['t_plan'])} | {seconds(row['t_answer'])} | {seconds(row['t_done'])} | "
            f"{row['model_calls']} | {cost} |"
        )
    print("\nanswers:")
    for key, row in rows.items():
        mentioned = [f for f in KEY_FIGURES.get(key, []) if f in row["answer"]]
        print(f"  {key}: {row['answer']}")
        if key in KEY_FIGURES:
            print(f"      key figures mentioned: {mentioned} of {KEY_FIGURES[key]}")
    print("\nchecks:")
    for name, passed, detail in checks:
        print(f"  [{'ok' if passed else 'FAIL'}] {name} - {detail}")
    total = sum(r["cost_usd"] or 0 for r in rows.values())
    print(f"\ntotal cost reported by the server: ${total:.5f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {"thread": thread, "ready_s": ready_s, "turns": turns, "checks": checks}, indent=1
            ),
            encoding="utf-8",
        )
        print(f"events written to {args.out}")
    failed = [name for name, passed, _ in checks if not passed]
    print(f"\n{'PASS' if not failed else f'FAIL: {failed}'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
