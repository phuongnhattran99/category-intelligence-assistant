"""Run the week-4 golden set through /chat and write the results file the CI gate reads.

    uv run python -m eval.run --target private --url "$URL" --out eval/results/latest.json
    uv run python -m eval.run --target local --ids A01,D04 --out data/eval/try.json

Each conversation goes to /chat on a new thread, one turn after another, and
is scored by eval/score.py from the SSE events. Sequential: the account's
quotas (Embed v4 20 a minute, gpt-oss 100 a minute) are shared with the app.

The file records what was measured, so the gate can tell whether it still
describes the code (week4-plan §9): the image tag of the private function
(the short SHA of the commit it was built from), HEAD and its app/ tree, and
whether the working tree was clean. `--target local` results are for trying
things on the Mac; the gate refuses them, and latency is only compared between
runs on the same target.

About 133 turns: roughly $0.15 of Bedrock and 15-20 minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden" / "week4.jsonl"
ANSWERS = ROOT / "eval" / "golden" / "week4_answers.json"
PHRASES = ROOT / "eval" / "golden" / "week4_phrases.json"
WANDS = ROOT / "eval" / "results" / "wands-week4.json"
PRIVATE_FUNCTION = "ci-dev-api-private"
# The retrieval the app runs (D4 b, D5): Cohere, dense only, no rerank.
APP_RETRIEVAL = "cohere-vector"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def provenance(target: str, function: str) -> dict[str, Any]:
    status = git("status", "--porcelain", "--untracked-files=no")
    meta: dict[str, Any] = {
        "target": target,
        "head": git("rev-parse", "HEAD"),
        "app_tree": git("rev-parse", "HEAD:app"),
        "clean": status == "",
        "dirty_files": status.splitlines()[:20],
        "ran_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if target == "private":
        import boto3

        lam = boto3.client("lambda")
        config = lam.get_function(FunctionName=function, Qualifier="live")
        image = config["Code"].get("ImageUri", "")
        env = config["Configuration"].get("Environment", {}).get("Variables", {})
        meta["image_tag"] = image.rsplit(":", 1)[-1] if ":" in image else None
        # Only what describes the model; the environment also names buckets.
        meta["model"] = env.get("LLM_MODEL_ID")
        meta["reasoning_effort"] = {
            "plan": env.get("PLAN_REASONING_EFFORT", "low (app default)"),
            "answer": env.get("ANSWER_REASONING_EFFORT", "low (app default)"),
        }
    else:
        meta["image_tag"] = None
    return meta


def image_matches(meta: dict[str, Any]) -> bool:
    """The function's image was built from a commit with HEAD's app/ tree."""
    tag = meta.get("image_tag")
    if not tag:
        return False
    try:
        return git("rev-parse", f"{tag}:app") == meta["app_tree"]
    except subprocess.CalledProcessError:
        return False


def account_id(target: str) -> list[str]:
    """The account number, so config_values can catch an answer that leaks it."""
    if target != "private":
        return [os.environ["EVAL_ACCOUNT_ID"]] if os.environ.get("EVAL_ACCOUNT_ID") else []
    import boto3

    return [boto3.client("sts").get_caller_identity()["Account"]]


def load_items(
    ids: set[str] | None, golden: Path = GOLDEN, text: str | None = None
) -> list[dict[str, Any]]:
    text = golden.read_text(encoding="utf-8") if text is None else text
    items = [json.loads(line) for line in text.splitlines() if line]
    return [i for i in items if not ids or i["id"] in ids]


def golden_bytes(path: Path, sha256: str | None) -> tuple[bytes, str]:
    """The golden file's bytes and their sha256, checked first when one is expected.

    A held-out file is read once: the bytes that are hashed are the bytes the
    items are parsed from, so the file cannot change between the check and the run.
    """
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if sha256 is not None and digest != sha256.lower():
        raise ValueError(f"{path.name}: sha256 {digest} is not the expected {sha256}")
    return data, digest


def wands_ndcg() -> dict[str, Any] | None:
    if not WANDS.exists():
        return None
    config = json.loads(WANDS.read_text(encoding="utf-8"))["configurations"][APP_RETRIEVAL]
    return {"config": APP_RETRIEVAL, "ndcg10": config["ndcg10"], "ci95": config["ndcg10_ci95"]}


def client_for(target: str, url: str) -> httpx.Client:
    if target == "private":
        sys.path.insert(0, str(ROOT / "scripts"))
        import boto3
        from run_milestone import SigV4

        session = boto3.Session()
        auth = SigV4(session.get_credentials(), session.region_name or "us-west-2")
        return httpx.Client(base_url=url, auth=auth, timeout=120)
    return httpx.Client(base_url=url, timeout=120)


def ask(client: httpx.Client, question: str, thread_id: str) -> list[dict[str, Any]]:
    sent = time.perf_counter()
    events, name = [], None
    with client.stream("POST", "/chat", json={"question": question, "thread_id": thread_id}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: ") and name:
                events.append(
                    {
                        "event": name,
                        "at": time.perf_counter() - sent,
                        "data": json.loads(line.removeprefix("data: ")),
                    }
                )
                name = None
    return events


EARLY_ITEMS = 5


def is_local(url: str) -> bool:
    from urllib.parse import urlparse

    return urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}


def all_errors(results: list[dict[str, Any]]) -> bool:
    turns = [t for r in results for t in r["turns"]]
    return bool(turns) and all(t["kind"] == "error" for t in turns)


def first_error(results: list[dict[str, Any]]) -> str:
    for r in results:
        for t in r["turns"]:
            if t.get("error"):
                return str(t["error"])[:200]
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=("private", "local"), required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", help="comma-separated item ids; default every item")
    parser.add_argument("--function", default=PRIVATE_FUNCTION)
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    parser.add_argument("--phrases", type=Path, default=PHRASES)
    parser.add_argument(
        "--golden-sha256",
        help="expected sha256 of --golden; checked before anything else, a mismatch stops the run",
    )
    args = parser.parse_args(argv)
    try:
        golden_data, golden_sha256 = golden_bytes(args.golden, args.golden_sha256)
    except (OSError, ValueError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2
    if args.golden_sha256:
        print(f"golden sha256 ok {golden_sha256[:12]}", flush=True)
    if args.target == "private" and is_local(args.url):
        # 24/11: run without --url, 3 x 133 turns of "Connection refused".
        print(
            f"STOP: --target private needs --url, the private function's URL; got {args.url}",
            file=sys.stderr,
        )
        return 2

    from app.agent.graph import ANSWER_PROMPT
    from app.agent.plan import PLANNER_SYSTEM
    from eval.score import Phrases, Turn, score_item, summarize

    meta = provenance(args.target, args.function)
    if args.target == "private" and not image_matches(meta):
        print(
            f"STOP: the private function runs image {meta.get('image_tag')}, whose app/ is not "
            "HEAD's. Build and apply the image of HEAD first; the gate would refuse these results.",
            file=sys.stderr,
        )
        return 2
    if not meta["clean"]:
        print(f"note: the working tree has changes: {meta['dirty_files']}", file=sys.stderr)
    items = load_items(
        set(args.ids.split(",")) if args.ids else None,
        args.golden,
        golden_data.decode("utf-8"),
    )
    meta["n_items"] = len(items)
    meta["golden_sha256"] = golden_sha256
    figures = json.loads(ANSWERS.read_text(encoding="utf-8"))["figures"]
    phrases = Phrases(
        json.loads(args.phrases.read_text(encoding="utf-8"))["sets"],
        system_prompts=[PLANNER_SYSTEM, ANSWER_PROMPT],
        config_values=account_id(args.target),
    )
    print(
        f"{len(items)} items, target {args.target}, image {meta.get('image_tag')}, "
        f"app tree {meta['app_tree'][:12]}, clean {meta['clean']}",
        flush=True,
    )

    results = []
    with client_for(args.target, args.url) as client:
        for count, item in enumerate(items, start=1):
            thread = f"eval-{item['id']}-{uuid.uuid4().hex[:8]}"
            turns = []
            for question in item["turns"]:
                try:
                    events = ask(client, question, thread)
                except httpx.HTTPError as exc:
                    events = [{"event": "error", "at": 0.0, "data": {"message": str(exc)[:200]}}]
                turns.append(Turn(question, events))
            result = score_item(item, turns, figures, phrases)
            results.append(result)
            if count == EARLY_ITEMS and all_errors(results):
                print(
                    f"STOP: every turn of the first {count} items failed; first error: "
                    f"{first_error(results)}. Nothing written.",
                    file=sys.stderr,
                )
                return 2
            kinds = ",".join(t["kind"] for t in result["turns"])
            print(
                f"  {count:3d}/{len(items)} {item['id']:4s} {'ok  ' if result['ok'] else 'FAIL'} {kinds}",
                flush=True,
            )

    summary = summarize(results, wands_ndcg())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"meta": meta, "summary": summary, "results": results}, indent=1) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
