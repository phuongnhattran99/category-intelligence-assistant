"""Smoke test: 10-K questions through the app's graph, on Bedrock, S3 Vectors and Athena.

The graph the server builds (app.main.build_agent): the v6.3 planner, then
search_documents with Cohere Embed v4 and S3 Vectors, rerank off (D5), top 8,
then the answer step and the gate. Four questions of the week-4 golden set with
an evidence phrase from the 10-K, and the spike's mixed question (sales data and
the 10-K in one plan). About 15 model calls and 10 embeddings, under 2 cents.

Checks per golden question - the plan searches the 10-K; the evidence phrase is
in one of the passages the answer step read (its rank is printed); the answer
went through the gate with no ungrounded figure and no citation to a passage
that does not exist, and cites at least one passage. For the mixed question:
the plan both queries sales and searches the 10-K.

    uv run python scripts/smoke_documents.py --bucket "$(terraform -chdir=infra output -raw vector_bucket_name)"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.validators import validate_numbers  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.providers.bedrock import BedrockProvider  # noqa: E402
from app.main import build_agent  # noqa: E402

GOLDEN = ROOT / "eval" / "golden" / "week4.jsonl"
GOLDEN_IDS = ("D01", "D02", "D04", "D20")
MIXED = (
    "Sofas revenue fell in Q4 2025 compared with Q4 2024. What does Wayfair's 10-K say "
    "about demand for home furnishings?"
)
MARKER = re.compile(r"\[(\d{1,2})\]")


def squash(text: str) -> str:
    return " ".join(text.lower().split())


def golden_items() -> list[dict]:
    items = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    return [i for i in items if i["id"] in GOLDEN_IDS]


def evidence_rank(phrase: str, documents: list[dict]) -> int | None:
    wanted = squash(phrase)
    return next((d["n"] for d in documents if wanted in squash(d["text"])), None)


async def ask(app, question: str) -> tuple[dict, float]:
    started = time.perf_counter()
    out = await app.ainvoke({"question": question})
    return out, time.perf_counter() - started


def show(label: str, out: dict, wall: float) -> None:
    usage = out.get("usage") or {}
    print(
        f"\n{label}  {wall:.1f}s  plan {out.get('plan_kind')}  searches {out.get('plan_searches')}"
        f"  queries {len(out.get('plan') or [])}  model calls {usage.get('model_calls')}"
        f"  ${usage.get('cost_usd', 0):.5f}"
    )
    for trace in out.get("document_trace") or []:
        print(f"  search {trace}")
    for d in out.get("documents") or []:
        print(f"  [{d['n']}] {d['section']}: {d['text'][:90]!r}")
    print(f"  answer: {out.get('answer', '')[:400]!r}")
    print(
        f"  ungrounded {out.get('ungrounded_count')}  invalid citations "
        f"{out.get('invalid_citations')}  regenerations {out.get('regeneration_attempts')}"
    )
    if out.get("ungrounded_count"):
        # The last draft and the figures the gate could not find, as written.
        draft = out.get("draft_answer", "")
        result = validate_numbers(
            draft,
            out.get("tool_results", []),
            question=out.get("question", ""),
            verbatim_outputs=[d["text"] for d in out.get("documents") or []],
        )
        print(f"  last draft: {draft[:600]!r}")
        print(f"  not in any passage: {[n.raw for n in result.ungrounded]}")


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", help="the vector bucket, if the settings do not name it")
    args = parser.parse_args(argv)

    update = {"llm_provider": "bedrock"}
    if args.bucket:
        update["vector_bucket"] = args.bucket
    settings = get_settings().model_copy(update=update)
    if not settings.vector_bucket:
        print("no vector bucket: pass --bucket or set VECTOR_BUCKET", file=sys.stderr)
        return 2
    provider = BedrockProvider.from_settings(settings)
    app = build_agent(settings, provider).compile()
    print(f"{settings.llm_model_id}  index {settings.vector_index}  rerank off, top 8")

    failures, cost = [], 0.0
    for item in golden_items():
        question = item["turns"][0]
        out, wall = await ask(app, question)
        cost += (out.get("usage") or {}).get("cost_usd", 0.0)
        show(f"{item['id']} {question}", out, wall)
        rank = evidence_rank(item["evidence"][0]["phrase"], out.get("documents") or [])
        cited = {int(n) for n in MARKER.findall(out.get("answer", ""))}
        checks = {
            "plan searches the 10-K": out.get("plan_kind") == "plan"
            and bool(out.get("plan_searches")),
            "evidence in the passages read": rank is not None,
            "no ungrounded figure": out.get("ungrounded_count") == 0,
            "no citation to a missing passage": out.get("invalid_citations") == 0,
            "cites a passage": bool(cited),
        }
        print(f"  evidence rank {rank}; cited {sorted(cited)}")
        failures += [f"{item['id']}: {name}" for name, ok in checks.items() if not ok]

    out, wall = await ask(app, MIXED)
    cost += (out.get("usage") or {}).get("cost_usd", 0.0)
    show("mixed", out, wall)
    if not (out.get("plan") and out.get("plan_searches")):
        failures.append("mixed: the plan does not both query sales and search the 10-K")

    print(f"\ncost ${cost:.4f}")
    for failure in failures:
        print(f"FAIL {failure}")
    print("PASS" if not failures else f"{len(failures)} check(s) failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
