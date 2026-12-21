"""Week-2 milestone: ten company-level questions answered from the FY2025 10-K.

For every question in eval/golden/tenk_fy2025.jsonl, the passage that answers
it must be among the top 8 passages search_documents returns, and every
returned passage must carry its citation (doc_id, section, source_url). A
passage counts as the answer when it contains the question's evidence phrase,
copied verbatim from the filing; a test checks each phrase against the real
10-K, so a question without an answer in the document cannot slip in.

Both rankings are reported from one search: the dense order (cosine distance
only) and the final order after rerank. Their difference is the first
measurement of what rerank adds.

Rerank is limited to 3 calls a minute for the whole account, so the runner
spaces rerank calls and caches their results in data/interim. A rerun of an
unchanged question costs no rerank call. If a rerank is still throttled, the
question is retried once after a minute.

Usage:
    uv run python -m eval.milestone_week2 \\
        --bucket "$(terraform -chdir=infra output -raw vector_bucket_name)"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

GOLDEN = Path(__file__).resolve().parent / "golden" / "tenk_fy2025.jsonl"
CACHE = Path("data/interim/rerank-cache.json")
RESULTS = Path("data/interim/milestone-week2.json")
TOP_K = 8
THROTTLE_RETRY_SECONDS = 61.0


def load_golden(path: Path = GOLDEN) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def rank_of(evidence: str, passages: Sequence) -> int | None:
    needle = normalize(evidence)
    for rank, passage in enumerate(passages, start=1):
        if needle in normalize(passage.text):
            return rank
    return None


@dataclass
class Outcome:
    id: str
    question: str
    dense_rank: int | None
    final_rank: int | None
    rerank: str
    rerank_reason: str | None
    answer_section: str | None
    citations_complete: bool
    timings_ms: dict

    @property
    def hit(self) -> bool:
        return self.final_rank is not None and self.final_rank <= TOP_K and self.citations_complete


def evaluate(
    golden: Sequence[dict],
    search: Callable[[str], object],
    *,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> list[Outcome]:
    outcomes = []
    for case in golden:
        result = search(case["question"])
        if result.trace.get("rerank_reason") == "ThrottlingException":
            log(f"  {case['id']}: rerank throttled, retrying in {THROTTLE_RETRY_SECONDS:.0f} s")
            sleep(THROTTLE_RETRY_SECONDS)
            result = search(case["question"])
        final_rank = rank_of(case["evidence"], result.passages)
        dense_rank = rank_of(case["evidence"], result.candidates[:TOP_K])
        answer = result.passages[final_rank - 1] if final_rank else None
        outcomes.append(
            Outcome(
                id=case["id"],
                question=case["question"],
                dense_rank=dense_rank,
                final_rank=final_rank,
                rerank=result.trace.get("rerank", ""),
                rerank_reason=result.trace.get("rerank_reason"),
                answer_section=answer.section if answer else None,
                citations_complete=all(
                    p.doc_id and p.section and p.source_url for p in result.passages
                ),
                timings_ms=result.trace.get("timings_ms", {}),
            )
        )
    return outcomes


def report(outcomes: Sequence[Outcome], log: Callable[[str], None] = print) -> None:
    def show(rank: int | None) -> str:
        return f"{rank}" if rank else "-"

    log(f"\n  {'id':<4} {'dense':>5} {'final':>5}  {'rerank':<8} answer section")
    for o in outcomes:
        status = o.rerank if not o.rerank_reason else f"{o.rerank}*"
        log(
            f"  {o.id:<4} {show(o.dense_rank):>5} {show(o.final_rank):>5}  {status:<8}"
            f" {(o.answer_section or 'NOT IN TOP 8')[:60]}"
        )
    n = len(outcomes)
    dense_hits = sum(o.dense_rank is not None for o in outcomes)
    final_hits = sum(o.hit for o in outcomes)
    log(f"\n  answer in top {TOP_K}: dense order {dense_hits}/{n}, final order {final_hits}/{n}")
    skipped = [o for o in outcomes if o.rerank == "skipped"]
    if skipped:
        reasons = ", ".join(f"{o.id} ({o.rerank_reason})" for o in skipped)
        log(f"  * rerank skipped, distance order used: {reasons}")
    if not all(o.citations_complete for o in outcomes):
        log("  some passages lack doc_id, section or source_url")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args(argv)

    from app.config import Settings
    from app.retrieval.search import Clients, search_documents
    from ingest.embed import RateWindow

    settings = Settings(
        vector_bucket=args.bucket, aws_region=args.region, bedrock_region=args.region
    )
    clients = Clients.from_settings(settings)
    cache: dict = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    # The account allows 3 rerank calls a minute; cached questions spend none.
    pacer = RateWindow(tokens_per_minute=10**9, requests_per_minute=3)

    def search(question: str):
        result = search_documents(
            question,
            settings=settings,
            clients=clients,
            top_k=TOP_K,
            use_rerank=not args.no_rerank,
            rerank_cache=cache,
            before_rerank=lambda: pacer.acquire(1),
        )
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache), encoding="utf-8")
        return result

    golden = load_golden(args.golden)
    print(f"{len(golden)} questions, top {TOP_K}, index {settings.vector_index}")
    outcomes = evaluate(golden, search)
    report(outcomes)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(
        json.dumps([asdict(o) | {"hit": o.hit} for o in outcomes], indent=2), encoding="utf-8"
    )
    print(f"  results: {RESULTS}")
    if not all(o.hit for o in outcomes):
        sys.exit("MILESTONE NOT MET")
    print("MILESTONE MET: every answer is in the top 8, with its citation.")


if __name__ == "__main__":
    main()
