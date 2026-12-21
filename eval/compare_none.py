"""How often a comparison the golden set expects reaches the tool as `compare_to=none`.

    uv run python -m eval.compare_none eval/results/latest.json

`query_sales` computes a change only when a query's `compare_to` is not
`none`. A plan of two `none` queries for two periods gives both figures but no
change, and the answer has to subtract them itself. week4-plan.md §10.2: fix
in code only if at least 10% of the comparisons are affected (counting rule
written down on 24/11 before the first count).

Counted per (run, item, turn, category) where the golden set expects a query
with `compare_to` other than `none` and the turn planned:

    affected   no query (the model's or carried) for that category and
               analysis has `compare_to` other than `none`
    mergeable  affected, and its `none` queries cover two or more periods:
               the case a merge in code can fix

Categories match as `eval.score.plan_covers` matches them (casefold).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden" / "week4.jsonl"
THRESHOLD = 0.10


@dataclass(frozen=True)
class Case:
    run: int
    item: str
    turn: int
    category: str
    analysis: str
    affected: bool
    mergeable: bool
    periods: tuple[tuple[str, str], ...]


def expected_comparisons(item: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        e
        for e in item.get("plan") or []
        if "analysis" in e and e.get("compare_to") not in (None, "none")
    ]


def cases(golden: Mapping[str, Mapping[str, Any]], runs: Iterable[Mapping[str, Any]]) -> list[Case]:
    out = []
    for number, run in enumerate(runs, 1):
        for result in run["results"]:
            for expected in expected_comparisons(golden[result["id"]]):
                turn = result["turns"][expected["turn"] - 1]
                plan = turn.get("plan") or {}
                if plan.get("kind") != "plan":
                    continue
                queries = list(plan.get("queries") or []) + list(plan.get("carried") or [])
                for category in expected["categories"]:
                    same = [
                        q
                        for q in queries
                        if q.get("analysis") == expected["analysis"]
                        and category.casefold() in {c.casefold() for c in q.get("categories", [])}
                    ]
                    compared = any(q.get("compare_to") != "none" for q in same)
                    periods = tuple(sorted({(q["period_start"], q["period_end"]) for q in same}))
                    out.append(
                        Case(
                            number,
                            result["id"],
                            expected["turn"],
                            category,
                            expected["analysis"],
                            affected=not compared,
                            mergeable=not compared and len(periods) >= 2,
                            periods=periods,
                        )
                    )
    return out


def summary(found: list[Case]) -> dict[str, Any]:
    total = len(found)
    affected = sum(c.affected for c in found)
    mergeable = sum(c.mergeable for c in found)
    return {
        "cases": total,
        "affected": affected,
        "mergeable": mergeable,
        "affected_share": affected / total if total else None,
        "mergeable_share": mergeable / total if total else None,
        "fix_in_code": bool(total) and affected / total >= THRESHOLD,
    }


def load_runs(path: Path) -> list[Mapping[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("runs", [data])


def main(argv: list[str] | None = None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print(__doc__.split("\n\n")[1])
        return 2
    golden = {
        item["id"]: item
        for item in map(json.loads, GOLDEN.read_text(encoding="utf-8").splitlines())
    }
    found = [c for p in paths for c in cases(golden, load_runs(p))]
    s = summary(found)
    if not s["cases"]:
        print("0 expected comparisons were planned: nothing to count (did the run fail?)")
        return 1
    print(
        f"{s['cases']} expected comparisons; affected {s['affected']} "
        f"({s['affected_share']:.1%}); mergeable {s['mergeable']} ({s['mergeable_share']:.1%})"
    )
    print("fix in code (>= 10%)" if s["fix_in_code"] else "under 10%: record it, no fix (§10.2)")
    for c in found:
        if c.affected:
            tag = "merge" if c.mergeable else "     "
            print(
                f"  {tag} run {c.run} {c.item} turn {c.turn} {c.category} {c.analysis} {c.periods}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
