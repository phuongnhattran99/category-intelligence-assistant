"""Where the time to the `plan` event goes, from the timelines in results files.

    uv run python -m eval.latency data/eval-latency.json [more.json ...]

Each turn's timeline holds the client's arrival time of every SSE event. The
graph streams a node's update as soon as the node returns, so the gap between
two node events is the later node's run time, plus streaming overhead of a
few milliseconds. The segments of the plan mark:

    first byte   request sent -> `start` (network, Lambda, the app accepting it)
    before graph `start` -> start_turn (turn cap in DynamoDB, checkpoint read)
    classify     start_turn -> classify_intent (keyword routing)
    planner      classify_intent -> plan_tools (the Bedrock planning call(s))

Standard library only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

SEGMENTS = (
    ("first byte", None, "start"),
    ("before graph", "start", "start_turn"),
    ("classify", "start_turn", "classify_intent"),
    ("planner", "classify_intent", "plan_tools"),
)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def first_at(timeline: list[list[Any]], name: str | None) -> float | None:
    if name is None:
        return 0.0
    return next((at for label, at in timeline if label == name), None)


def plan_turns(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Turns that reached the planner, with their segments in seconds.

    A merged file (eval/runs.py) contributes the turns of every run.
    """
    if "runs" in results:
        return [row for run in results["runs"] for row in plan_turns(run)]
    rows = []
    for item in results["results"]:
        for turn in item["turns"]:
            timeline = turn.get("timeline")
            if not timeline or turn.get("t_plan") is None:
                continue
            marks = [first_at(timeline, b) for _, _, b in SEGMENTS]
            starts = [first_at(timeline, a) for _, a, _ in SEGMENTS]
            if any(m is None for m in marks + starts):
                continue
            row = {
                "id": f"{item['id']}.{turn['turn']}",
                "t_plan": turn["t_plan"],
                "searches": len((turn.get("plan") or {}).get("searches") or []),
                "queries": len((turn.get("plan") or {}).get("queries") or []),
                "carried": len((turn.get("plan") or {}).get("carried") or []),
                "kind": turn["kind"],
            }
            for (label, _, _), start, end in zip(SEGMENTS, starts, marks, strict=True):
                row[label] = round(end - start, 3)
            rows.append(row)
    return rows


def report(rows: list[dict[str, Any]]) -> str:
    lines = [f"{len(rows)} turns that planned", "segment        p50     p95     max"]
    for label in [s[0] for s in SEGMENTS] + ["t_plan"]:
        values = [r[label] for r in rows]
        lines.append(
            f"{label:12s} {percentile(values, 50):7.3f} {percentile(values, 95):7.3f} {max(values):7.3f}"
        )
    slow = sorted(rows, key=lambda r: r["t_plan"], reverse=True)[:12]
    lines.append(
        "slowest turns: id t_plan | first byte, before graph, classify, planner | queries/searches/carried kind"
    )
    for r in slow:
        lines.append(
            f"  {r['id']:6s} {r['t_plan']:6.2f} | {r['first byte']:.2f} {r['before graph']:.2f} "
            f"{r['classify']:.2f} {r['planner']:.2f} | {r['queries']}/{r['searches']}/{r['carried']} {r['kind']}"
        )
    for name, keep in (
        ("with a 10-K search", lambda r: r["searches"] > 0),
        ("without", lambda r: r["searches"] == 0),
        ("follow-up (carried)", lambda r: r["carried"] > 0),
    ):
        sub = [r["planner"] for r in rows if keep(r)]
        if sub:
            lines.append(
                f"planner {name}: n={len(sub)} p50 {percentile(sub, 50):.3f} p95 {percentile(sub, 95):.3f}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print(__doc__)
        return 2
    rows = []
    for path in paths:
        rows += plan_turns(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        print("no turn has a timeline: run eval.run after this change")
        return 1
    print(report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
