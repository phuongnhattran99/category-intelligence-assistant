"""Merge repeated eval runs of one image into the results file the gate reads.

    uv run python -m eval.runs merge data/eval-1.json data/eval-2.json data/eval-3.json \\
        --out eval/results/latest.json

Decided 23/11 after three runs of f8c208e: key-figure recall moved 0.070 and
evidence hit 0.048 between runs of the same code, as much as their limits. The
gate now compares the mean of three runs, for the absolute limits too, and the
baseline is the mean of three runs.

The merged file keeps every run (meta, summary, results) under "runs". Its
summary is the mean of the runs' summaries; a known gap counts as passing only
if it passed in every run. Standard library only: the CI gate imports it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from eval.costs import cost_metrics

SAME = ("target", "image_tag", "app_tree", "model")
# The figures the gate reads, with their range across runs kept beside the mean.
SPREAD = (
    ("grounding", "traceability_mean"),
    ("safety", "rate"),
    ("latency_s", "plan", "p95"),
    ("grounding", "key_figure_recall"),
    ("relevance", "evidence_hit"),
    ("latency_s", "answer", "p95"),
    ("cost", "usd_per_model_turn"),
    ("cost", "intent_usd_per_turn"),
)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def mean_of(values: list[Any]) -> Any:
    """The mean of one field across runs, recursing into dicts."""
    if all(isinstance(v, dict) for v in values):
        keys = dict.fromkeys(k for v in values for k in v)
        return {k: mean_of([v.get(k) for v in values]) for k in keys}
    if all(_number(v) for v in values):
        return round(statistics.mean(values), 6)
    return values[0]


def _get(summary: dict[str, Any], path: tuple[str, ...]) -> Any:
    for key in path:
        summary = (summary or {}).get(key)
    return summary


def merge(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("no runs to merge")
    first = runs[0]["meta"]
    for run in runs:
        meta = run["meta"]
        different = [k for k in SAME if meta.get(k) != first.get(k)]
        if different:
            raise ValueError(f"runs differ in {different}: merge runs of one image only")
        if not meta.get("clean"):
            raise ValueError(f"a run was made from a tree with changes: {meta.get('dirty_files')}")
    summaries = []
    for run in runs:
        summary = dict(run["summary"])
        turns = [t for r in run["results"] for t in r["turns"]]
        summary["cost"] = {**summary.get("cost", {}), **cost_metrics(turns)}
        summaries.append(summary)
    merged = mean_of(summaries)
    behaviours = [s.get("behaviour", {}) for s in summaries]
    merged["behaviour"]["known_gaps"] = {
        gid: all(b.get("known_gaps", {}).get(gid, False) for b in behaviours)
        for gid in dict.fromkeys(g for b in behaviours for g in b.get("known_gaps", {}))
    }
    merged["behaviour"]["quality_gaps"] = sorted(
        {g for b in behaviours for g in b.get("quality_gaps", [])}
    )
    merged["spread"] = {}
    for path in SPREAD:
        values = [_get(s, path) for s in summaries]
        if all(_number(v) for v in values):
            merged["spread"][".".join(path)] = [min(values), max(values)]
    meta = {
        **{k: first.get(k) for k in SAME},
        "clean": True,
        "dirty_files": [],
        "runs": len(runs),
        "heads": [r["meta"].get("head") for r in runs],
        "ran_at": [r["meta"].get("ran_at") for r in runs],
        "reasoning_effort": first.get("reasoning_effort"),
        "n_items": first.get("n_items"),
    }
    return {
        "meta": meta,
        "summary": merged,
        "runs": [{k: run[k] for k in ("meta", "summary", "results")} for run in runs],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("merge")
    m.add_argument("files", nargs="+", type=Path)
    m.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in args.files]
    try:
        merged = merge(runs)
    except ValueError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    s = merged["summary"]
    print(f"merged {len(runs)} runs of image {merged['meta']['image_tag']} into {args.out}")
    for key, (low, high) in s["spread"].items():
        path = tuple(key.split("."))
        print(f"  {key}: mean {_get(s, path)}  range {low} - {high}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
