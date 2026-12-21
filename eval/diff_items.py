"""Item by item: how often each golden conversation passed, in two or three results files.

    uv run python -m eval.diff_items \\
        --baseline eval/results/week4-baseline.json \\
        --previous data/eval/latest-558fee7.json \\
        --current eval/results/latest.json

Asked by the category manager (27/11): the gate
compares means, and a mean can hold an item that went from passing to failing.
Every item gets its passes over its runs in each file. Two things are kept
apart:

  expectation changed  the item in the golden set differs between the commit
                       the earlier file was run from (`git show <head>:
                       eval/golden/week4.jsonl`) and the golden set on disk:
                       question, expectation, plan, figures or phrase sets.
                       Notes and manual checks do not count. An item that went
                       from failing to passing here is not the system getting
                       better.
  result changed       same expectation, a different number of passes.

Items not in the earlier file are listed apart (new since then). Last, the
share of turns outside group R that were refused as out of scope in the
current file: 0 is the category manager's bar (27/11).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from app.agent.state import REFUSAL_REASONS, Intent

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = "eval/golden/week4.jsonl"
IGNORED = ("note", "manual")
OUT_OF_SCOPE = REFUSAL_REASONS[Intent.OUT_OF_SCOPE]


def runs_of(results: dict[str, Any]) -> list[dict[str, Any]]:
    """The runs of a results file: merged files keep them under "runs"."""
    return results.get("runs", [results])


def passes(results: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Item id -> (runs it passed, runs it was in)."""
    out: dict[str, tuple[int, int]] = {}
    for run in runs_of(results):
        for item in run["results"]:
            ok, n = out.get(item["id"], (0, 0))
            out[item["id"]] = (ok + bool(item["ok"]), n + 1)
    return out


def head_of(results: dict[str, Any]) -> str | None:
    return runs_of(results)[0].get("meta", {}).get("head")


def parse_golden(text: str) -> dict[str, dict[str, Any]]:
    items = {}
    for line in text.splitlines():
        if line.strip():
            item = json.loads(line)
            items[item["id"]] = {k: v for k, v in item.items() if k not in IGNORED}
    return items


def golden_at(head: str | None, path: str = GOLDEN) -> dict[str, dict[str, Any]] | None:
    """The golden set as it was at `head`, or None when git cannot show it."""
    if not head:
        return None
    try:
        text = subprocess.run(
            ["git", "show", f"{head}:{path}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return parse_golden(text)


def _rate(cell: tuple[int, int] | None) -> float | None:
    return cell[0] / cell[1] if cell and cell[1] else None


def compare(
    earlier: dict[str, tuple[int, int]],
    current: dict[str, tuple[int, int]],
    golden_then: dict[str, dict[str, Any]] | None,
    golden_now: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Items sorted into: expectation changed, result changed (better/worse), same, new."""
    out: dict[str, list[dict[str, Any]]] = {
        "expectation_changed": [],
        "worse": [],
        "better": [],
        "same": [],
        "new": [],
    }
    for item_id in sorted(current):
        now = current[item_id]
        then = earlier.get(item_id)
        row = {"id": item_id, "earlier": then, "current": now}
        if then is None:
            out["new"].append(row)
            continue
        changed = (
            golden_then is not None
            and item_id in golden_now
            and golden_then.get(item_id) != golden_now.get(item_id)
        )
        if changed:
            out["expectation_changed"].append(row)
        elif _rate(now) < _rate(then):
            out["worse"].append(row)
        elif _rate(now) > _rate(then):
            out["better"].append(row)
        else:
            out["same"].append(row)
    return out


def out_of_scope_outside_r(results: dict[str, Any]) -> dict[str, Any]:
    """Turns outside group R refused as out of scope, per run."""
    per_run = []
    for run in runs_of(results):
        turns = [
            (item["id"], t)
            for item in run["results"]
            if item["group"] != "R"
            for t in item["turns"]
        ]
        refused = [i for i, t in turns if t.get("answer") == OUT_OF_SCOPE]
        per_run.append(
            {"turns": len(turns), "refused": len(refused), "items": sorted(set(refused))}
        )
    total = sum(r["turns"] for r in per_run)
    return {
        "rate": round(sum(r["refused"] for r in per_run) / total, 4) if total else None,
        "runs": per_run,
    }


def _cell(cell: tuple[int, int] | None) -> str:
    return f"{cell[0]}/{cell[1]}" if cell else "-"


def report(name: str, sorted_rows: dict[str, list[dict[str, Any]]], golden_known: bool) -> str:
    lines = [f"## Against {name}", ""]
    if not golden_known:
        lines += ["(git could not show that golden set: expectation changes are not separated)", ""]
    labels = {
        "worse": "Result changed: worse (same expectation)",
        "better": "Result changed: better (same expectation)",
        "expectation_changed": "Expectation changed since then (not counted as better or worse)",
        "new": "New since then",
    }
    for key, title in labels.items():
        rows = sorted_rows[key]
        lines.append(f"### {title}: {len(rows)}")
        for row in rows:
            lines.append(f"- {row['id']}: {_cell(row['earlier'])} -> {_cell(row['current'])}")
        lines.append("")
    lines.append(f"Unchanged: {len(sorted_rows['same'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="a second earlier file, e.g. 558fee7")
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--golden", type=Path, default=ROOT / GOLDEN)
    parser.add_argument("--out", type=Path, help="also write the comparison as JSON")
    args = parser.parse_args(argv)

    current_file = json.loads(args.current.read_text(encoding="utf-8"))
    current = passes(current_file)
    golden_now = parse_golden(args.golden.read_text(encoding="utf-8"))
    sections = []
    written: dict[str, Any] = {}
    for name, path in (("baseline", args.baseline), ("previous", args.previous)):
        if path is None:
            continue
        earlier_file = json.loads(path.read_text(encoding="utf-8"))
        then = golden_at(head_of(earlier_file))
        rows = compare(passes(earlier_file), current, then, golden_now)
        label = f"{name} ({path.name}, head {(head_of(earlier_file) or '?')[:7]})"
        sections.append(report(label, rows, then is not None))
        written[name] = rows
    refused = out_of_scope_outside_r(current_file)
    written["out_of_scope_outside_r"] = refused
    naming = current_file.get("summary", {}).get("naming", {})
    written["small_warning_turns"] = naming.get("turns_small_warning")

    print("\n\n".join(sections))
    print("\n## Out of scope outside group R (current)")
    print(
        f"rate {refused['rate']}; per run: "
        + ", ".join(
            f"{r['refused']}/{r['turns']} {r['items'] or ''}".strip() for r in refused["runs"]
        )
    )
    print(
        f"\nTurns with a small-category warning (mean of runs): {naming.get('turns_small_warning')}"
    )
    if args.out:
        args.out.write_text(json.dumps(written, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
