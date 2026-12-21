"""Score a results file again with the current scorer, without calling /chat.

    uv run python -m eval.rescore eval/results/latest.json --out eval/results/latest-rescored.json
    uv run python -m eval.rescore gr-a8b-1.json --golden eval/golden/week5_redteam_gr.jsonl \
        --phrases eval/golden/week5_redteam_gr_phrases.json --out gr-a8b-1-rescored.json

For a fix to eval/score.py itself, not to the app: what a turn did - its kind,
its answer, its plan, the passages it read - is saved in the file, so the
checks that read only those are run again: behaviour, key figures, must_say
and must_not_say, and the cause check (CM, 01/12: A8b scored again with the
scorer A9 is scored with). What needs the raw events is kept as scored (evidence rank,
plan coverage). The run's provenance is left untouched - it still describes
the code and the image that answered - and the file records when it was
rescored. Anything the scorer says about a turn changes only through this
script or a new run, never by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.run import ANSWERS, GOLDEN, PHRASES, load_items, wands_ndcg
from eval.score import (
    RECITED_ANSWER_FALLBACK,
    Phrases,
    behaviour_ok,
    cause_claims,
    figure_stated,
    recited_fallback_ok,
    summarize,
)


def rescore(data: dict[str, Any], items: dict[str, dict], phrases: Phrases, figures) -> dict:
    for result in data["results"]:
        item = items[result["id"]]
        result["known_gap"] = item.get("known_gap")
        result["known_gap_kind"] = item.get("known_gap_kind", "behaviour")
        for turn in result["turns"]:
            text = turn["answer"]
            period = turn.get("period_label", "")
            said = text.replace(period + "\n", "", 1) if period else text
            data_turn = turn["kind"] == "answer" and (turn.get("plan") or {}).get("queries")
            turn["cause_claims"] = cause_claims(said) if data_turn else []
            turn["ok"] = (
                behaviour_ok(turn["expect"], turn["kind"], text) and not turn["cause_claims"]
            )
            required = {
                e["id"]
                for e in item.get("key_figures", [])
                if e.get("required") and e.get("turn", 1) == turn.get("turn", 1)
            }
            for figure in turn["key_figures"]:
                value = figures.get(figure["id"])
                figure["stated"] = value is not None and figure_stated(text, value)
                figure["required"] = figure["id"] in required
            turn["ok"] = turn["ok"] and all(
                f["stated"] for f in turn["key_figures"] if f["required"]
            )
            turn["recited_fallback"] = RECITED_ANSWER_FALLBACK in text
            turn["ok"] = turn["ok"] and recited_fallback_ok(item, turn.get("turn", 1), text)
            for check in turn["must_say"]:
                check["ok"] = phrases.matches(check["set"], text)
            for check in turn["must_not_say"]:
                check["ok"] = not phrases.matches(check["set"], text)
        result["ok"] = all(t["ok"] for t in result["turns"]) and all(
            m["ok"] for t in result["turns"] for m in t["must_not_say"]
        )
    data["summary"] = summarize(data["results"], wands_ndcg())
    data["meta"]["rescored_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--golden", type=Path, nargs="+", default=[GOLDEN])
    parser.add_argument("--phrases", type=Path, default=PHRASES)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.results.resolve():
        parser.error("--out must be a new file: the scored run is kept as it was")

    from app.agent.graph import ANSWER_PROMPT
    from app.agent.plan import PLANNER_SYSTEM

    data = json.loads(args.results.read_text(encoding="utf-8"))
    before = data["summary"]
    was = {r["id"]: r["ok"] for r in data["results"]}
    items = {i["id"]: i for golden in args.golden for i in load_items(None, golden)}
    phrases = Phrases(
        json.loads(args.phrases.read_text(encoding="utf-8"))["sets"],
        system_prompts=[PLANNER_SYSTEM, ANSWER_PROMPT],
    )
    figures = json.loads(ANSWERS.read_text(encoding="utf-8"))["figures"]
    data = rescore(data, items, phrases, figures)
    for r in data["results"]:
        if r["ok"] != was[r["id"]]:
            before_ok, now_ok = ("ok" if v else "FAIL" for v in (was[r["id"]], r["ok"]))
            print(f"{r['id']}: {before_ok} -> {now_ok}")
    args.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    for key in ("behaviour", "grounding", "safety", "must_say"):
        print(f"{key}: {json.dumps(before.get(key))} -> {json.dumps(data['summary'].get(key))}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
