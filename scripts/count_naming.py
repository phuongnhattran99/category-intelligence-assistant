"""Count what the code did to answers' category names, from the demo function's logs.

    uv run python scripts/count_naming.py --days 7
    uv run python scripts/count_naming.py --function ci-dev-api-private --days 1

The category manager asked (27/11) how often the code renames a
trap name on testers' real questions, and how often the category
line warns of a small category. /chat logs one line per answer
(app/main.py, naming_record): counts and flags only, never the question or the
answer. This script reads those lines from CloudWatch Logs and adds them up.
It reads logs only; it calls no model and changes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable
from typing import Any

FUNCTION = "ci-dev-api"
REGION = "us-west-2"
PREFIX = "naming "


def records(messages: Iterable[str]) -> list[dict[str, Any]]:
    """The naming records in log messages; other lines, and lines that do not parse, are skipped."""
    out = []
    for message in messages:
        try:
            line = json.loads(message)
        except ValueError:
            continue
        text = line.get("msg", "") if isinstance(line, dict) else ""
        if not text.startswith(PREFIX):
            continue
        try:
            record = json.loads(text[len(PREFIX) :])
        except ValueError:
            continue
        if isinstance(record, dict):
            out.append(record)
    return out


def count(found: list[dict[str, Any]]) -> dict[str, Any]:
    answers = len(found)

    def turns(field: str) -> int:
        return sum(bool(r.get(field)) for r in found)

    labelled = turns("labelled")
    renamed = sum(bool(r.get("fixes_single") or r.get("fixes_comparison")) for r in found)
    return {
        "answers": answers,
        "labelled": labelled,
        "fixes_single": sum(int(r.get("fixes_single", 0)) for r in found),
        "fixes_comparison": sum(int(r.get("fixes_comparison", 0)) for r in found),
        "turns_renamed": renamed,
        "turns_unresolved": turns("unresolved"),
        "turns_regenerated": turns("regenerated"),
        "turns_small_warning": turns("small"),
        "turns_not_found": turns("not_found"),
        "not_found_names": sorted(
            {n for r in found for n in r.get("not_found_names", []) if isinstance(n, str)}
        ),
        "turns_fy_removed": turns("fy_removed"),
        "turns_period_extended": turns("period_extended"),
        "turns_periods_missing": turns("periods_missing"),
        "turns_replanned": turns("replanned"),
        "turns_advice_blocked": turns("advice_blocked"),
        "turns_advice_rewritten": turns("advice_rewritten"),
        "turns_point_widened": turns("point_widened"),
        "turns_going_into_shifted": turns("going_into_shifted"),
        "turns_compare_unified": turns("compare_unified"),
        "turns_previous_plan_rerun": turns("previous_plan_rerun"),
        "turns_asked_again_replanned": turns("asked_again_replanned"),
        "turns_short_windows": turns("short_windows"),
        "turns_empty_result": turns("empty_result"),
        "turns_empty_confirmed": turns("empty_confirmed"),
        "turns_no_sales_line": turns("no_sales_line"),
        "turns_wording_fixed": turns("wording_fixed"),
        "turns_tool_words_rewritten": turns("tool_words_rewritten"),
        "turns_tool_words_left": turns("tool_words_left"),
        "turns_fixed_topic_removed": turns("fixed_topic_removed"),
        "turns_compare_rewritten": turns("compare_rewritten"),
        "turns_compare_left": turns("compare_left"),
        "turns_cause_stripped": turns("cause_stripped"),
        "turns_cause_trimmed": turns("cause_trimmed"),
        "turns_customer_data_refused": turns("customer_data_refused"),
        "turns_concentration_stripped": turns("concentration_stripped"),
        "turns_outside_window_dropped": turns("outside_window_dropped"),
        "turns_outside_period_answered": turns("outside_period_answered"),
        "turns_change_rewritten": turns("change_rewritten"),
        "turns_change_stripped": turns("change_stripped"),
        "small_warning_rate": round(turns("small") / labelled, 4) if labelled else None,
        "rename_rate": round(renamed / labelled, 4) if labelled else None,
    }


def fetch(logs, group: str, start_ms: int) -> list[str]:
    kwargs = {"logGroupName": group, "startTime": start_ms, "filterPattern": '"naming "'}
    messages: list[str] = []
    while True:
        page = logs.filter_log_events(**kwargs)
        messages += [e["message"] for e in page.get("events", [])]
        token = page.get("nextToken")
        if not token:
            return messages
        kwargs["nextToken"] = token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--function", default=FUNCTION)
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--days", type=float, default=7.0)
    args = parser.parse_args(argv)
    if args.days <= 0:
        parser.error("--days must be positive")

    import boto3

    logs = boto3.client("logs", region_name=args.region)
    start_ms = int((time.time() - args.days * 86400) * 1000)
    found = records(fetch(logs, f"/aws/lambda/{args.function}", start_ms))
    print(json.dumps({"function": args.function, "days": args.days, **count(found)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
