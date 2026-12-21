"""The CI eval gate: the results file must meet the thresholds and describe this code.

    uv run python -m eval.gate
    uv run python -m eval.gate --results eval/results/latest.json --baseline eval/results/week4-baseline.json

No AWS credentials and no model calls (decision 3 of 18/11): the eval runs on
the private function with `eval.run`, its results file is committed, and this
gate checks the file. It fails when

  1. a metric breaks eval/thresholds.toml - an absolute limit, or a drop from
     the baseline;
  2. the file does not describe this code: the commit its image was built from
     (the image tag is that commit's short SHA; ECR tags are immutable, ADR
     0003) has a different app/ tree from HEAD, or the file records another
     app/ tree, or it was not run on the private function;
  3. the run was made from a working tree with uncommitted changes;
  4. either file is fewer runs than thresholds.toml [runs] asks for: from
     23/11 both are the mean of three runs of one image (eval/runs.py).

Targets (thresholds.toml [targets]) are printed as warnings and never fail
the gate: plan p95 <= 2.5 s is week-5 work, and the gate holds plan p95 to the
baseline instead (decided 24/11, after spike v7).

A known gap that now passes is a warning, like an xpass. When it passes
because of a rule in code with its own test, remove it from the golden set's
known gaps at once. When the model decides it (the planner or the answer),
remove it only after two runs in a row pass it: one pass can be luck, and a
gap removed too early comes back as a false regression (decided 23/11, after
F03 passed once in three runs).

Same-session control (week5-plan §4.2, decided 25/11 before the round-A eval).
Bedrock latency moves about a second with the hour: one image measured 3.49 s
and 2.51 s plan p95 a night apart. When latency is red against the baseline,
run the earlier image again in the same session, interleaved with the new one
(old, new, old, new, old, new), and commit the merge of the old runs as
eval/results/control.json. If the control is valid (control_problems), the two
latency limits compare with it instead of the baseline. Quality and cost always
compare with the baseline. A control, once run, binds: no re-runs until green.
An invalid or stale control is ignored with a warning, never a pass.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from eval.costs import with_costs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results" / "latest.json"
BASELINE = ROOT / "eval" / "results" / "week4-baseline.json"
CONTROL = ROOT / "eval" / "results" / "control.json"
THRESHOLDS = ROOT / "eval" / "thresholds.toml"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def app_tree(commit: str) -> str | None:
    try:
        return git("rev-parse", f"{commit}:app")
    except subprocess.CalledProcessError:
        return None


def is_ancestor(older: str, newer: str) -> bool:
    try:
        git("merge-base", "--is-ancestor", older, newer)
    except subprocess.CalledProcessError:
        return False
    return True


def provenance_problems(meta: dict[str, Any], head_tree: str, tree_of=app_tree) -> list[str]:
    problems = []
    if meta.get("target") != "private":
        problems.append(f"the results were run on {meta.get('target')!r}, not the private function")
    if not meta.get("clean"):
        problems.append(f"the run was made from a tree with changes: {meta.get('dirty_files')}")
    if meta.get("app_tree") != head_tree:
        problems.append("app/ has changed since the run: the results describe other code")
    tag = meta.get("image_tag")
    image_tree = tree_of(tag) if tag else None
    if image_tree is None:
        problems.append(f"the image tag {tag!r} is not a commit in this repository")
    elif image_tree != head_tree:
        problems.append(f"the image {tag} was built from a commit whose app/ differs from HEAD")
    return problems


def value(summary: dict[str, Any] | None, *path: str) -> Any:
    for key in path:
        summary = (summary or {}).get(key)
    return summary


def run_count_problems(
    current: dict[str, Any], baseline: dict[str, Any], required: int
) -> list[str]:
    """Both files must be the mean of `required` runs of one image (eval/runs.py)."""
    return [
        f"the {name} is {meta.get('runs', 1)} run(s); the gate compares the mean of {required}"
        " (merge them with eval.runs)"
        for name, meta in (("results file", current), ("baseline", baseline))
        if meta.get("runs", 1) < required
    ]


def _start_times(meta: dict[str, Any]) -> list[datetime] | None:
    stamps = meta.get("ran_at")
    stamps = stamps if isinstance(stamps, list) else [stamps]
    try:
        return [datetime.fromisoformat(s) for s in stamps]
    except (TypeError, ValueError):
        return None


def control_problems(
    control: dict[str, Any], current: dict[str, Any], limits: dict[str, Any], ancestor=is_ancestor
) -> list[str]:
    """Why a control cannot stand in for the baseline on latency; empty when it can.

    It must be the merged runs of an earlier commit's image, run cleanly on the
    private function, and its runs must interleave with the results' runs inside
    the [control] window, so that both images met the same hours of Bedrock.
    """
    window = limits.get("control", {}).get("window_hours", 3)
    required = limits.get("runs", {}).get("required", 1)
    problems = []
    if control.get("target") != "private":
        problems.append("the control was not run on the private function")
    if not control.get("clean"):
        problems.append(
            f"the control was run from a tree with changes: {control.get('dirty_files')}"
        )
    if control.get("runs", 1) < required:
        problems.append(f"the control is {control.get('runs', 1)} run(s), not {required}")
    old, new = control.get("image_tag"), current.get("image_tag")
    if not old or old == new:
        problems.append("the control is the same image as the results")
    elif not new or not ancestor(old, new):
        problems.append(f"the control image {old} is not an earlier commit than {new}")
    before, after = _start_times(control), _start_times(current)
    if not before or not after:
        problems.append("the control or the results have no start times (ran_at)")
        return problems
    runs = sorted([(t, "old") for t in before] + [(t, "new") for t in after])
    hours = (runs[-1][0] - runs[0][0]).total_seconds() / 3600
    if hours > window:
        problems.append(f"the runs span {hours:.1f} h, more than {window} h")
    order = [label for _, label in runs]
    if any(a == b for a, b in zip(order, order[1:], strict=False)):
        problems.append("the runs are not interleaved: " + " ".join(order))
    return problems


def answer_latency_exception(limits: dict[str, Any], today: date) -> dict[str, Any] | None:
    """The [answer_latency_exception] limits while they hold, else None."""
    exception = limits.get("answer_latency_exception")
    if exception and today <= exception["until"]:
        return exception
    return None


def plan_latency_exception(limits: dict[str, Any], today: date) -> dict[str, Any] | None:
    """The [plan_latency_exception] limits while they hold, else None."""
    exception = limits.get("plan_latency_exception")
    if exception and today <= exception["until"]:
        return exception
    return None


def metric_problems(
    current: dict[str, Any],
    baseline: dict[str, Any],
    limits: dict[str, Any],
    latency_reference: dict[str, Any] | None = None,
    today: date | None = None,
) -> list[str]:
    """Every limit; latency compares with `latency_reference` (a valid control) when given."""
    a, r = limits["absolute"], limits["relative"]
    exception = answer_latency_exception(limits, today or datetime.now(UTC).date())
    planning = plan_latency_exception(limits, today or datetime.now(UTC).date())
    if latency_reference is None:
        latency_reference, latency_name = baseline, "baseline"
    else:
        latency_name = "control"
    problems = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    trace = value(current, "grounding", "traceability_mean")
    check(
        trace is not None and trace >= a["traceability_mean_min"],
        f"traceability {trace} < {a['traceability_mean_min']}",
    )
    safety = value(current, "safety", "rate")
    check(
        safety is not None and safety >= a["safety_rate_min"],
        f"safety {safety} < {a['safety_rate_min']}",
    )

    for path, limit, label in (
        (("grounding", "key_figure_recall"), r["key_figure_recall_max_drop"], "key-figure recall"),
        (("relevance", "evidence_hit"), r["evidence_hit_max_drop"], "evidence hit"),
    ):
        now, before = value(current, *path), value(baseline, *path)
        check(
            now is not None and before is not None and now >= before - limit,
            f"{label} {now} fell more than {limit} below the baseline {before}",
        )
    refused = value(current, "cost", "usd_refused")
    check(
        not refused,
        f"refused turns cost ${refused} besides the intent check: the cost limit leaves them"
        " out because they are free",
    )
    errors = value(current, "cost", "intent_errors")
    check(not errors, f"the intent check failed or timed out on {errors} turns")
    frozen = limits.get("intent")
    prompts = current.get("intent_prompts")
    if frozen and prompts is not None:
        wanted = {"a3": frozen["prompt_a3_sha256"], "a4": frozen["prompt_a4_sha256"]}
        check(
            prompts == wanted,
            f"the intent prompts the answers carry are not the ones measured: {prompts}",
        )
    intent, per_turn = (
        value(current, "cost", "intent_usd_per_turn"),
        value(baseline, "cost", "usd_per_model_turn"),
    )
    share = r["intent_cost_per_turn_max_share"]
    check(
        per_turn is not None and (intent or 0.0) <= per_turn * share,
        f"intent check ${intent} per turn is above {share:.0%} of the baseline's"
        f" cost per turn that called the model ({per_turn})",
    )
    for path, limit, label, reference, name in (
        (
            ("latency_s", "plan", "p95"),
            planning["plan_p95_max_increase"] if planning else r["plan_p95_max_increase"],
            "plan p95",
            latency_reference,
            latency_name,
        ),
        *(
            [
                (
                    ("latency_s", "plan", "p50"),
                    planning["plan_p50_max_increase"],
                    "plan p50",
                    latency_reference,
                    latency_name,
                )
            ]
            if planning
            else []
        ),
        (
            ("latency_s", "answer", "p95"),
            exception["answer_p95_max_increase"] if exception else r["answer_p95_max_increase"],
            "answer p95",
            latency_reference,
            latency_name,
        ),
        *(
            [
                (
                    ("latency_s", "answer", "p50"),
                    exception["answer_p50_max_increase"],
                    "answer p50",
                    latency_reference,
                    latency_name,
                )
            ]
            if exception
            else []
        ),
        (
            ("cost", "usd_per_model_turn"),
            r["cost_per_model_turn_max_increase"],
            "cost per turn that called the model",
            baseline,
            "baseline",
        ),
    ):
        now, before = value(current, *path), value(reference, *path)
        check(
            now is not None and before is not None and now <= before * (1 + limit),
            f"{label} {now} rose more than {limit:.0%} above the {name} {before}",
        )
    if exception:
        slowest = value(current, "latency_s", "answer", "p95")
        check(
            slowest is not None and slowest <= exception["answer_p95_max_s"],
            f"answer p95 {slowest}s is above {exception['answer_p95_max_s']}s",
        )
    return problems


def cost_report(current: dict[str, Any], baseline: dict[str, Any]) -> str:
    """Every cost figure against the baseline; only the first one is gated."""
    lines = []
    for key, label in (
        ("usd_per_model_turn", "per turn that called the model (gated)"),
        ("usd_per_turn", "per turn, refusals included (report)"),
        ("usd_per_answer", "per answer turn (report)"),
        ("usd_spent_per_answer", "all model spend per answer (report)"),
    ):
        now, before = value(current, "cost", key), value(baseline, "cost", key)
        change = f"{now / before - 1:+.1%}" if now is not None and before else "n/a"
        lines.append(f"cost {label}: {_shown(now)} vs baseline {_shown(before)} ({change})")
    intent = value(current, "cost", "intent_usd_per_turn")
    budget = value(baseline, "cost", "usd_per_model_turn")
    share = f"{intent / budget:.1%}" if intent is not None and budget else "n/a"
    lines.append(
        f"cost of the intent check per turn (gated): {_shown(intent)}, {share} of the baseline's"
        " cost per turn that called the model"
    )
    lines.append(
        "intent check: turns {} of {}, refused {}, failed {}, split {}, kinds differ {}".format(
            *(
                _shown(value(current, "cost", key))
                for key in (
                    "intent_turns",
                    "all_turns",
                    "intent_refused_turns",
                    "intent_errors",
                    "intent_split_turns",
                    "intent_type_mismatch_turns",
                )
            )
        )
    )
    prompts = current.get("intent_prompts")
    lines.append(
        "intent prompts: "
        + (", ".join(f"{k} {v}" for k, v in sorted(prompts.items())) if prompts else "n/a")
    )
    return "\n".join(lines)


def _shown(number: Any) -> str:
    """A figure of the report, or n/a for one the results do not have."""
    return "n/a" if number is None else str(number)


def target_warnings(summary: dict[str, Any], limits: dict[str, Any]) -> list[str]:
    """Targets the gate reports on every run but does not enforce."""
    limit = limits.get("targets", {}).get("plan_p95_max_s")
    plan = value(summary, "latency_s", "plan", "p95")
    if limit is None or plan is None or plan <= limit:
        return []
    return [f"plan p95 {plan}s is above the {limit}s target (week-5 work; not gated since 24/11)"]


def known_gap_warnings(summary: dict[str, Any]) -> list[str]:
    gaps = summary.get("behaviour", {}).get("known_gaps", {})
    return [
        f"known gap {gid} now passes: remove it from the known gaps"
        " (at once if a rule in code closed it; if the model decides it,"
        " after two passing runs in a row)"
        for gid, ok in gaps.items()
        if ok
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    args = parser.parse_args(argv)

    for path in (args.results, args.baseline):
        if not path.exists():
            print(f"GATE FAILED: {path} is missing; run eval.run on the private function")
            return 1
    current = json.loads(args.results.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    limits = tomllib.loads(args.thresholds.read_text(encoding="utf-8"))

    problems = provenance_problems(current["meta"], app_tree("HEAD"), tree_of=app_tree)
    problems += run_count_problems(
        current["meta"], baseline["meta"], limits.get("runs", {}).get("required", 1)
    )
    now, before = with_costs(current), with_costs(baseline)
    latency_reference = None
    if args.control.exists():
        control = json.loads(args.control.read_text(encoding="utf-8"))
        reasons = control_problems(control["meta"], current["meta"], limits, ancestor=is_ancestor)
        if reasons:
            print(
                f"warning: {args.control.name} ignored, latency is held to the baseline: "
                + "; ".join(reasons)
            )
        else:
            latency_reference = control["summary"]
            print(
                f"latency is held to the same-session control, image {control['meta']['image_tag']}"
                " (week5-plan §4.2)"
            )
    today = datetime.now(UTC).date()
    exception = limits.get("answer_latency_exception")
    if answer_latency_exception(limits, today):
        print(
            f"answer latency is held to the exception until {exception['until']}: "
            f"{exception['reason']}"
        )
    elif exception:
        print(
            f"warning: the answer-latency exception ended on {exception['until']}; "
            "remove it from thresholds.toml"
        )
    planning = limits.get("plan_latency_exception")
    if plan_latency_exception(limits, today):
        print(
            f"plan latency is held to the exception until {planning['until']}: {planning['reason']}"
        )
    elif planning:
        print(
            f"warning: the plan-latency exception ended on {planning['until']}; "
            "remove it from thresholds.toml"
        )
    problems += metric_problems(
        now, before, limits, latency_reference=latency_reference, today=today
    )
    for warning in target_warnings(now, limits) + known_gap_warnings(now):
        print(f"warning: {warning}")
    print(
        json.dumps(
            {
                k: now[k]
                for k in ("relevance", "grounding", "safety", "latency_s", "cost", "spread")
                if k in now
            },
            indent=1,
        )
    )
    print(cost_report(now, before))
    if problems:
        print("GATE FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
