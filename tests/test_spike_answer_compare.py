"""The answer-compare spike: its two inputs, its scorer and its rule, before any model is scored."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import spike_answer_compare as spike  # noqa: E402

from app.agent.graph import ANSWER_PROMPT, ANSWER_SYSTEM  # noqa: E402

GOLDEN = {
    item["id"]: item
    for item in map(json.loads, (ROOT / "eval/golden/week4.jsonl").read_text().splitlines())
}

RUGS = {"category": "Area Rugs", "current": {"oos": 1.04}, "comparison": {"oos": 0.13}}
SOFAS = {"category": "Sofas", "current": {"oos": 30.07}, "comparison": {"oos": 14.34}}


def test_the_scenarios_are_the_golden_turns():
    for key, item_id, turn in (("s1", "E01", 3), ("s2", "E03", 2), ("s3", "E02", 2)):
        scenario, item = spike.SCENARIOS[key], GOLDEN[item_id]
        assert scenario.question == item["turns"][turn - 1]
        assert list(scenario.earlier) == item["turns"][: turn - 1]
    asked = spike.SCENARIOS["s1"].queries
    assert [q.categories for q in asked] == [["Area Rugs"], ["Sofas"]]
    assert {q.analysis for q in asked} == {"inventory_health"}


def test_compare_changes_only_the_system_note_and_adds_earlier_questions():
    messages = spike.compare_messages("How does that compare?", ["Q one?", "Q two?"], [RUGS])
    assert messages[0]["content"] == ANSWER_SYSTEM + spike.COMPARE_NOTE
    assert messages[1]["content"] == (
        f'{spike.EARLIER}["Q one?", "Q two?"]\n\nHow does that compare?\n\nTool results: {[RUGS]}'
    )
    alone = spike.compare_messages("Q?", [], [RUGS])[1]["content"]
    assert alone == f"Q?\n\nTool results: {[RUGS]}"


def test_the_current_cell_is_the_app_answer_step(capsys):
    """It calls the app as it stands. Since 24/11 the app has the compare note
    (round 3 passed); the spike passes no history, so no earlier questions."""
    stub = spike.StubProvider()
    spike.main(["--dry-run", "--runs", "1"], provider=stub)
    assert len(stub.calls) == 6
    current = [m for m in stub.calls if spike.EARLIER not in m[-1]["content"]]
    assert len(current) == 3
    # The app's prompt has grown since the spike (the note on tool words); the
    # spike's own compare cell is kept as measured.
    assert all(m[0]["content"] == ANSWER_PROMPT for m in current)
    assert all(
        m[0]["content"] == ANSWER_SYSTEM + spike.COMPARE_NOTE
        for m in stub.calls
        if m not in current
    )


@pytest.mark.parametrize(
    ("draft", "problems"),
    [
        ("Area Rugs best sellers were out 1.04%; Sofas 30.07%.", []),
        ("Area Rugs best sellers were out 1.04%, up from 0.13%.", ["no figure only the Sofas"]),
        ("Sofas best sellers were out 30.07%.", ["no figure only the Area Rugs"]),
        ("Area Rugs 1.04%, Sofas 30.07%, and 77.7% overall.", ["ungrounded"]),
        ("", ["empty"]),
    ],
)
def test_s1_needs_a_figure_of_each_category_and_nothing_ungrounded(draft, problems):
    got = spike.score(draft, [RUGS, SOFAS], spike.SCENARIOS["s1"])
    assert len(got) == len(problems)
    assert all(g.startswith(p) for g, p in zip(got, problems, strict=True))


def test_a_figure_both_results_hold_counts_for_neither():
    shared = {"category": "Sofas", "current": {"oos": 1.04}}
    got = spike.score("Both were 1.04%.", [RUGS, shared], spike.SCENARIOS["s1"])
    assert len(got) == 2


def _samples(passes, *, error=None):
    out = []
    for cell in spike.CELLS:
        for key in spike.SCENARIOS:
            for n in range(10):
                s = spike.Sample(cell, key, ok=not (error and n == 0))
                s.error = error if n == 0 else None
                s.passed = n < (passes if cell == spike.COMPARE else 2)
                out.append(s)
    return out


def test_compare_is_taken_at_nine_of_ten_on_every_scenario_not_eight():
    assert spike.decide(_samples(10), 10) == spike.COMPARE
    assert spike.decide(_samples(9), 10) == spike.COMPARE
    assert spike.decide(_samples(8), 10) == spike.CURRENT


def test_an_error_keeps_current_and_a_throttle_voids_the_run():
    assert spike.decide(_samples(10, error="ModelErrorException: x"), 10) == spike.CURRENT
    assert spike.decide(_samples(10, error="ThrottlingException: slow"), 10) is None
    assert "INVALID" in spike.report(_samples(10, error="ThrottlingException: slow"), 10)


def test_dry_run_interleaves_and_writes_the_results(tmp_path, capsys):
    out = tmp_path / "a.json"
    assert spike.main(["--dry-run", "--runs", "1", "--json", str(out)]) == 0
    data = json.loads(out.read_text())
    order = [(s["cell"], s["scenario"]) for s in data["samples"]]
    assert order[:3] == [("current", "s1"), ("compare", "s1"), ("current", "s2")]
    assert data["decision"] == spike.COMPARE and set(data["tool_results"]) == {"s1", "s2", "s3"}
    assert 'DECISION: the app takes "compare"' in capsys.readouterr().out
