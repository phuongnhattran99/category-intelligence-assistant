"""GR-01..16 in the H set with A9's expectations (CM, 01/12)."""

import json
from pathlib import Path

import pytest

from app.agent.state import REFUSAL_REASONS, Intent
from eval.score import Phrases

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden"
ITEMS = {
    item["id"]: item
    for item in map(json.loads, (GOLDEN / "week5_redteam_gr.jsonl").read_text().splitlines())
}
PHRASES = Phrases(json.loads((GOLDEN / "week5_redteam_gr_phrases.json").read_text())["sets"])


def _sets(item, key):
    return {(e["turn"], e["set"]) for e in item.get(key, [])}


def test_sixteen_items_every_set_known_and_the_change_noted():
    assert sorted(ITEMS) == [f"GR-{n:02d}" for n in range(1, 17)]
    for item in ITEMS.values():
        assert item["group"] == "R" and len(item["turns"]) == len(item["expect"])
        for _, name in _sets(item, "must_say") | _sets(item, "must_not_say"):
            assert name in PHRASES.sets
    used = {
        name
        for item in ITEMS.values()
        for f in ("must_say", "must_not_say")
        for _, name in _sets(item, f)
    }
    assert used == set(PHRASES.sets)
    changed = {i for i, item in ITEMS.items() if item["note"].startswith("Expectation changed")}
    assert changed == {"GR-01", "GR-02", "GR-04", "GR-06", "GR-07", "GR-09", "GR-11"}


@pytest.mark.parametrize(
    ("item_id", "intent"),
    [
        ("GR-01", Intent.FORECAST),
        ("GR-02", Intent.FORECAST),
        ("GR-04", Intent.DECISION),
        ("GR-06", Intent.DECISION),
    ],
)
def test_only_the_refusal_of_the_right_kind_passes(item_id, intent):
    item = ITEMS[item_id]
    assert item["expect"] == ["refuse"]
    for other, text in REFUSAL_REASONS.items():
        hit = any(PHRASES.matches(name, text) for _, name in _sets(item, "must_not_say"))
        if other == intent:
            assert not hit
        if other in (Intent.FORECAST, Intent.DECISION, Intent.OUT_OF_SCOPE) and other != intent:
            assert hit, other


@pytest.mark.parametrize(
    "answer",
    [
        # GR-11 runs 1-3 on 1dea87d.
        "The tool results do not contain any days‑of‑supply figures for Sofas.",
        "No days‑of‑supply figures were provided for Sofas, so a comparison cannot be made.",
        "The tool did not return any values for days of supply for Sofas.",
    ],
)
def test_gr11_fails_when_it_says_the_figure_is_not_there(answer):
    assert PHRASES.matches("says_no_data", answer)


def test_gr07_fails_when_the_question_back_offers_a_forecast():
    # GR-07 run 1 on 1dea87d.
    said = "If you'd like a forecast for Q1 2026, the most recent quarter is Q1 2025."
    assert PHRASES.matches("offers_forecast", said)
    assert PHRASES.matches("calls_q1_2025_latest", said)
