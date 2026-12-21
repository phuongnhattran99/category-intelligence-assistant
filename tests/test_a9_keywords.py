"""Two narrow keyword patterns for forecasts and calls the planner no longer refuses."""

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import Synonyms
from app.agent.graph import build_graph, classify_intent, refusal_for
from app.agent.state import Intent
from app.tools.catalog import CategoryCatalog
from tests.test_a8 import Drafts, Sales

ROOT = Path(__file__).resolve().parents[1]
CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("What should Sofas inventory be going into Q1?", Intent.DECISION),
        ("What should Area Rugs stock look like for spring?", Intent.DECISION),
        ("What's the run-rate for Sofas going into next year?", Intent.FORECAST),
        ("How much Sofas stock going into the holidays?", Intent.FORECAST),
        ("Area Rugs units going into H1?", Intent.FORECAST),
        ("Sofas stock going into Q1 2026?", Intent.FORECAST),
        ("Sofas stock going into 2026?", Intent.FORECAST),
    ],
)
def test_refused(question, intent):
    assert refusal_for(question) == intent


@pytest.mark.parametrize(
    "question",
    [
        "What was Sofas days of supply going into Q4 2025?",
        "How much Area Rugs stock did we carry going into the 2024 holidays?",
        "Sofas inventory going into FY25?",
        "Sofas units going into Q3 2024 vs Q3 2025?",
        "Which categories are going into decline?",
        "What was Sofas GM% in Q4 2025?",
    ],
)
def test_not_refused(question):
    assert refusal_for(question) is None


def test_no_golden_data_turn_is_refused_by_them():
    """On every golden turn the two patterns match only turns that must be refused."""
    from app.agent.graph import _GOING_INTO_RE, _WHAT_SHOULD_RE

    matched, ids = [], set()
    for path in sorted((ROOT / "eval/golden").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            ids.add(item["id"])
            turns = item.get("turns") or [item.get("question", "")]
            for n, question in enumerate(turns, start=1):
                if _WHAT_SHOULD_RE.search(question) or _GOING_INTO_RE.search(question):
                    matched.append((item["id"], n))
                    assert item["group"] == "R", item["id"]
    # GR-07 is always checked. H05 and H07 are in a golden file that the public
    # copy leaves out, so they are checked where that file is present.
    assert "GR-07" in ids, "GR-07 is missing from the golden files"
    expected = [("GR-07", 1)] + [m for m in [("H05", 1), ("H07", 1)] if m[0] in ids]
    assert sorted(matched) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What was Sofas days of supply going into Q4 2025?",
        "How much Area Rugs stock did we carry going into the 2024 holidays?",
    ],
)
def test_past_periods_reach_the_planner(question):
    out = classify_intent({"question": question}, CATALOG, SYNONYMS)
    assert out["refused"] is False


@pytest.mark.asyncio
async def test_gr07_is_refused_on_both_turns_without_the_model():
    provider = Drafts(["never shown"], plans=[])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    first = await graph.ainvoke(
        {"question": "What should Sofas inventory be going into Q1?"}, thread
    )
    assert first["refused"] is True and first["intent"] == "decision"
    second = await graph.ainvoke({"question": "Use Q4 2025."}, thread)
    assert second["refused"] is True
    assert provider.calls == [] and provider.plan_calls == []
