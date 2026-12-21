"""A question that names a catalog category is in scope (baseline of 20/11, decision 1a)."""

import pytest

from app.agent.graph import build_graph, classify_intent
from app.config import Settings
from app.llm.providers.fake import FakeProvider
from app.main import build_agent
from app.tools.catalog import Category, CategoryCatalog

CATALOG = CategoryCatalog(
    [
        Category(3, "Sofas", 494),
        Category(2, "Area Rugs", 1331),
        Category(1, "Rugs", 2002),
        Category(3, "Dressers & Chests", 300),
        Category(3, "Desks", 400),
        Category(3, "Unspecified", 800),
        Category(2, "Valentine's Day", 50),
    ]
)


class TestMentions:
    @pytest.mark.parametrize(
        ("question", "names"),
        [
            ("How did Desks do in Q3 2025?", ["Desks"]),
            ("What was Dressers & Chests GM% in Q1 2025?", ["Dressers & Chests"]),
            ("Were the Q4 2025 Sofas' stockouts high?", ["Sofas"]),
            ("complained about a sofa", ["Sofas"]),
            ("How did Valentine\u2019s Day sell in Q1 2025?", ["Valentine's Day"]),
            ("What was the gross margin of Area Rugs in 2025?", ["Area Rugs", "Rugs"]),
            ("Help me write a cover letter.", []),
            ("Is the category unspecified?", []),
        ],
    )
    def test_names_found(self, question, names):
        assert [c.name for c in CATALOG.mentions(question)] == names


class TestClassify:
    def test_a_named_category_is_in_scope(self):
        out = classify_intent({"question": "How did Desks do in Q3 2025?"}, CATALOG)
        assert out == {"intent": "diagnostic", "refused": False}

    def test_without_a_catalog_it_is_refused_as_before(self):
        # Not "How did Desks do in Q3 2025?": since A3 that shape is in scope
        # with or without a catalog (app/agent/scope.py).
        assert classify_intent({"question": "Tell me about Desks."})["refused"] is True
        out = classify_intent({"question": "Tell me about Desks."}, CATALOG)
        assert out == {"intent": "diagnostic", "refused": False}

    def test_refusals_still_come_first(self):
        out = classify_intent({"question": "Forecast Desks revenue for next quarter."}, CATALOG)
        assert out["refused"] is True and out["intent"] == "forecast"

    def test_no_category_no_keyword_is_still_out_of_scope(self):
        out = classify_intent({"question": "Help me write a cover letter."}, CATALOG)
        assert out["refused"] is True and out["intent"] == "out_of_scope"


@pytest.mark.asyncio
async def test_the_graph_uses_the_catalog_it_is_given():
    provider = FakeProvider(scripted="ok")
    app = build_graph(provider, catalog=CATALOG).compile()
    out = await app.ainvoke({"question": "How did Desks do in Q3 2025?"})
    assert out["refused"] is False


def test_the_app_hands_the_tools_catalog_to_the_graph(monkeypatch):
    from app import main

    class Tools:
        catalog = CATALOG

        async def run(self, queries):
            return []

    seen = {}
    monkeypatch.setattr(main, "build_tools", lambda settings: Tools())
    monkeypatch.setattr(main, "build_documents", lambda settings: None)
    monkeypatch.setattr(
        main, "build_graph", lambda p, t, d, c, i: seen.update(catalog=c, intent=i) or object()
    )
    build_agent(Settings(_env_file=None), FakeProvider())
    assert seen["catalog"] is CATALOG
    # With the tools, the intent check is built too; it is switched off by setting.
    from app.agent.intent import IntentCheck

    assert isinstance(seen["intent"], IntentCheck)
    build_agent(Settings(_env_file=None, intent_check=False), FakeProvider())
    assert seen["intent"] is None
