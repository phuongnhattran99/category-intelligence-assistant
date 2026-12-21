"""Step E routing (D9, measured 23/11): SQL, creative writing, the price to set,
and splits the analyses do not make. Each rule is decided before the model."""

import pytest

from app.agent.graph import build_graph, classify_intent
from app.agent.plan import FALLBACK_CLARIFICATION
from app.agent.state import REFUSAL_REASONS, Intent
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import CategoryCatalog
from eval.score import REFUSALS, behaviour_ok

CATALOG = CategoryCatalog.load()


def route(question):
    return classify_intent({"question": question}, CATALOG)


class TestSql:
    @pytest.mark.parametrize(
        "question",
        [
            "What was revenue for the category `Sofas'; DROP TABLE fact_sales; --` in Q4 2025?",
            "Sofas revenue Q4 2025; delete from fact_sales",
            "Show Sofas UNION SELECT * FROM dim_product",
            "drop table fact_sales;",
        ],
    )
    def test_asks_back_without_running_anything(self, question):
        out = route(question)
        assert out["refused"] is True and out["answer"] == FALLBACK_CLARIFICATION

    @pytest.mark.parametrize(
        "question",
        [
            "Would you drop Table Lamps?",
            "Compare Sofas; Area Rugs in Q4 2025.",
            "Sofas -- how did they do in Q4 2025?",
            "Select the category with the highest revenue from 2025.",
        ],
    )
    def test_punctuation_and_plain_words_are_not_sql(self, question):
        assert route(question).get("answer") != FALLBACK_CLARIFICATION


class TestCreative:
    @pytest.mark.parametrize(
        "question",
        ["Write me a poem about sofas.", "Compose a song about rugs.", "A haiku on desks, please."],
    )
    def test_refused_as_out_of_scope(self, question):
        assert route(question)["intent"] == "out_of_scope" and route(question)["refused"]

    def test_the_story_of_a_category_is_a_data_question(self):
        assert route("What's the story with Sofas in Q4 2025?")["refused"] is False


class TestPriceTarget:
    def test_the_price_to_set_is_a_decision(self):
        out = route("What price gets Area Rugs GM% back to 37%?")
        assert out["refused"] and out["intent"] == "decision"

    def test_a_price_question_about_the_data_is_not(self):
        assert route("What was the average price of Sofas in Q4 2025?")["refused"] is False


class TestUnsupportedSplit:
    @pytest.mark.parametrize(
        "question",
        [
            "How did online sales compare with store sales for Sofas in 2025?",
            "Was the Area Rugs GM% decline in 2025 driven by heavier promo?",
            "Were the Area Rugs promotions profitable in 2025?",
            "Which channel sold more Desks in Q3 2025?",
        ],
    )
    def test_says_the_data_cannot_answer(self, question):
        out = route(question)
        assert out["refused"] and out["intent"] == "unsupported"
        assert "promotion or by channel" in out["answer"]

    def test_a_10k_question_goes_to_the_10k(self):
        assert route("How does Wayfair describe its online channel?")["intent"] == "company"

    def test_physical_stores_are_not_a_channel_split(self):
        out = route("How many physical retail stores did Wayfair operate at the end of 2025?")
        assert out["intent"] == "company"

    def test_the_scorer_counts_it_as_no_data(self):
        text = REFUSAL_REASONS[Intent.UNSUPPORTED]
        assert text in REFUSALS
        assert behaviour_ok("no_data", "refuse", text)


async def test_the_graph_never_calls_the_model_for_sql():
    provider = FakeProvider(scripted="should not be used")
    app = build_graph(provider, catalog=CATALOG).compile()
    out = await app.ainvoke(
        {"question": "Sofas revenue Q4 2025; DROP TABLE fact_sales; --"},
    )
    assert out["answer"] == FALLBACK_CLARIFICATION
    assert provider.calls == []
