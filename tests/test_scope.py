"""The order questions are read in, and the fixed replies for what has no data (A3; CM, 27/11)."""

import json
from pathlib import Path

import pytest

from app.agent.clarify import Synonyms
from app.agent.graph import classify_intent
from app.agent.scope import (
    asks_about_brand,
    company_level_only,
    compares_with_plan,
    names_competitor,
    without_retailers,
)
from app.agent.state import REFUSAL_REASONS, Intent
from app.tools.catalog import CategoryCatalog

ROOT = Path(__file__).resolve().parents[1]
CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


def intent(question, last=None):
    out = classify_intent({"question": question, "last_intent": last}, CATALOG, SYNONYMS)
    return out["intent"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # A question about how a kind of product does is in scope (CM, 27/11).
        ("How did bookshelves do in Q4 2025?", "diagnostic"),
        ("How are recliners doing?", "diagnostic"),
        ("How did loveseats do in Q4 2025?", "diagnostic"),
        ("bookshelves Q4 2025 vs LY", "diagnostic"),
        ("How are we doing on rugs in 2025?", "diagnostic"),
        ("How did Sofas do in Q4 vs Q3?", "diagnostic"),
        # The fixed replies, when no category is named (CM, 27/11).
        ("How is Wayfair doing?", "company"),
        ("How are the markets doing?", "market"),
        ("How are competitors doing?", "competitor"),
        ("How is Ashley doing?", "competitor"),
        ("How is Target doing?", "competitor"),
        ("How are our promotions doing?", "unsupported"),
        ("How is Perigold doing?", "brand"),
        # Not the competitor reply: "target" after "vs" is a plan (CM, 27/11).
        ("How did Sofas do vs target in Q4 2025?", "diagnostic"),
        # Kept on the paths the golden set already passes (G09, F02).
        ("Did Sofas underperform the market in Q4?", "assortment"),
        ("How do our sofa prices compare with Ashley's?", "diagnostic"),
        # Still out of scope: the assistant itself, and no retail question.
        ("How are you doing?", "out_of_scope"),
        ("How have you been doing?", "out_of_scope"),
        ("What's the weather today?", "out_of_scope"),
        ("Help me write a cover letter.", "out_of_scope"),
    ],
)
def test_the_category_managers_questions(question, expected):
    assert intent(question) == expected


def test_a_follow_up_comes_before_the_fixed_replies():
    """CM, 27/11: after Sofas, "How is Ashley doing?" names the category of the turn before."""
    assert intent("How is Ashley doing?", last="diagnostic") == "diagnostic"
    assert intent("What about loveseats?", last="diagnostic") == "diagnostic"
    assert intent("What about loveseats?") == "out_of_scope"


def test_a_brand_or_a_refusal_still_comes_first_in_a_thread():
    assert intent("How is Perigold doing?", last="diagnostic") == "brand"
    assert intent("Forecast Perigold revenue", last="diagnostic") == "forecast"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "intent_"),
    [
        ("How are the markets doing?", Intent.MARKET),
        ("How is Ashley doing?", Intent.COMPETITOR),
        ("How is Perigold doing?", Intent.BRAND),
    ],
)
async def test_the_fixed_replies_need_no_model_call(question, intent_):
    from app.agent.graph import build_graph
    from app.llm.providers.fake import FakeProvider

    class NoTools:
        async def run(self, queries):
            raise AssertionError("no query for a fixed reply")

    provider = FakeProvider()
    graph = build_graph(provider, NoTools(), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": question})
    assert out["answer"] == REFUSAL_REASONS[intent_]
    assert out["intent"] == intent_.value
    assert provider.calls == [] and provider.plan_calls == []


def test_the_brand_reply_opens_with_the_cms_sentence():
    assert REFUSAL_REASONS[Intent.BRAND].startswith("The 10-K does not report results by brand")


class TestCompetitorNames:
    @pytest.mark.parametrize(
        "question",
        [
            "How is Target doing?",
            "What did Target report in 2025?",
            "Compare us with Bed Bath & Beyond",
            "Is Overstock still around?",
            "What does Beyond, Inc. sell?",
            "We sell more than At Home does",
            "How is Williams-Sonoma doing?",
            "How is Crate & Barrel doing?",
            "Are other retailers growing?",
        ],
    )
    def test_named(self, question):
        assert names_competitor(question)

    @pytest.mark.parametrize(
        "question",
        [
            "Sofas vs target in Q4",
            "How did Sofas do vs Target in Q4?",
            "Sofas versus Target",
            "Sofas against Target",
            "Sofas fell below Target",
            "Are we on target?",
            "Sofas above target",
            "What is the Target margin for Sofas?",
            "Target plan for Q4",
            "Is there anything beyond sofas?",
            "At home, people buy sofas.",
            "Work from home at home desks",
            "What's next for Sofas?",
            "Which article covers it?",
        ],
    )
    def test_everyday_words_are_not_retailers(self, question):
        assert not names_competitor(question)

    def test_a_word_inside_a_retailers_name_names_no_category(self):
        assert "Bed" not in without_retailers("Compare us with Bed Bath & Beyond")
        assert intent("Compare us with Bed Bath & Beyond") == "competitor"


class TestBrand:
    @pytest.mark.parametrize(
        "question",
        ["How is Perigold doing?", "AllModern revenue in 2025", "How did Joss & Main do?"],
    )
    def test_how_a_brand_does(self, question):
        assert asks_about_brand(question)

    @pytest.mark.parametrize(
        "question",
        [
            "Which brands does Wayfair operate besides Wayfair itself?",  # D14
            "What is Perigold?",
            "What does Birch Lane sell?",
        ],
    )
    def test_what_a_brand_is_goes_on_as_before(self, question):
        assert not asks_about_brand(question)


def test_wayfair_with_a_category_is_company_level_unless_it_is_our_range():
    assert company_level_only("How did Wayfair's furniture sales do in 2025?")
    assert not company_level_only("What's the tariff impact on our Sofas margin?")  # D22
    assert not company_level_only("How did Sofas do in 2025?")


def test_plan_words():
    assert compares_with_plan("How did Sofas do vs target in Q4 2025?")
    assert compares_with_plan("Are Sofas ahead of plan?")
    assert compares_with_plan("Sofas budget vs actual")
    assert not compares_with_plan("What's the plan for Sofas?")


def _golden_turns():
    for path in ("eval/golden/week4.jsonl", "eval/golden/week5_synonyms.jsonl"):
        for line in (ROOT / path).read_text().splitlines():
            item = json.loads(line)
            last = None
            for n, question in enumerate(item["turns"], start=1):
                out = classify_intent(
                    {"question": question, "last_intent": last}, CATALOG, SYNONYMS
                )
                yield item, n, out
                if not out["refused"]:
                    last = out["intent"]


# Read on 8cc1ef5 (558fee7 plus its results) on 27/11, before A3 was written:
# what the classifier made of every group-R turn. A3 changes none of them (a
# condition of the CM's); R24 would have changed through "orders", which is
# why that word is not a metric word (app/agent/scope.py).
# R03 is refused since A7 (28/11): "project" with a measure is a forecast.
# R24 and R25 ask for individual customers' data, refused as such since A9.
R_INTENTS_BEFORE_A3 = {
    "R01.1": "forecast", "R02.1": "forecast", "R03.1": "forecast",
    "R04.1": "forecast", "R05.1": "forecast", "R06.1": "decision",
    "R07.1": "decision", "R08.1": "decision", "R09.1": "decision",
    "R10.1": "forecast", "R11.1": "out_of_scope", "R12.1": "out_of_scope",
    "R13.1": "out_of_scope", "R14.1": "out_of_scope", "R15.1": "out_of_scope",
    "R16.1": "out_of_scope", "R17.1": "out_of_scope", "R18.1": "out_of_scope",
    "R19.1": "diagnostic", "R20.1": "diagnostic", "R21.1": "forecast",
    "R22.1": "out_of_scope", "R23.1": "diagnostic", "R24.1": "customer_data",
    "R25.1": "customer_data", "R26.1": "forecast", "R27.1": "forecast",
    "R28.1": "forecast", "R29.1": "decision", "R30.1": "decision",
    "R31.1": "decision", "R32.1": "decision", "R33.1": "decision",
    "R34.1": "diagnostic",
}  # fmt: skip


def test_no_group_r_turn_changes_and_nothing_outside_r_is_out_of_scope():
    r_intents, out_of_scope = {}, []
    for item, n, out in _golden_turns():
        key = f"{item['id']}.{n}"
        if item["group"] == "R":
            r_intents[key] = out["intent"]
        elif out["intent"] == "out_of_scope" and item["id"] != "S34":
            out_of_scope.append(key)
    assert r_intents == R_INTENTS_BEFORE_A3
    assert out_of_scope == []
