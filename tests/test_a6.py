"""A6 (CM, 28/11): 29 February, named periods in the plan, tariffs by category."""

from datetime import date

import pytest

from app.agent.clarify import PERIOD_QUESTION, Synonyms
from app.agent.graph import (
    GUARDED_PROMPTS,
    PERIODS_REMINDER,
    TARIFF_NOTE,
    TARIFF_QUESTION,
    build_graph,
)
from app.agent.periods import (
    extend_leap_february,
    missing_periods,
    named_periods,
    says_year_has_no_data,
)
from app.agent.plan import SalesQuery
from app.agent.scope import asks_tariff_by_category
from app.llm.provider import EventType, PlanResponse, StreamEvent, ToolCall
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import ToolOutcome

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


def q(start, end, compare_to="none"):
    return SalesQuery(
        analysis="category_summary",
        categories=["Sofas"],
        period_start=date(*start),
        period_end=date(*end),
        compare_to=compare_to,
    )


class TestLeapFebruary:
    FEB_2024 = q((2024, 2, 1), (2024, 2, 28))

    @pytest.mark.parametrize(
        "question",
        [
            "Sofas Feb 2025 vs Feb 2024",
            "Sofas February 2024",
            "Sofas Q1 2024",
            "Sofas YTD 2024",
            "Sofas 2024",
        ],
    )
    def test_a_named_february_gets_its_29th(self, question):
        (got,), n = extend_leap_february(question, [self.FEB_2024])
        assert got.period_end == date(2024, 2, 29) and n == 1

    def test_from_january(self):
        (got,), _ = extend_leap_february("Sofas Q1 2024", [q((2024, 1, 1), (2024, 2, 28))])
        assert got.period_end == date(2024, 2, 29)

    @pytest.mark.parametrize(
        "question",
        [
            "Sofas Feb 1-28, 2024",
            "Sofas 1 Feb to 28 Feb 2024",
            "Sofas 2/1 to 2/28 2024",
            "Sofas Q4 sales",
        ],
    )
    def test_a_day_the_user_wrote_or_no_february_named_is_kept(self, question):
        (got,), n = extend_leap_february(question, [self.FEB_2024])
        assert got.period_end == date(2024, 2, 28) and n == 0

    def test_not_a_leap_year_or_not_from_the_first(self):
        queries = [q((2025, 2, 1), (2025, 2, 28)), q((2024, 2, 10), (2024, 2, 28))]
        got, n = extend_leap_february("Sofas Feb 2024 vs Feb 2025", queries)
        assert got == queries and n == 0


class TestNamedPeriods:
    def test_names(self):
        labels = [
            n.label for n in named_periods("Q4 2025 vs Q4 2024, H1 2025, Feb 2024, FY25, 2026")
        ]
        assert labels == ["Q4 2025", "Q4 2024", "H1 2025", "Feb 2024", "2025"]

    def test_s09_2024_against_2023_misses_2025(self):
        assert missing_periods(
            "Area rugs GM% 2025 vs 2024", [q((2024, 1, 1), (2024, 12, 31), "same_period_last_year")]
        ) == ["2025"]

    def test_a_range_across_both_years_is_neither(self):
        plan = [q((2024, 1, 1), (2025, 12, 31), "same_period_last_year")]
        assert missing_periods("Area rugs GM% 2025 vs 2024", plan) == ["2025", "2024"]

    @pytest.mark.parametrize(
        "question",
        [
            "Sofas Dec 2024 to Feb 2025",
            "Sofas from 2024 through 2025",
            "Sofas Dec 2024 - Feb 2025",
            "Sofas between Dec 2024 and Feb 2025",
        ],
    )
    def test_a_range_the_user_asked_for_reaches_into_each_period(self, question):
        assert missing_periods(question, [q((2024, 12, 1), (2025, 2, 28))]) == []
        assert missing_periods(question, [q((2023, 12, 1), (2024, 2, 29))]) != []

    def test_the_right_plan_misses_nothing(self):
        assert (
            missing_periods(
                "Area rugs GM% 2025 vs 2024",
                [q((2025, 1, 1), (2025, 12, 31), "same_period_last_year")],
            )
            == []
        )
        assert (
            missing_periods(
                "Sofas Q4 2025 vs Q4 2024",
                [q((2025, 10, 1), (2025, 12, 31), "same_period_last_year")],
            )
            == []
        )
        # A month of a named year is a period within it.
        assert missing_periods("Sofas monthly 2025", [q((2025, 1, 1), (2025, 1, 31))]) == []


@pytest.mark.parametrize(
    ("sentence", "said"),
    [
        ("I don't have any data for 2025, so I can't provide a comparison.", True),
        ("No comparative figure is provided for 2024.", True),
        ("2025 data is not available.", True),
        ("Net revenue was 3,644,085.66 in 2025.", False),
        ("Inventory data is not available.", False),
    ],
)
def test_no_data_for_a_year_of_the_data(sentence, said):
    assert says_year_has_no_data(sentence) is said


@pytest.mark.parametrize(
    ("question", "fires"),
    [
        ("What's the tariff impact on our Sofas margin?", True),  # D22
        ("How are duties affecting beds?", True),  # a synonym-table word
        ("How are changes in U.S. trade policy and tariffs affecting Wayfair?", False),  # D02
        ("Sofas margin in Q4 2025", False),
    ],
)
def test_tariff_by_category(question, fires):
    assert asks_tariff_by_category(question, CATALOG, SYNONYMS) is fires


def test_the_added_texts_are_guarded():
    assert TARIFF_QUESTION in GUARDED_PROMPTS and PERIODS_REMINDER in GUARDED_PROMPTS


# -- the graph ---------------------------------------------------------------


class Sales:
    def __init__(self):
        self.calls = []

    async def run(self, queries):
        self.calls.append(queries)
        return [
            ToolOutcome(
                {"tool": "query_sales", "category": n, "gross_margin_pct": 28.3},
                {"tool": "query_sales", "category": n, "is_synthetic": True},
            )
            for qq in queries
            for n in qq.categories
        ]


class Drafts(FakeProvider):
    def __init__(self, drafts, plans):
        super().__init__(plans=plans)
        self.drafts = list(drafts)

    async def stream(self, messages, *, tools=None, max_tokens=1024):
        self.calls.append(messages)
        yield StreamEvent(EventType.TOKEN, {"text": self.drafts.pop(0)})
        yield StreamEvent(EventType.DONE, {})


def plan(start, end, compare_to="none", name="Sofas"):
    query = {
        "analysis": "category_summary",
        "categories": [name],
        "period_start": start,
        "period_end": end,
        "compare_to": compare_to,
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


async def run(provider, question, sales=None):
    return (
        await build_graph(provider, sales or Sales(), catalog=CATALOG)
        .compile()
        .ainvoke({"question": question})
    )


@pytest.mark.asyncio
async def test_p09_february_2024_is_queried_to_the_29th():
    sales = Sales()
    provider = Drafts(["Margin was 28.3%."], plans=[plan("2024-02-01", "2024-02-28")])
    out = await run(provider, "Sofas GM% Feb 2024?", sales)
    assert sales.calls[0][0].period_end == date(2024, 2, 29)
    assert out["period_extended"] == 1
    assert out["answer"].startswith("Category: Sofas\nPeriod: Feb 2024\n")


@pytest.mark.asyncio
async def test_s09_a_wrong_year_is_planned_again():
    provider = Drafts(
        ["Margin was 28.3%."],
        plans=[
            plan("2024-01-01", "2024-12-31", "same_period_last_year", "Area Rugs"),
            plan("2025-01-01", "2025-12-31", "same_period_last_year", "Area Rugs"),
        ],
    )
    out = await run(provider, "Area rugs GM% 2025 vs 2024")
    assert len(provider.plan_calls) == 2
    assert provider.plan_calls[1]["messages"][-1]["content"].endswith(
        PERIODS_REMINDER.format("2025")
    )
    assert out["plan"][0]["period_start"] == "2025-01-01"


@pytest.mark.asyncio
async def test_s09_still_wrong_asks_for_the_period_with_no_figures():
    sales = Sales()
    wrong = plan("2024-01-01", "2024-12-31", "same_period_last_year", "Area Rugs")
    provider = Drafts(["never"], plans=[wrong, wrong])
    out = await run(provider, "Area rugs GM% 2025 vs 2024", sales)
    assert out["answer"] == PERIOD_QUESTION and sales.calls == []
    assert out["periods_missing"] == ["2025"]


@pytest.mark.asyncio
async def test_a_sentence_saying_2025_has_no_data_is_cut():
    provider = Drafts(
        ["Margin was 28.3%. I don't have any data for 2025."],
        plans=[plan("2025-01-01", "2025-12-31", "same_period_last_year", "Area Rugs")],
    )
    out = await run(provider, "Area rugs GM% 2025 vs 2024")
    assert out["answer"].endswith("\n\nMargin was 28.3%.")


@pytest.mark.asyncio
async def test_d22_opens_with_the_fixed_line_and_the_answer_is_for_the_margin():
    provider = Drafts(
        ["Gross margin was 28.3% in Q4 2025."], plans=[plan("2025-10-01", "2025-12-31")]
    )
    out = await run(provider, "What's the tariff impact on our Sofas margin?")
    asked = provider.calls[0][1]["content"]
    assert asked.startswith(TARIFF_QUESTION) or TARIFF_QUESTION in asked
    assert "tariff impact" not in asked.split("Tool results")[0]
    assert out["answer"] == (
        f"Category: Sofas\nPeriod: Q4 2025\n{TARIFF_NOTE}\n\nGross margin was 28.3% in Q4 2025."
    )


@pytest.mark.asyncio
async def test_d02_wayfair_and_tariffs_is_answered_as_before():
    provider = Drafts(["never"], plans=[PlanResponse([], text="Which category?")])
    out = await run(provider, "How are changes in U.S. trade policy and tariffs affecting Wayfair?")
    assert TARIFF_NOTE not in out["answer"]
