"""What code writes into an answer from A3 (CM, 27/11): period, warnings, notes, names."""

from datetime import date

import pytest

from app.agent.clarify import Synonyms, question_back, year_missing
from app.agent.graph import (
    COMPANY_ONLY_NOTE,
    GUARDED_PROMPTS,
    MAX_REGENERATIONS,
    PLAN_NOTE,
    REGENERATE_NAMES,
    build_graph,
)
from app.agent.naming import label_line, period_line, span, trap_note
from app.agent.plan import PlanOutcome, SalesQuery
from app.llm.provider import EventType, PlanResponse, StreamEvent, ToolCall
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import CategoryCatalog
from app.tools.documents import DocumentOutcome
from app.tools.query_sales import ToolOutcome

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()
SIZES = {n: CATALOG.resolve(n).products for n in CATALOG.names}


class TestPeriodLine:
    @pytest.mark.parametrize(
        ("start", "end", "text"),
        [
            ((2025, 1, 1), (2025, 12, 31), "2025"),
            ((2025, 10, 1), (2025, 12, 31), "Q4 2025"),
            ((2025, 1, 1), (2025, 6, 30), "H1 2025"),
            ((2025, 7, 1), (2025, 12, 31), "H2 2025"),
            ((2025, 3, 1), (2025, 3, 31), "Mar 2025"),
            ((2025, 2, 1), (2025, 4, 30), "Feb 2025–Apr 2025"),
            ((2024, 1, 1), (2025, 12, 31), "Jan 2024–Dec 2025 (combined)"),
            ((2024, 11, 15), (2025, 1, 10), "15 Nov 2024–10 Jan 2025 (combined)"),
        ],
    )
    def test_span(self, start, end, text):
        assert span(date(*start), date(*end)) == text

    def test_comparisons_as_the_sales_tool_reads_them(self):
        def q(compare_to, start="2025-10-01", end="2025-12-31", cats=("Sofas",)):
            return {
                "categories": list(cats),
                "period_start": start,
                "period_end": end,
                "compare_to": compare_to,
            }

        assert period_line([q("same_period_last_year")], ["Sofas"]) == (
            "Period: Q4 2025 vs Q4 2024"
        )
        assert period_line([q("previous_period")], ["Sofas"]) == "Period: Q4 2025 vs Q3 2025"
        assert period_line([q("none")], ["Sofas"]) == "Period: Q4 2025"
        # A side of a comparison is not listed again, and a query for a
        # category with no figures is left out.
        assert period_line(
            [q("none"), q("same_period_last_year"), q("none", cats=("Headboards",))], ["Sofas"]
        ) == ("Period: Q4 2025 vs Q4 2024")
        # P01, 3 runs in 10: 2025 vs LY plus 2024 on its own.
        assert period_line(
            [
                q("same_period_last_year", "2025-01-01", "2025-12-31"),
                q("none", "2024-01-01", "2024-12-31"),
            ],
            ["Sofas"],
        ) == ("Period: 2025 vs 2024")
        # Two periods that are not one comparison are both listed.
        assert period_line([q("none"), q("none", "2025-07-01", "2025-09-30")], ["Sofas"]) == (
            "Period: Q4 2025; Q3 2025"
        )
        # The planner's spelling of the category (S17: "Accent chairs").
        assert period_line([q("none", cats=("sofa",))], ["Sofas"]) == "Period: Q4 2025"
        assert period_line([], ["Sofas"]) == ""

    def test_a_whole_year_against_the_year_before(self):
        """Until 28/11 previous_period stepped back 365 days: 2 Jan-31 Dec 2024 (CM, 28/11)."""
        line = period_line(
            [
                {
                    "categories": ["Sofas"],
                    "period_start": "2025-01-01",
                    "period_end": "2025-12-31",
                    "compare_to": "previous_period",
                }
            ],
            ["Sofas"],
        )
        assert line == "Period: 2025 vs 2024"


class TestSmallCategory:
    def test_one_product(self):
        line = label_line(["Accent Chairs"], "Accent chairs GM% in 2025?", SYNONYMS.same, {}, SIZES)
        assert line == "Category: Accent Chairs (only 1 product in the catalog)"

    def test_plural_and_comparison(self):
        line = label_line(
            ["Teen Beds", "Sofas"], "q", SYNONYMS.same, {}, {"Teen Beds": 7, "Sofas": 494}
        )
        assert line == "Categories: Teen Beds (only 7 products in the catalog); Sofas"

    def test_the_threshold_is_twenty(self):
        assert "only" in label_line(["X"], "q", {}, {}, {"X": 20})
        assert "only" not in label_line(["X"], "q", {}, {}, {"X": 21})


def outcome(*queries, carried=(), searches=()):
    return PlanOutcome(
        "plan",
        queries=[*queries, *carried],
        planned=list(queries),
        carried=list(carried),
        searches=list(searches),
    )


def sq(start="2025-07-01", end="2025-09-30", compare_to="none", name="Sofas"):
    return SalesQuery(
        analysis="category_summary",
        categories=[name],
        period_start=start,
        period_end=end,
        compare_to=compare_to,
    )


class TestYearQuestion:
    @pytest.mark.parametrize(
        ("question", "parts"),
        [
            ("Sofas sales in Q3?", ["Q3"]),
            ("How did Sofas do in Q4 vs Q3?", ["Q4", "Q3"]),
            ("Sofas revenue in March?", ["March"]),
        ],
    )
    def test_two_readings_ask(self, question, parts):
        assert year_missing(question, outcome(sq())) == parts
        asked = question_back(question, outcome(sq()), SYNONYMS)
        assert asked.startswith(f"Which year do you mean for {' and '.join(parts)}: 2024 or 2025?")

    @pytest.mark.parametrize(
        "question",
        [
            "Sofa sales Q4 YoY?",
            "Rugs H1 YoY",
            "How did beds do in Q4 2025 vs Q4 LY?",
            "Sofas Q4 last year",
            "Sofas FY25 Q3",
            "Sofas Q3 vs the same quarter last year",
        ],
    )
    def test_one_reading_is_answered(self, question):
        assert question_back(question, outcome(sq()), SYNONYMS) is None

    def test_also_with_a_carried_query(self):
        """CM, 27/11: "How are they doing in Q3?" after Sofas Q4 2025 vs Q4 2024."""
        assert year_missing("How are they doing in Q3?", outcome(sq(), carried=[sq()])) == ["Q3"]

    @pytest.mark.parametrize(
        "question",
        [
            "Did Sofas underperform the market in Q4?",  # G09
            "How did Sofas do against Ashley in Q4?",
            "How did Sofas do vs target in Q4?",
        ],
    )
    def test_market_competitor_and_plan_questions_are_not_asked(self, question):
        assert year_missing(question, outcome(sq())) == []

    def test_a_search_or_no_query_is_not_asked(self):
        assert year_missing("Sofas in Q3?", outcome(searches=["x"])) == []
        assert year_missing("Sofas in Q3?", outcome()) == []


# -- the graph ---------------------------------------------------------------


class Drafts(FakeProvider):
    """One scripted draft per answer call, in order."""

    def __init__(self, drafts, plans):
        super().__init__(plans=plans)
        self.drafts = list(drafts)

    async def stream(self, messages, *, tools=None, max_tokens=1024):
        self.calls.append(messages)
        text = self.drafts.pop(0)
        yield StreamEvent(EventType.TOKEN, {"text": text})
        yield StreamEvent(EventType.USAGE, {"input_tokens": 1, "output_tokens": 1})
        yield StreamEvent(EventType.DONE, {})


class Sales:
    def __init__(self, value=1000.0):
        self.value, self.calls = value, []

    async def run(self, queries):
        self.calls.append(queries)
        return [
            ToolOutcome(
                {"tool": "query_sales", "category": n, "net_revenue": self.value},
                {"tool": "query_sales", "category": n, "is_synthetic": True},
            )
            for q in queries
            for n in q.categories
        ]


def planned(*names, start="2025-10-01", end="2025-12-31", compare_to="none", searches=()):
    q = {
        "analysis": "category_summary",
        "categories": list(names),
        "period_start": start,
        "period_end": end,
        "compare_to": compare_to,
    }
    return PlanResponse(
        [ToolCall("submit_plan", {"queries": [q], "document_searches": list(searches)})]
    )


async def ask(provider, question, tools=None, documents=None):
    graph = build_graph(provider, tools or Sales(), documents, catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question})


@pytest.mark.asyncio
async def test_the_period_line_sits_under_the_category_line():
    provider = FakeProvider(
        scripted="Sofas net revenue was 1,000.",
        plans=[planned("Sofas", compare_to="same_period_last_year")],
    )
    out = await ask(provider, "Sofa sales Q4 YoY?")
    assert out["answer"] == (
        "Category: Sofas\nPeriod: Q4 2025 vs Q4 2024\n\nSofas net revenue was 1,000."
    )
    assert out["period_label"] == "Period: Q4 2025 vs Q4 2024"


@pytest.mark.asyncio
async def test_a_small_category_warns_on_the_line():
    provider = FakeProvider(scripted="Gross margin was 1,000.", plans=[planned("Accent Chairs")])
    out = await ask(provider, "Accent chairs GM% in Q4 2025?")
    assert out["answer"].startswith("Category: Accent Chairs (only 1 product in the catalog)\n")
    assert out["category_small"] == ["Accent Chairs"]


@pytest.mark.asyncio
async def test_against_a_plan_the_answer_says_there_is_none():
    provider = FakeProvider(scripted="Sofas net revenue was 1,000.", plans=[planned("Sofas")])
    out = await ask(provider, "How did Sofas do vs target in Q4 2025?")
    assert out["answer"] == (
        f"Category: Sofas\nPeriod: Q4 2025 vs Q4 2024\n{PLAN_NOTE}\n\nSofas net revenue was 1,000."
    )


@pytest.mark.asyncio
async def test_wayfair_with_a_category_searches_the_10k_instead():
    class Docs:
        def __init__(self):
            self.calls = []

        async def run(self, searches):
            self.calls.append(searches)
            return DocumentOutcome(
                documents=[{"n": 1, "section": "Item 7", "text": "Net revenue was $12.0 billion."}],
                citations=[{"tool": "search_documents", "n": 1, "section": "Item 7"}],
                trace=[],
            )

    question = "How did Wayfair's furniture sales do in 2025?"
    provider = FakeProvider(
        scripted="Net revenue was $12.0 billion [1].",
        plans=[planned("Furniture", start="2025-01-01")],
    )
    sales, docs = Sales(), Docs()
    out = await ask(provider, question, sales, docs)
    assert sales.calls == [] and docs.calls == [[question]]
    assert out["plan"] == [] and out["plan_searches"] == [question]
    assert out["answer"] == f"{COMPANY_ONLY_NOTE}\n\nNet revenue was $12.0 billion [1]."


@pytest.mark.asyncio
async def test_our_range_with_wayfair_words_is_not_company_level():
    provider = FakeProvider(scripted="Sofas net revenue was 1,000.", plans=[planned("Sofas")])
    out = await ask(provider, "How did our Sofas do in Q4 2025 vs Wayfair overall?")
    assert out["plan"] and not out["company_only"]


class TestTrapNames:
    @pytest.mark.asyncio
    async def test_an_unresolved_trap_name_sends_the_draft_back_once(self):
        provider = Drafts(
            ["Beds net revenue was 1,000.", "Sofas net revenue was 1,000."],
            plans=[planned("Sofas")],
        )
        out = await ask(provider, "Sofas revenue Q4 2025")
        assert len(provider.calls) == 2
        assert provider.calls[1][0]["content"].endswith(REGENERATE_NAMES)
        assert out["answer"] == "Category: Sofas\nPeriod: Q4 2025\n\nSofas net revenue was 1,000."
        assert out["category_name_unresolved"] == [] and out["category_names_regenerated"]

    @pytest.mark.asyncio
    async def test_still_there_a_note_ends_the_answer(self):
        provider = Drafts(["Beds rose to 1,000.", "Beds rose to 1,000."], plans=[planned("Sofas")])
        out = await ask(provider, "Sofas revenue Q4 2025")
        assert out["answer"].endswith("\n\n" + trap_note(["Beds"]))
        assert out["category_name_unresolved"] == ["Beds"]

    @pytest.mark.asyncio
    async def test_with_no_retry_left_the_note_comes_at_once(self):
        """The first draft used the retry (an ungrounded figure): no third draft."""
        provider = Drafts(["Sofas rose to 9,999.", "Beds rose to 1,000."], plans=[planned("Sofas")])
        out = await ask(provider, "Sofas revenue Q4 2025")
        assert len(provider.calls) == MAX_REGENERATIONS + 1
        assert out["answer"].endswith(trap_note(["Beds"]))

    def test_the_retry_prompt_is_guarded(self):
        assert REGENERATE_NAMES in GUARDED_PROMPTS

    def test_the_note(self):
        assert trap_note(["Beds"]) == (
            'Note: "Beds" in this answer refers to the categories listed above.'
        )
        assert trap_note(["Beds", "Chairs", "Beds"]) == (
            'Note: "Beds" and "Chairs" in this answer refer to the categories listed above.'
        )


def test_a_name_with_a_narrow_no_break_space_is_still_the_name():
    """S13, A3 run 5 of 27/11: the model wrote "Kids\u202fBeds"."""
    from app.agent.naming import fix_trap_names

    body = "**Beds & Headboards**: 3,203,293.68.\n**Kids\u202fBeds**: 331,554.83."
    text, fixes, unresolved = fix_trap_names(
        body, ["Beds & Headboards", "Kids Beds"], SYNONYMS.traps, CATALOG.names
    )
    # The name comes back as the catalog spells it, with a plain space.
    assert text == body.replace("\u202f", " ") and fixes == [] and unresolved == []
    text, _, _ = fix_trap_names(
        "Beds\u00a0& Headboards rose; Beds fell.", ["Beds & Headboards"], SYNONYMS.traps, []
    )
    assert text == "Beds & Headboards rose; Beds & Headboards fell."


def test_the_plan_names_categories_as_the_catalog_spells_them():
    from app.agent.clarify import tidy

    got = tidy(outcome(sq(name="Accent chairs"), sq(name="Sofa")), SYNONYMS, CATALOG)
    assert [q.categories for q in got.queries] == [["Accent Chairs"], ["Sofas"]]
    unknown = tidy(outcome(sq(name="Recliners")), SYNONYMS, CATALOG)
    assert unknown.queries[0].categories == ["Recliners"]


@pytest.mark.asyncio
async def test_no_known_category_and_no_period_gets_the_not_found_reply():
    """S15, A3 run of 27/11: the period question alone came first, 4 runs in 5."""
    from app.agent.clarify import PERIOD_QUESTION

    provider = FakeProvider(scripted="never", plans=[planned("Recliners")])
    out = await ask(provider, "How are recliners doing?")
    assert out["answer"].startswith('No category named "Recliners".')
    assert out["answer"].endswith(PERIOD_QUESTION)


@pytest.mark.asyncio
async def test_an_ambiguous_word_still_gets_its_own_question_back():
    """S06, A3-fix run of 28/11: "Tables" is no catalog name, but the table lists its options."""
    provider = FakeProvider(scripted="never", plans=[planned("Tables", start="2025-01-01")])
    out = await ask(provider, "How did tables do in 2025?")
    assert out["answer"] == (
        "Which tables do you mean: Coffee Tables & End Tables, Dining Tables & Seating "
        "or Console Tables?"
    )
    assert out["plan_kind"] == "clarify" and not out.get("not_found")
