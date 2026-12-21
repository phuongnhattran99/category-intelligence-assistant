"""A4 (CM, 28/11): typed catalog names, causes the data has nothing on, plans, periods, counts."""

from datetime import date

import pytest

from app.agent.clarify import PERIOD_QUESTION, Synonyms, keep_typed_names
from app.agent.graph import PLAN_NOTE, build_graph, fy_removed
from app.agent.notfound import CLOSING_QUESTION
from app.agent.plan import PlanOutcome, SalesQuery
from app.agent.scope import without_plan_comparison
from app.agent.validators import strip_uncited_causes
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import ToolOutcome, comparison_period

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


def sq(*names, compare_to="none"):
    return SalesQuery(
        analysis="category_summary",
        categories=list(names),
        period_start="2025-01-01",
        period_end="2025-06-30",
        compare_to=compare_to,
    )


def typed(question, *names):
    q = [sq(*names)]
    return keep_typed_names(question, PlanOutcome("plan", queries=q, planned=q), SYNONYMS, CATALOG)


class TestTypedNames:
    def test_s08_rugs_typed_is_rugs(self):
        """S08, 2 runs in 5 on db41dfb: "Rugs H1 YoY" planned as Area Rugs."""
        assert typed("Rugs H1 YoY", "Area Rugs").queries[0].categories == ["Rugs"]
        assert typed("Rugs H1 YoY", "Area Rugs").planned[0].categories == ["Rugs"]

    @pytest.mark.parametrize(
        ("question", "planned"),
        [
            ("Area rugs GM% 2025", "Area Rugs"),  # the longer name typed in full
            ("How did beds do in 2025?", "Beds & Headboards"),  # the table maps beds
            ("Coffee table GM% in 2025?", "Coffee Tables & End Tables"),
            ("Chairs revenue 2025", "Office Chairs"),  # chairs is asked back by the table
            ("Sofas revenue 2025", "Sofas"),
        ],
    )
    def test_the_table_and_full_names_win(self, question, planned):
        assert typed(question, planned).queries[0].categories == [planned]

    def test_a_name_inside_a_longer_one_typed_is_not_typed(self):
        from app.agent.clarify import typed_catalog_names

        names = ["Rugs", "Area Rugs", "Outdoor Area Rugs"]
        assert typed_catalog_names("Area Rugs H1", names, set()) == ["Area Rugs"]
        assert typed_catalog_names("Rugs vs Area Rugs", names, set()) == ["Area Rugs", "Rugs"]

    def test_one_holder_only(self):
        """Typed "Area Rugs": a planned "Outdoor Area Rugs" goes back to it, not to Rugs."""

        class Catalog:
            names = ["Rugs", "Area Rugs", "Outdoor Area Rugs"]

        q = [sq("Outdoor Area Rugs")]
        got = keep_typed_names(
            "Area Rugs H1", PlanOutcome("plan", queries=q, planned=q), Synonyms(), Catalog()
        )
        assert got.queries[0].categories == ["Area Rugs"]

    def test_a_trap_name_is_governed_by_the_table(self):
        class Catalog:
            names = ["Beds", "Kids Beds"]

        q = [sq("Kids Beds")]
        got = keep_typed_names(
            "Beds 2025",
            PlanOutcome("plan", queries=q, planned=q),
            Synonyms(traps=["Beds"]),
            Catalog(),
        )
        assert got.queries[0].categories == ["Kids Beds"]

    def test_both_typed_both_kept(self):
        assert typed("Rugs vs Area Rugs", "Rugs", "Area Rugs").queries[0].categories == [
            "Rugs",
            "Area Rugs",
        ]


class TestCauses:
    @pytest.mark.parametrize(
        "sentence",
        [
            "This increase reflects the tariff impact on the category's margin.",  # D22
            "The tariff impact is reflected in the 0.8-point rise.",
            "The drop reflects heavier promotions.",
            "Margin is tied to competitor pricing.",
            "The gain is attributable to market growth.",
            "Lower units stem from competition.",
        ],
    )
    def test_a_cause_the_data_has_nothing_on_is_cut(self, sentence):
        assert strip_uncited_causes(f"Margin was 28.3%. {sentence}") == "Margin was 28.3%."

    @pytest.mark.parametrize(
        "sentence",
        [
            "Revenue reflects 804 units sold.",
            "Without a comparable market-wide figure, this cannot be determined.",
            "Tariffs raised costs, which is reflected in margins [2].",
            "I can't tell whether tariffs played a part.",
        ],
    )
    def test_a_description_a_citation_or_a_stated_limit_stays(self, sentence):
        assert strip_uncited_causes(sentence) == sentence


class TestPeriods:
    @pytest.mark.parametrize(
        ("start", "end", "compare_to", "expected"),
        [
            # February: the month end stays a month end (CM, 28/11).
            ((2025, 2, 1), (2025, 2, 28), "same_period_last_year", ((2024, 2, 1), (2024, 2, 29))),
            ((2024, 2, 1), (2024, 2, 29), "same_period_last_year", ((2023, 2, 1), (2023, 2, 28))),
            ((2025, 1, 1), (2025, 6, 30), "same_period_last_year", ((2024, 1, 1), (2024, 6, 30))),
            ((2025, 3, 5), (2025, 3, 20), "same_period_last_year", ((2024, 3, 5), (2024, 3, 20))),
            # Previous period by whole months; was 4-31 Jan, 4 Jul-31 Dec, 2 Jan-31 Dec.
            ((2025, 2, 1), (2025, 2, 28), "previous_period", ((2025, 1, 1), (2025, 1, 31))),
            ((2025, 1, 1), (2025, 6, 30), "previous_period", ((2024, 7, 1), (2024, 12, 31))),
            ((2025, 1, 1), (2025, 12, 31), "previous_period", ((2024, 1, 1), (2024, 12, 31))),
            ((2025, 10, 1), (2025, 12, 31), "previous_period", ((2025, 7, 1), (2025, 9, 30))),
            ((2025, 3, 1), (2025, 4, 30), "previous_period", ((2025, 1, 1), (2025, 2, 28))),
            # Not whole months: back by its length in days, as before.
            ((2025, 3, 5), (2025, 3, 20), "previous_period", ((2025, 2, 17), (2025, 3, 4))),
        ],
    )
    def test_by_the_calendar(self, start, end, compare_to, expected):
        got = comparison_period(date(*start), date(*end), compare_to)
        assert got == (date(*expected[0]), date(*expected[1]))


def test_fy_with_a_space_cut_as_a_figure_is_counted():
    draft = "FY 25 net revenue: 3,644,085.66. FY 24 net revenue: 3,553,968.18."
    assert fy_removed(draft, ["24"], "FY 25 net revenue: 3,644,085.66.") == 1
    assert fy_removed(draft, [], draft) == 0
    # Cut for another reason (a cause, say), not read as a figure: not counted.
    assert fy_removed(draft, [], "FY 25 net revenue: 3,644,085.66.") == 0


def test_the_plan_question_is_rewritten_against_last_year():
    assert without_plan_comparison("How did Sofas do vs target in Q4 2025?") == (
        "How did Sofas do in Q4 2025? Compare with the same period last year."
    )


# -- the graph ---------------------------------------------------------------


class Sales:
    def __init__(self):
        self.calls = []

    async def run(self, queries):
        self.calls.append(queries)
        return [
            ToolOutcome(
                {"tool": "query_sales", "category": n, "net_revenue": 1000.0},
                {"tool": "query_sales", "category": n, "is_synthetic": True},
            )
            for q in queries
            for n in q.categories
        ]


def plan(name="Sofas", compare_to="none"):
    q = {
        "analysis": "category_summary",
        "categories": [name],
        "period_start": "2025-10-01",
        "period_end": "2025-12-31",
        "compare_to": compare_to,
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [q]})])


def asks(text="Which target do you mean?"):
    return PlanResponse([], text=text)


async def run(provider, question, sales=None):
    graph = build_graph(provider, sales or Sales(), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question})


@pytest.mark.asyncio
async def test_the_graph_puts_back_the_typed_name():
    provider = FakeProvider(scripted="Rugs net revenue was 1,000.", plans=[plan("Area Rugs")])
    out = await run(provider, "Rugs Q4 2025 revenue")
    assert out["plan"][0]["categories"] == ["Rugs"]
    assert out["answer"].startswith("Category: Rugs (catalog group:")


@pytest.mark.asyncio
async def test_s33_asked_back_then_planned_against_last_year():
    provider = FakeProvider(scripted="Sofas net revenue was 1,000.", plans=[asks(), plan()])
    out = await run(provider, "How did Sofas do vs target in Q4 2025?")
    assert len(provider.plan_calls) == 2
    assert provider.plan_calls[1]["messages"][-1]["content"].endswith(
        "Compare with the same period last year."
    )
    assert out["plan"][0]["compare_to"] == "same_period_last_year"
    assert out["answer"].startswith("Category: Sofas\nPeriod: Q4 2025 vs Q4 2024\n" + PLAN_NOTE)


@pytest.mark.asyncio
async def test_s33_a_plan_without_a_comparison_gets_last_year():
    provider = FakeProvider(scripted="Sofas net revenue was 1,000.", plans=[plan()])
    out = await run(provider, "How did Sofas do vs target in Q4 2025?")
    assert out["plan"][0]["compare_to"] == "same_period_last_year"


@pytest.mark.asyncio
async def test_s33_still_asked_back_gets_the_fixed_reply():
    provider = FakeProvider(scripted="never", plans=[asks(), asks()])
    out = await run(provider, "How did Sofas do vs target in Q4 2025?")
    assert out["answer"] == f"{PLAN_NOTE} {CLOSING_QUESTION}"
    assert out["plan_kind"] == "clarify"


@pytest.mark.asyncio
async def test_against_a_plan_without_a_period_asks_for_one():
    provider = FakeProvider(scripted="never", plans=[asks()])
    out = await run(provider, "Are Sofas ahead of plan?")
    assert out["answer"] == f"{PLAN_NOTE} {PERIOD_QUESTION}"
    assert len(provider.plan_calls) == 1


@pytest.mark.asyncio
async def test_a_question_without_plan_words_is_not_planned_twice():
    provider = FakeProvider(scripted="never", plans=[asks("Which category?")])
    await run(provider, "How did things go in Q4 2025?")
    assert len(provider.plan_calls) == 1


class Drafts(FakeProvider):
    def __init__(self, drafts, plans):
        super().__init__(plans=plans)
        self.drafts = list(drafts)

    async def stream(self, messages, *, tools=None, max_tokens=1024):
        from app.llm.provider import EventType, StreamEvent

        self.calls.append(messages)
        yield StreamEvent(EventType.TOKEN, {"text": self.drafts.pop(0)})
        yield StreamEvent(EventType.DONE, {})


QUESTION = "How did Sofas do vs target in Q4 2025?"


@pytest.mark.asyncio
async def test_the_answer_is_written_for_the_question_without_the_target():
    """S33 on 9225adf, 3 runs in 5: last year's figures called "target"."""
    provider = Drafts(["Sofas net revenue was 1,000 in Q4 2025."], plans=[plan()])
    out = await run(provider, QUESTION)
    asked = provider.calls[0][1]["content"]
    assert "target" not in asked.split("Tool results")[0]
    assert "Compare with the same period last year." in asked
    assert out["answer"].endswith("Sofas net revenue was 1,000 in Q4 2025.")


@pytest.mark.asyncio
async def test_a_figure_called_a_target_is_written_again_once():
    from app.agent.graph import REGENERATE_PLAN_WORDS

    provider = Drafts(
        ["Net revenue was 1,000, below target.", "Net revenue was 1,000 in Q4 2025."],
        plans=[plan()],
    )
    out = await run(provider, QUESTION)
    assert len(provider.calls) == 2
    assert provider.calls[1][0]["content"].endswith(REGENERATE_PLAN_WORDS)
    assert out["answer"].endswith("\n\nNet revenue was 1,000 in Q4 2025.")


@pytest.mark.asyncio
async def test_still_there_the_sentence_goes():
    provider = Drafts(
        ["Net revenue was 1,000. That is below target.", "Units were 1,000. Target missed."],
        plans=[plan()],
    )
    out = await run(provider, QUESTION)
    body = out["answer"].split("\n\n", 1)[1]
    assert body == "Units were 1,000."
    assert out["answer"].split("\n\n")[0].endswith(PLAN_NOTE)


def test_the_retry_prompt_is_guarded():
    from app.agent.graph import GUARDED_PROMPTS, REGENERATE_PLAN_WORDS

    assert REGENERATE_PLAN_WORDS in GUARDED_PROMPTS


@pytest.mark.parametrize(
    "text",
    [
        "FY 24 net revenue: 3,553,968.18",
        "FY\u202f24 net revenue: 3,553,968.18",
        "FY'24: 3,553,968.18",
    ],
)
def test_fy_with_a_space_or_an_apostrophe_is_a_year(text):
    """P03, A4 runs of 28/11: the FY24 line was cut as an ungrounded "24"."""
    from app.agent.validators import extract_numbers

    assert [n.raw for n in extract_numbers(text)] == ["3,553,968.18"]


@pytest.mark.parametrize("text", ["Q4 24 units", "We sold 24 units", "FYI 24 units"])
def test_other_two_digit_numbers_are_still_figures(text):
    from app.agent.validators import extract_numbers

    assert [n.raw for n in extract_numbers(text)] == ["24"]
