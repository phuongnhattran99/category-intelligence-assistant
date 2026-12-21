"""The not-found reply and the suggestions in it (A3; CM, 27/11; app/agent/notfound.py)."""

import pytest

from app.agent.clarify import PERIOD_QUESTION, Synonyms
from app.agent.graph import build_graph
from app.agent.notfound import CLOSING_QUESTION, not_found_reply, unknown_names
from app.agent.plan import SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import ToolOutcome

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


def query(*names, start="2025-01-01", end="2025-12-31"):
    return SalesQuery(
        analysis="category_summary",
        categories=list(names),
        period_start=start,
        period_end=end,
        compare_to="none",
    )


class TestSuggest:
    def test_a_shared_stem_is_needed(self):
        """difflib offered Chandeliers for "recliners" and Live Plants for "loveseats" (27/11)."""
        assert CATALOG.suggest("Recliners") == ["Nursery Gliders, Rockers & Recliners"]
        assert "Chandeliers" not in CATALOG.suggest("Recliners")
        assert CATALOG.suggest("Armchairs") == []

    def test_bookshelves_leads_with_bookcases(self):
        assert CATALOG.suggest("Bookshelves")[0] == "Bookcases"

    def test_a_small_category_is_never_first(self):
        first = [CATALOG.resolve(CATALOG.suggest(n)[0]) for n in ("Bookshelves", "Sofass", "Rug")]
        assert all(c.products > 20 for c in first)
        assert [CATALOG.resolve(s).products > 20 for s in CATALOG.suggest("Bookshelves")] == [
            True,
            False,
            False,
        ]

    def test_with_none_larger_small_ones_are_still_listed(self):
        """CM, 28/11: "small not first", not "small never suggested"."""
        assert CATALOG.suggest("Loveseats") == [
            "Office Sofas & Loveseats",
            "Reception Sofas & Loveseats",
        ]

    def test_short_words_are_compared_whole(self):
        assert "Bed & Bath" in CATALOG.suggest("Bed")
        assert all("Bedding" not in s for s in CATALOG.suggest("Bed"))

    def test_metric_period_and_question_words_never_count(self):
        assert CATALOG.suggest("Recliner Sales Q4 2025") == CATALOG.suggest("Recliner")
        assert CATALOG.suggest("How doing revenue") == []

    def test_a_typo_still_finds_the_category(self):
        assert CATALOG.suggest("Sofass")[0] == "Sofas"


class TestReply:
    def test_headboards_leads_with_the_tables_category_and_says_what_it_holds(self):
        reply = not_found_reply(
            ["Headboards"],
            "How did headboards do in 2025?",
            [query("Headboards")],
            CATALOG,
            SYNONYMS,
        )
        assert reply.startswith(
            'No category named "Headboards". Closest: Beds & Headboards (1,555 products; '
            "beds and headboards combined; headboards can't be shown separately)"
        )
        assert reply.endswith(CLOSING_QUESTION)

    def test_no_period_asks_for_one(self):
        reply = not_found_reply(
            ["Recliners"], "How are recliners doing?", [query("Recliners")], CATALOG, SYNONYMS
        )
        assert reply == (
            'No category named "Recliners". Closest: Nursery Gliders, Rockers & Recliners '
            f"(22 products). {CLOSING_QUESTION} {PERIOD_QUESTION}"
        )

    def test_small_suggestions_carry_the_warning(self):
        reply = not_found_reply(
            ["loveseats"],
            "How did loveseats do in Q4 2025?",
            [query("loveseats")],
            CATALOG,
            SYNONYMS,
        )
        assert reply == (
            'No category named "Loveseats". Closest: Office Sofas & Loveseats (only 10 products '
            "in the catalog), Reception Sofas & Loveseats (only 4 products in the catalog). "
            + CLOSING_QUESTION
        )

    def test_nothing_close_is_said_plainly(self):
        reply = not_found_reply(["Zzyzx"], "How did zzyzx do in 2025?", [], CATALOG, SYNONYMS)
        assert reply == (
            'No category named "Zzyzx". No catalog category is close to that name. '
            + CLOSING_QUESTION
        )

    def test_a_carried_period_is_not_asked_again(self):
        reply = not_found_reply(
            ["Loveseats"],
            "What about loveseats?",
            [query("Sofas"), query("Loveseats")],
            CATALOG,
            SYNONYMS,
            carried=True,
        )
        assert PERIOD_QUESTION not in reply

    def test_a_quarter_without_a_year_asks_the_year(self):
        reply = not_found_reply(
            ["Recliners"], "How did recliners do in Q3?", [query("Recliners")], CATALOG, SYNONYMS
        )
        assert reply.endswith("Which year do you mean for Q3: 2024 or 2025? "
                              "The sales data covers January 2024 to December 2025.")  # fmt: skip

    def test_one_line_per_name(self):
        reply = not_found_reply(
            ["Recliners", "Loveseats"], "recliners vs loveseats 2025", [], CATALOG, SYNONYMS
        )
        assert reply.count("No category named") == 2

    def test_counts_are_singular_when_one(self):
        reply = not_found_reply(["Accent Chairz"], "Accent chairz 2025", [], CATALOG, SYNONYMS)
        assert "(1 products)" not in reply


def test_one_known_category_sends_the_turn_to_the_model():
    assert unknown_names([query("Sofas", "Loveseats")], CATALOG) == []
    assert unknown_names([query("Loveseats"), query("Recliners")], CATALOG) == [
        "Loveseats",
        "Recliners",
    ]
    assert unknown_names([], CATALOG) == []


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


def planned(*names, start="2025-10-01", end="2025-12-31"):
    q = {
        "analysis": "category_summary",
        "categories": list(names),
        "period_start": start,
        "period_end": end,
        "compare_to": "none",
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [q]})])


@pytest.mark.asyncio
async def test_the_graph_writes_the_reply_without_athena_or_the_model():
    provider = FakeProvider(scripted="never", plans=[planned("Bookshelves")])
    sales = Sales()
    graph = build_graph(provider, sales, catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "How did bookshelves do in Q4 2025?"})
    assert out["answer"].startswith('No category named "Bookshelves". Closest: Bookcases (252')
    assert out["not_found"] == ["Bookshelves"] and out["plan_kind"] == "not_found"
    assert sales.calls == [] and provider.calls == []
    assert out["category_label"] == ""


@pytest.mark.asyncio
async def test_after_a_not_found_the_earlier_plan_is_still_carried():
    """Like a question back: "What about loveseats?" does not replace the Sofas plan."""
    from langgraph.checkpoint.memory import InMemorySaver

    provider = FakeProvider(
        scripted="Sofas net revenue was 1,000.",
        plans=[planned("Sofas"), planned("Loveseats")],
    )
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    await graph.ainvoke({"question": "How did Sofas do in Q4 2025?"}, config)
    out = await graph.ainvoke({"question": "What about loveseats?"}, config)
    assert out["not_found"] == ["Loveseats"]
    assert [q["categories"] for q in out["last_plan"]] == [["Sofas"]]
