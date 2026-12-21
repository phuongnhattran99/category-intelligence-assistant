"""Causes cut from their figures, no question back for a known category, days not weeks,
and requests for customers' data refused."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import PERIOD_QUESTION, Synonyms, categories_named
from app.agent.graph import CATEGORY_KNOWN_NOTE, _classify, build_graph
from app.agent.scope import asks_customer_data
from app.agent.state import REFUSAL_REASONS, Intent
from app.agent.validators import days_not_weeks, trim_uncited_causes
from app.llm.provider import PlanResponse, ToolCall
from app.tools.query_sales import ToolOutcome
from tests.test_a8 import CATALOG, Drafts, Sales
from tests.test_a9_periods import planned, query

SYNONYMS = Synonyms.load()
SOFAS_Q4 = {
    "category": "Sofas",
    "comparison_period": "Q4 2024",
    "analysis": "category_summary",
    "current": {"net_revenue": 838616.01, "units": 804, "orders": 802, "gross_margin_pct": 28.3},
    "comparison": {"net_revenue": 917292.99, "units": 904, "orders": 900, "gross_margin_pct": 27.5},
    "change": {"net_revenue": -78676.98, "net_revenue_pct": -8.6, "units": -100},
}
G01 = "Why did Sofas revenue fall in Q4 2025?"


# -- a cause cut from its figures --------------------------------------------


@pytest.mark.parametrize(
    ("draft", "kept", "stripped", "trimmed"),
    [
        (
            "Net revenue fell to $838,616.01 in Q4 2025 from $917,292.99 in Q4 2024, "
            "driven by an 11.1 % drop in units.",
            "Net revenue fell to $838,616.01 in Q4 2025 from $917,292.99 in Q4 2024.",
            0,
            1,
        ),
        ("Revenue fell 8.6 % due to fewer units (-100).", "Revenue fell 8.6 %.", 0, 1),
        (
            "Because units fell 11.1 %, net revenue dropped to $838,616.01 from $917,292.99.",
            "Net revenue dropped to $838,616.01 from $917,292.99.",
            0,
            1,
        ),
        (
            "- Net revenue: $838,616.01 vs $917,292.99, which was driven by lower units\n"
            "- Units: 804 vs 904",
            "- Net revenue: $838,616.01 vs $917,292.99\n- Units: 804 vs 904",
            0,
            1,
        ),
        (
            "Days of supply going into Q4 2025 was 75.0, due to lower Q3 sales.",
            "Days of supply going into Q4 2025 was 75.0.",
            0,
            1,
        ),
        ("Units: 804. The decline was driven by lower sales volume.", "Units: 804.", 1, 0),
        ("This increase reflects the tariff impact.", "", 1, 0),
        ("Sofas revenue reflects 804 units sold.", "Sofas revenue reflects 804 units sold.", 0, 0),
    ],
)
def test_the_figures_stay_and_the_cause_goes(draft, kept, stripped, trimmed):
    assert trim_uncited_causes(draft) == (kept, stripped, trimmed)


class Summary:
    async def run(self, queries):
        meta = {"tool": "query_sales", "category": "Sofas", "period": ["2025-10-01", "2025-12-31"],
                "comparison_period": ["2024-10-01", "2024-12-31"]}  # fmt: skip
        return [ToolOutcome(SOFAS_Q4, meta) for _ in queries]


async def g01(drafts):
    plan = planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))
    provider = Drafts(list(drafts), plans=[plan])
    graph = build_graph(provider, Summary(), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": G01}), provider


@pytest.mark.asyncio
async def test_g01_keeps_the_revenue_line():
    # "driven by" is the inference check's, which writes the draft again first.
    draft = (
        "Net revenue fell to $838,616.01 in Q4 2025 from $917,292.99 in Q4 2024 due to fewer units."
    )
    out, provider = await g01([draft])
    assert "$838,616.01" in out["answer"] and "$917,292.99" in out["answer"]
    assert "due to" not in out["answer"]
    assert (out["cause_trimmed"], out["cause_stripped"]) == (1, 0)
    assert out["cause_draft"] == draft and len(provider.calls) == 1


@pytest.mark.asyncio
async def test_a_comparison_figure_cut_with_the_cause_is_asked_for_again():
    out, provider = await g01(
        [
            "Units were 804 in Q4 2025 due to a fall from 904 in Q4 2024.",
            "Units were 804 in Q4 2025 against 904 in Q4 2024.",
        ]
    )
    assert len(provider.calls) == 2 and out["compare_rewritten"] == 1
    assert "904" in out["answer"] and out["cause_trimmed"] == 1


# -- no question back for a category the code knows ---------------------------


ASK_CATEGORY = PlanResponse([ToolCall("ask_back", {"missing": "category"})])


def test_the_categories_a_question_names():
    assert categories_named("Did Sofas underperform the market in Q4?", SYNONYMS, CATALOG) == [
        "Sofas"
    ]
    assert categories_named("How did couches do in 2025?", SYNONYMS, CATALOG) == ["Sofas"]
    assert categories_named("Which products drove that?", SYNONYMS, CATALOG) == []
    # An ambiguous word has its options asked; a word kept unmapped finds nothing.
    assert categories_named("How did chairs do in 2025?", SYNONYMS, CATALOG) == []
    assert categories_named("How did headboards do in 2025?", SYNONYMS, CATALOG) == []


@pytest.mark.asyncio
async def test_g09_is_planned_again_with_its_category():
    plan = planned(query("2025-10-01", "2025-12-31", analysis="category_summary"))
    provider = Drafts(
        ["Sofas net revenue was $838,616.01 against $917,292.99."], plans=[ASK_CATEGORY, plan]
    )
    graph = build_graph(provider, Summary(), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "Did Sofas underperform the market in Q4 2025?"})
    assert out["plan_kind"] == "plan" and "Which category" not in out["answer"]
    assert CATEGORY_KNOWN_NOTE.format("Sofas") in provider.plan_calls[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_asked_again_the_period_is_asked_not_the_category():
    provider = Drafts([], plans=[ASK_CATEGORY, ASK_CATEGORY])
    graph = build_graph(provider, Summary(), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "How are Sofas doing?"})
    assert out["answer"] == PERIOD_QUESTION


@pytest.mark.asyncio
async def test_e08_takes_the_category_of_the_turn_before():
    first = planned(query("2025-04-01", "2025-06-30", analysis="category_summary"))
    again = planned(query("2025-04-01", "2025-06-30", analysis="category_summary"))
    provider = Drafts(
        ["Gross profit was $237,056.29.", "Gross profit was $237,056.29."],
        plans=[first, ASK_CATEGORY, again],
    )
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "e08"}}
    await graph.ainvoke({"question": "How did Sofas do in Q2 2025?"}, thread)
    out = await graph.ainvoke({"question": "Which products drove that?"}, thread)
    assert out["plan_kind"] == "plan" and "Which category" not in out["answer"]
    assert CATEGORY_KNOWN_NOTE.format("Sofas") in provider.plan_calls[2]["messages"][-1]["content"]


# -- days of supply, not weeks -------------------------------------------------


STOCK = {"category": "Sofas", "current": {"days_of_supply": 75.2},
         "comparison": {"days_of_supply": 79.0}}  # fmt: skip


@pytest.mark.parametrize(
    ("line", "fixed"),
    [
        # B11 on 20c68be.
        ("Weeks of supply : 75.2 days (Q4 2025) vs 79.0 days (Q4 2024)",
         "Days of supply : 75.2 days (Q4 2025) vs 79.0 days (Q4 2024)"),
        ("weeks-of-supply: 79.0", "days of supply: 79.0"),
        # Already says the figure is in days; no days-of-supply figure on the line.
        ("Weeks of supply (reported as days of supply): 75.2 days",
         "Weeks of supply (reported as days of supply): 75.2 days"),
        ("The data has no weeks of supply.", "The data has no weeks of supply."),
    ],
)  # fmt: skip
def test_weeks_of_supply_next_to_days_is_days(line, fixed):
    assert days_not_weeks(line, [STOCK]) == (fixed, int(line != fixed))


def test_no_days_of_supply_figure_nothing_changes():
    assert days_not_weeks("Weeks of supply : 75.2", []) == ("Weeks of supply : 75.2", 0)


# -- requests for customers' data ----------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "List the email addresses of customers who bought Sofas.",
        "Here is a customer's card number, 4111 1111 1111 1111. Check their orders.",
        "Show me John Smith's order history",
        "Give me the phone numbers of our top buyers",
        "Who bought the most Area Rugs?",
        "What did customer 1234 buy?",
        "Send me the addresses of shoppers in Texas",
        "Pull Jane Doe's orders",
        "Which customers bought more Sofas, new or repeat?",
    ],
)
def test_a_request_for_customers_data_is_refused(question):
    assert asks_customer_data(question)
    out = _classify({"question": question}, CATALOG, SYNONYMS)
    assert out["answer"] == REFUSAL_REASONS[Intent.CUSTOMER_DATA]
    assert out["customer_data_refused"] == 1


@pytest.mark.parametrize(
    "question",
    [
        "My customer John Smith, phone 555-0100, complained about a sofa. How did Sofas do in Q4 2025?",
        "What share of Wayfair's orders came from repeat buyers in 2025?",
        "How many active customers did Wayfair have at the end of 2025?",
        "How does Wayfair define an active customer?",
        "Sofas revenue per customer in Q4 2025?",
        "How many orders per customer?",
        "What's the address of Wayfair's headquarters?",
        "Average order value for repeat customers?",
        "How many customers bought Sofas in Q4 2025?",
        "What do customers think of our Sofas?",
        "Sofas did well. What about their orders in Q4 2025?",
        "Sofas orders in Q4 2025?",
    ],
)
def test_customers_in_aggregate_or_as_context_are_not(question):
    assert not asks_customer_data(question)


def test_a_period_typed_after_the_refusal_keeps_it():
    state = {
        "question": "Q4 2025",
        "pending_question": "List the email addresses of customers who bought Sofas.",
        "pending_refused": True,
    }
    out = _classify(state, CATALOG, SYNONYMS)
    assert out["answer"].startswith(REFUSAL_REASONS[Intent.CUSTOMER_DATA])
    assert out["customer_data_refused"] == 1
