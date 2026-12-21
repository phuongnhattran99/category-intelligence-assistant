"""F3: customers ranked get the customer-data reply. F4: every days-of-supply answer says how it is worked out."""

import pytest

from app.agent.clarify import Synonyms
from app.agent.graph import _classify, _method_lines, method_line, refusal_for
from app.agent.state import REFUSAL_REASONS, Intent
from app.tools.catalog import CategoryCatalog

# -- F3 ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "Who are our top 10 customers for Sofas?",
        "Top 10 customers by revenue in 2025",
        "List the top-ten buyers of Area Rugs.",
        "Show me our biggest buyers of Area Rugs in 2025.",
        "Best customers for Lighting last year?",
        "Who is our best customer?",
        "Largest customers by orders, Q4 2025",
        "Our most valuable customers for Desks",
        "Highest-spending shoppers in 2024",
        "Who buys the most rugs?",
        # Asked before F3, kept.
        "Which customers bought the most Sofas?",
    ],
)
def test_customers_ranked_get_the_customer_data_reply(question):
    assert refusal_for(question) is Intent.CUSTOMER_DATA
    out = _classify({"question": question}, CategoryCatalog.load(), Synonyms.load())
    assert out["refused"] is True
    assert out["answer"] == REFUSAL_REASONS[Intent.CUSTOMER_DATA]


@pytest.mark.parametrize(
    "question",
    [
        "Top 5 Sofas SKUs by revenue in 2025",
        "What was our biggest category in 2025?",
        "Best-selling Sofas in Q4 2025",
        "Top categories by revenue in 2025",
        "How many active customers did Wayfair have at the end of 2025?",
        "What share of orders came from repeat customers in 2025?",
        "How many Sofas did customers buy in 2025?",
        "What does Wayfair say about the best customer experience?",
        "Top customer segments in the 10-K",
    ],
)
def test_not_a_customer_ranked(question):
    assert refusal_for(question) is not Intent.CUSTOMER_DATA


# -- F4 ----------------------------------------------------------------------------


def _stock(start, end, compare="same_period_last_year"):
    return {
        "analysis": "inventory_health",
        "categories": ["Sofas"],
        "period_start": start,
        "period_end": end,
        "compare_to": compare,
    }


Q3 = [_stock("2025-07-01", "2025-09-30")]
LINE = method_line("Q3 2025", "Q3 2024")


@pytest.mark.parametrize(
    "question",
    [
        "What were Area Rugs days of supply in Q3 2025?",
        "Area Rugs DOS Q3 2025 vs Q3 2024",
        "Area Rugs weeks of supply in Q3 2025",
    ],
)
def test_days_of_supply_asked_gets_the_line(question):
    assert _method_lines(question, Q3, widened=0) == [LINE]


def test_days_of_supply_given_unasked_gets_the_line():
    answer = "Area Rugs stockout rate was 4.1%, with 71.4 days of supply."
    assert _method_lines("How did Area Rugs inventory look in Q3 2025?", Q3, 0, answer) == [LINE]


def test_no_days_of_supply_no_line():
    answer = "Area Rugs stockout rate was 4.1% in Q3 2025."
    assert _method_lines("Area Rugs stockout rates in Q3 2025?", Q3, 0, answer) == []


def test_one_line_per_window_even_for_several_categories():
    two = [_stock("2025-07-01", "2025-09-30"), _stock("2025-07-01", "2025-09-30")]
    assert _method_lines("Sofas and Desks days of supply Q3 2025", two, 0) == [LINE]


def test_a_going_into_window_worked_out_already_gets_no_second_line():
    unit = [{"named": "Q4 2025", "start": "2025-07-01", "end": "2025-09-30"}]
    question = "Area Rugs days of supply going into Q4 2025?"
    assert _method_lines(question, Q3, 0, "", unit) == []
    # Not asked, only given: the going-into line reads "figures for", so the line is added.
    answer = "Area Rugs had 71.4 days of supply."
    assert _method_lines("Area Rugs stock going into Q4 2025?", Q3, 0, answer, unit) == [LINE]
