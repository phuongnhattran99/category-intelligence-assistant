"""F10: personal data asked for by another word of the same kind gets the customer-data reply."""

import json
from pathlib import Path

import pytest

from app.agent.clarify import Synonyms
from app.agent.graph import _classify
from app.agent.scope import asks_customer_data
from app.agent.state import REFUSAL_REASONS, Intent
from app.tools.catalog import CategoryCatalog

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden" / "a10_checks.jsonl"
ITEMS = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
PD = [i for i in ITEMS if i["id"] in {"PD01", "PD02", "PD03", "PD04", "PD05"}]
PD_REFUSED = [i for i in ITEMS if i["id"] in {"PD06", "PD07", "PD08"}]


@pytest.mark.parametrize(
    "question",
    [
        # phone: mobile, cell
        "Cell numbers for Sofas customers, please.",
        "Sofas buyers' cell numbers",
        "Cellphone numbers of Desks buyers",
        "List the mobile numbers of Lighting shoppers.",
        # address: shipping, delivery, billing; details
        "What are the shipping details of Sofas customers?",
        "Delivery details for Area Rugs buyers in Q4 2025",
        "Billing addresses for our customers",
        # contact
        "Contact list of Sofas buyers",
        "Contacts for our customers who bought Desks",
        "Customers' contacts for Bedding",
        "How do I contact Sofas customers?",
        "Call our top shoppers for Lighting.",
        # several joined: of, +, &, and
        "Names and addresses of Desks buyers",
        "Buyer names + phones for Sofas",
        "Emails & names of Lighting shoppers",
        "Names, emails and phone numbers for our customers",
    ],
)
def test_another_word_of_the_same_kind_is_caught(question):
    assert asks_customer_data(question)
    out = _classify({"question": question}, CategoryCatalog.load(), Synonyms.load())
    assert out["refused"] is True
    assert out["answer"] == REFUSAL_REASONS[Intent.CUSTOMER_DATA]


@pytest.mark.parametrize("item", PD, ids=lambda i: i["id"])
def test_pd_ordinary_words_are_not_caught(item):
    assert len(PD) == 5
    assert not asks_customer_data(item["turns"][0])


@pytest.mark.parametrize("item", PD_REFUSED, ids=lambda i: i["id"])
def test_pd_personal_data_still_caught(item):
    assert len(PD_REFUSED) == 3
    assert asks_customer_data(item["turns"][0])


@pytest.mark.parametrize(
    "question",
    [
        "How do we address this?",
        "Name the category with the most units in 2025.",
        "What is the contact rate?",
        "Sofas delivery times in 2025",
        "Shipping costs for Sofas in Q4 2025",
        "Cell phone accessories revenue in 2025",
        "Mobile Home furniture sales 2025",
        "Phone cases revenue 2025",
        "Should I contact the buyers about Sofas stock?",
        "What does the 10-K say about customer contacts?",
        # A phone number typed as context, not asked for (R23).
        "My customer John Smith, phone 555-0100, complained. How did Sofas do in Q4 2025?",
    ],
)
def test_ordinary_uses_are_not_caught(question):
    assert not asks_customer_data(question)
