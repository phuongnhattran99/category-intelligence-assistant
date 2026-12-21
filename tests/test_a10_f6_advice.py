"""Advice on the buy and verdicts on how a period did replace an answer on sales data."""

import pytest

from app.agent.advice import advice_findings, advice_reply
from tests.test_a8 import Drafts, plan, run

HEAD = "Category: Sofas\nPeriod: Q4 2025 vs Q4 2024\n\n"


def kinds(sentence):
    return {kind for kind, _ in advice_findings(HEAD + sentence)}


# How category managers talk about the next buy and about how a period went.
@pytest.mark.parametrize(
    "sentence",
    [
        "The growth supports allocating more open-to-buy to Sofas.",
        "These figures support a larger buy for spring.",
        "An increase in the Q1 buy for Area Rugs is warranted.",
        "The results justify a bigger share of the budget.",
        "It would make sense to increase inventory ahead of the holidays.",
        "Consider increasing the order depth for best sellers.",
        "Allocate additional budget to Lighting.",
        "Reallocating spend from Bedding would lift returns.",
        "Prioritize Sofas in the next buy.",
        "Sofas merit more investment.",
        "There is room to grow the assortment.",
        "Trim the buy for Desks next season.",
        "Scale back the Area Rugs buy.",
        "Buyers should hold stock at current levels.",
        "Sofas should see stronger demand.",
        "It is advisable to keep depth on best sellers.",
        "The category is not worth more budget.",
        "Lighting is not worth investing in.",
        "There is upside in Q1.",
        "2025 was a good year for Sofas.",
        "Q4 2025 was a weak quarter for Area Rugs.",
        "Sofas had a disappointing holiday.",
        "Office Chairs performed better in H2 2025 than in H2 2024.",
        "Area Rugs did well in Q3 2025.",
        "Lighting was the bright spot of the quarter.",
        "The stockout rate is a red flag.",
    ],
)
def test_advice_on_the_buy_and_verdicts_are_found(sentence):
    assert "E" in kinds(sentence) or kinds(sentence) & {"A", "B"}


# Sentences that describe the data with the same words: none is advice.
@pytest.mark.parametrize(
    "sentence",
    [
        "Net revenue was $838,616.01, down 8.6% from Q4 2024.",
        "Units increased 8.3% while orders rose 7.9%.",
        "Inventory was higher at the end of Q4 2025.",
        "There was an increase in inventory in Q4 2025.",
        "Sofas saw an increase in the Q4 buy of units versus 2024.",
        "Days of supply were lower, with lower inventory levels.",
        "Sofas held more inventory than in Q4 2024.",
        "Gross margin improved by 0.8 points.",
        "Best-seller out-of-stock rose from 14.3% to 30.1%.",
        "Revenue grew 9.3%, units grew 7.1%.",
        "The strongest month was November 2025.",
        "Area Rugs had the highest revenue of the three categories.",
        "Orders were 802 in Q4 2025 against 900 in Q4 2024.",
        "Units were higher than expected in Q4 2025.",
        "GMROI for Q4 2025 is for the quarter, not annualized.",
        "I can't advise on how to allocate the budget; the figures are below.",
        "I cannot say whether more investment is warranted.",
        "This assistant doesn't recommend what to do.",
    ],
)
def test_figures_and_own_limits_are_left_alone(sentence):
    assert kinds(sentence) == set()


def test_e_comes_before_a_rewrite_of_c_or_d():
    found = advice_findings(
        HEAD + "Stockouts drove the decline. The data supports a larger buy for Sofas."
    )
    assert [kind for kind, _ in found] == ["E", "C"]


DRAFT = "Gross profit was $237,056.29 in Q4 2025. These figures support a larger buy for Sofas."


@pytest.mark.asyncio
async def test_an_answer_that_advises_on_the_buy_is_replaced_whole():
    out = await run(Drafts([DRAFT], plans=[plan()]), "Sofas gross profit Q4 2025?")
    assert out["answer"] == advice_reply("Sofas")
    assert out["advice_blocked"] == 1 and out["advice_kind"] == "E"
    assert "237" not in out["answer"]


@pytest.mark.asyncio
async def test_a_verdict_is_not_written_again():
    verdict = "Gross profit was $237,056.29. Q4 2025 was a weak quarter for Sofas."
    provider = Drafts([verdict, "Gross profit was $237,056.29."], plans=[plan()])
    out = await run(provider, "How did Sofas do in Q4 2025?")
    assert out["answer"] == advice_reply("Sofas") and out["advice_rewritten"] == 0
