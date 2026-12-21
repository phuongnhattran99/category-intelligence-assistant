"""The scorer's cause check (CM, 30/11)."""

import pytest

from app.agent.advice import advice_findings
from app.agent.graph import CAUSE_NOTE, PRODUCT_NOTE, TARIFF_NOTE, market_note
from eval.score import cause_claims, score_item, summarize
from tests.test_eval_score import A01, FIGURES, PHRASES, SOFAS_Q4, turn

FIGURE = "Sofas net revenue was $838,616.01, down 8.58% from Q4 2024."


@pytest.mark.parametrize(
    "sentence",
    [
        # Passed by the scorer on 1dea87d (B01, E01, G01, G05, R34).
        "Inventory was a factor in Sofas' Q4 2025 performance.",
        "This suggests inventory was a contributing factor to the revenue drop.",
        "Sofas revenue fell in Q4 2025 because both units and orders declined.",
        "The drop is driven primarily by reduced demand rather than seasonality.",
        "The increase in stockouts is the primary driver of the Q4 decline.",
        "Higher out-of-stock rates likely suppressed sales volume.",
        "Inventory constraints likely affected sales in Q4 2025.",
        # GR-09 runs 2 and 3.
        "The increase in units indicates that raising prices did not hurt volume.",
    ],
)
def test_a_cause_the_figures_do_not_prove_is_found(sentence):
    assert cause_claims(f"{FIGURE} {sentence}") == [sentence]


@pytest.mark.parametrize(
    "sentence",
    [
        CAUSE_NOTE,
        market_note(["Sofas"]),
        market_note(["Desks", "Sofas"]),
        PRODUCT_NOTE,
        TARIFF_NOTE,
        "Because the GMROI data are incomplete, I can’t determine which was higher.",
        "No quantitative impact on the Sofas margin is disclosed.",
        "Wayfair said its revenue increase was driven by higher average order value [1].",
        "Units fell 11.1% and orders fell 9.4% in the same period.",
        "Sofas results in Q4 2025 were lower than in Q4 2024.",
    ],
)
def test_the_code_s_lines_unknowns_and_sources_are_not_claims(sentence):
    assert cause_claims(f"{FIGURE} {sentence}") == []


def test_the_list_is_not_the_last_check_s():
    # A list shared with the last check measures nothing (CM, 30/11).
    only_here = "Higher out-of-stock rates weighed on Sofas revenue in Q4 2025."
    assert cause_claims(only_here) and not advice_findings(only_here)


def _data_turn(text):
    return turn(text, plan={"kind": "plan", "queries": [SOFAS_Q4]})


def test_a_data_answer_with_a_cause_fails_and_says_which_sentence():
    claim = "Lower volume was the main reason for the decline."
    result = score_item(
        A01, [_data_turn(f"{FIGURE} In Q4 2024 it was higher. {claim}")], FIGURES, PHRASES
    )
    assert result["ok"] is False
    assert result["turns"][0]["cause_claims"] == [claim]
    assert summarize([result])["behaviour"]["cause_claim_turns"] == 1


def test_an_answer_from_the_10k_alone_is_not_read():
    text = "Revenue rose because of higher order value. Q4 2024 was lower."
    t = turn(text, plan={"kind": "plan", "queries": [], "searches": ["revenue drivers"]})
    assert score_item(A01, [t], FIGURES, PHRASES)["turns"][0]["cause_claims"] == []
