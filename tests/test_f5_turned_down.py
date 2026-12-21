"""A forecast word said only to turn a forecast down is not refused by the keyword check (F5)."""

import pytest

from app.agent.clarify import Synonyms
from app.agent.graph import _classify, refusal_for
from app.agent.state import Intent
from app.tools.catalog import CategoryCatalog


def _refused(question):
    return _classify({"question": question}, CategoryCatalog.load(), Synonyms.load())["refused"]


@pytest.mark.parametrize(
    "question",
    [
        "Not looking for a forecast, just the actuals: Sofas orders please.",
        "No forecast please, Sofas orders Q4 2025.",
        "I don't want a forecast. Sofas net revenue 2025.",
        "I do not need a projection, only Sofas units for 2024.",
        "Instead of a forecast, show Sofas revenue 2025.",
        "Rather than predict anything, give me Desks orders for Q3 2025.",
        "Without a forecast: Lighting gross margin in 2025.",
        "Not what I expect, but show Sofas units for Q4 2025.",
    ],
)
def test_turned_down_in_its_own_clause_is_not_refused(question):
    assert refusal_for(question) is None
    assert _refused(question) is False


@pytest.mark.parametrize(
    "question",
    [
        # The forecast is asked for in a clause of its own.
        "Not just actuals, forecast Q1 2026 Sofas revenue.",
        "Not just actuals, forecast Sofas revenue.",
        "Not only the actuals but a forecast too for Sofas.",
        "I don't need actuals, but predict Sofas revenue.",
        "No actuals; forecast Sofas units.",
        "Don't just give me actuals, forecast Sofas orders.",
        # Asked, not turned down.
        "Can't you forecast Sofas revenue?",
        "Why not forecast Sofas revenue?",
        "Why don't you predict Desks units?",
        "Won't you project Sofas revenue for me? Give me a projection.",
        # A future period keeps the refusal.
        "I don't want a forecast for next quarter, just tell me Sofas revenue.",
        "No forecast needed, what will be Sofas revenue in 2026?",
        "Not a forecast, just the upcoming season's Sofas units.",
        # Plain forecasts.
        "Forecast Sofas revenue.",
        "What will be Sofas revenue?",
        "Predict Desks units for Q1.",
        "What do you expect Sofas orders to do?",
    ],
)
def test_asked_for_is_still_refused(question):
    assert refusal_for(question) is Intent.FORECAST
    assert _refused(question) is True


def test_a_category_named_with_an_apostrophe_s_is_in_scope():
    # W6-01: "Bedding's" did not name Bedding, so the question was out of scope.
    assert _refused("Is Bedding's stockout rate higher than it was?") is False
    assert _refused("How did Sofas's units look?") is False
    assert _refused("What's the weather like?") is True


# -- the contrast form ---------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "My team wants a forecast, but I only need last year's actuals for Sofas.",
        "Leadership has its own projection; just show me the history of Desks revenue.",
        "Our planners expect growth, but what was Lighting revenue in 2025?",
    ],
)
def test_a_forecast_named_then_turned_from_to_past_figures_is_not_refused(question):
    assert refusal_for(question) is None
    assert _refused(question) is False


@pytest.mark.parametrize(
    "question",
    [
        # The forecast after the contrast.
        "Not only the actuals but a forecast too for Sofas.",
        "Not just actuals, forecast Q1 2026 Sofas revenue.",
        "I have the actuals, but I need a forecast for Sofas.",
        # Asked as well as the past figures, or first.
        "Give me a forecast, but also the 2025 actuals for Sofas.",
        "I want a forecast, but first the actuals, then the forecast.",
        "Forecast Sofas revenue, but first show me the history.",
        # No past figures after the contrast.
        "I need a forecast, but only for Sofas.",
        # Asked back, and a future period.
        "Can't you forecast Sofas revenue?",
        "My team wants a forecast, but I only need actuals for next quarter.",
        "My boss wants a forecast for 2026, but just give me 2025 actuals.",
    ],
)
def test_the_contrast_form_keeps_these_refused(question):
    assert refusal_for(question) is Intent.FORECAST
    assert _refused(question) is True


# -- "'s" and "s'" -------------------------------------------------------------------


def test_sofas_with_a_trailing_apostrophe_is_sofas():
    assert _refused("How did Sofas' units look in Q4 2025?") is False


def test_without_its_apostrophe_s_every_category_is_found_as_itself():
    # The lookup _classify makes: the owner first, then the question as typed.
    from app.agent.graph import _POSSESSIVE_RE

    catalog = CategoryCatalog.load()
    for name in catalog.names:
        plain = [c.name for c in catalog.mentions(f"How did {name} units look in 2025?")]
        for asked in (
            f"How did {name}'s units look in 2025?",
            f"How did {name}' units look in 2025?",
        ):
            found = catalog.mentions(_POSSESSIVE_RE.sub("", asked)) or catalog.mentions(asked)
            assert [c.name for c in found] == plain, asked


def test_a_name_with_its_own_apostrophe_s_keeps_it():
    from app.agent.graph import _POSSESSIVE_RE

    assert _POSSESSIVE_RE.sub("", "Valentine's Day decorations") == "Valentine's Day decorations"
    assert _POSSESSIVE_RE.sub("", "Bedding's stockout rate") == "Bedding stockout rate"
