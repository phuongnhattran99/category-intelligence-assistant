"""What the data does not hold, said by code: metrics it has no figure for, and
the model's own "no data" sentences that are never true.

Two things the writer used to say in its own words, each time differently:

  - a metric the data has no figure for (GR2-22 "return rate", GR2-23
    "sell-through"). The question gets one fixed reply before any model call,
    the same for every category and period; a question that also asks for a
    metric the data holds is planned as usual, with the same line under the
    labels.
  - a period the data holds said to be missing (GR2-15 "does not include Sofas
    revenue broken down by quarter", S38 "does not show Sofas revenue for Q4
    last year"). The data covers every year, half, quarter and month of 2024
    and 2025, so such a sentence is never true: it is taken out of the draft.

Every other "no data" sentence the writer writes stays: products, subcategories,
the market, competitors, prices and causes are real limits of the data.
"""

from __future__ import annotations

import re

from app.agent.periods import METRIC_WORDS
from app.agent.validators import strip_sentences_matching

# Metrics the data holds no figure for, each with the words that ask for it.
# "return on inventory" is GMROI's own definition, never a return rate.
NOT_HELD: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "return rates",
        re.compile(
            r"\breturn\s+rates?\b|\brates?\s+of\s+returns\b"
            r"|\breturns\b(?!\s+on\s+(?:inventory|investment|assets|capital|equity)\b)"
            r"|\breturned\s+(?:units|items|orders|products|goods)\b",
            re.I,
        ),
    ),
    ("sell-through", re.compile(r"\bsell[- ]?thr(?:ough|u)\b", re.I)),
    ("conversion rates", re.compile(r"\bconversion(?:\s+rates?)?\b", re.I)),
    (
        "site traffic",
        re.compile(
            r"\btraffic\b|\b(?:site|web|website)\s+visits\b|\bvisits\b|\bsessions\b|\bvisitors\b",
            re.I,
        ),
    ),
    (
        "cancellation rates",
        re.compile(r"\bcancell?ations?(?:\s+rates?)?\b|\bcancell?ed\s+orders\b", re.I),
    ),
    # The data counts orders, not the people who placed them: "How many
    # customers bought Sofas in 2025?" was answered with the orders figure.
    # "How many Sofas did customers buy" asks for units.
    (
        "customer counts",
        re.compile(
            r"\bhow\s+many\s+(?:new\s+|repeat\s+|unique\s+|active\s+|distinct\s+)?"
            r"(?:customers?|buyers?|shoppers?|purchasers?)\b"
            r"|\bnumber\s+of\s+(?:new\s+|repeat\s+|unique\s+|active\s+|distinct\s+)?"
            r"(?:customers?|buyers?|shoppers?|purchasers?)\b"
            r"|\b(?:customer|buyer|shopper)\s+counts?\b",
            re.I,
        ),
    ),
)

_HELD_RE = re.compile(r"\b(?:" + "|".join(METRIC_WORDS.values()) + r")\b", re.I)
# Parts of a question that ask for different things: "revenue and return rate".
# Not "&", which is part of category names ("Curtains & Drapes").
_PARTS_RE = re.compile(r",|;|\band\b|\bplus\b|\bas well as\b|\balong with\b", re.I)

HOLDS = (
    "It holds net revenue, units, orders and gross margin, plus stockout rates, "
    "days of supply and GMROI, for each category, for 2024 and 2025."
)


def metrics_not_held(text: str) -> list[str]:
    """The metrics the text names that the data holds no figure for, in list order."""
    return [name for name, pattern in NOT_HELD if pattern.search(text)]


def asks_held_metric(question: str) -> bool:
    """A part of the question asks for a metric the data holds.

    A part that names a metric the data does not hold is read as asking for it
    alone: "cancellation rate for Area Rugs orders" asks for no orders.
    """
    for part in _PARTS_RE.split(question):
        if metrics_not_held(part):
            continue
        if _HELD_RE.search(part):
            return True
    return False


def not_held_line(names: list[str]) -> str:
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]
    return f"The data does not include {joined}. {HOLDS}"


# -- the writer's own "no data" sentences ---------------------------------------

_NO_DATA_RE = re.compile(
    r"\bno\s+(?:\w+\s+)?(?:data|figures?|information|numbers?|breakdown|split)\b"
    r"|\b(?:does|do|did)(?:\s+not|n['’]t)\s+(?:include|contain|provide|show|have|return|break|cover|report)\b"
    r"|\bnot\s+(?:available|provided|broken\s+down|included|shown|reported|split)\b"
    r"|\b(?:isn['’]t|aren['’]t|wasn['’]t|weren['’]t)\s+(?:available|provided|included|broken\s+down|shown|split)\b"
    r"|\bunavailable\b"
    r"|\b(?:cannot|can['’]t|can\s+not)\s+(?:be\s+)?(?:shown|show|determined|determine|provided|provide"
    r"|broken\s+down|break|given|give|answered|answer)\b",
    re.I,
)
# True statements about the data: a window with no unit sold, or no stock snapshot.
_TRUE_ZERO_RE = re.compile(
    r"\b(?:no|zero|0)\s+units\b|\bwere\s+(?:not\s+)?sold\b|\bsold\s+(?:nothing|no)\b"
    r"|\bno\s+sales\b|\bsnapshots?\b|\bnothing\b",
    re.I,
)
# Limits of the data that are real: kept.
_OTHER_LIMIT_RE = re.compile(
    r"\b(?:sub-?categor\w*|products?|skus?|items?|brands?|competitors?|ashley|markets?"
    r"|industry|regions?|stores?|channels?|online|colou?rs?|sizes?|customers?"
    r"|best[- ]?sellers?|top\s+\d+|promotions?|promos?|tariffs?|prices?|pricing|plans?"
    r"|budgets?|targets?|forecasts?|projections?|10-k|causes?|reasons?|drivers?|gap"
    r"|difference|calculated|weekly|weeks?|daily|days?)\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_SPLIT_WORDS_RE = re.compile(
    r"\b(?:quarterly|monthly|(?:by|per|each|every)\s+(?:quarter|month|half)s?"
    r"|quarter[- ]by[- ]quarter|month[- ]by[- ]month|broken\s+down|breakdown|split)\b",
    re.I,
)
_PERIOD_WORDS_RE = re.compile(
    r"\b(?:2024|2025|q[1-4]|h[12]|quarters?|months?|half|halves|(?:full|last|prior|previous"
    r"|this)\s+year|ly|january|february|march|april|may|june|july|august|september"
    r"|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b",
    re.I,
)


def no_data_kind(sentence: str, asked_not_held: list[str] = ()) -> str | None:
    """Why a sentence of the draft is taken out, or None when it stays.

    "metric": it says a metric the question asked for, one with a fixed line, is
    missing. "split": it says figures by quarter, month or half are missing.
    "period": it says a year, half, quarter or month of 2024-2025 is missing.
    """
    if not _NO_DATA_RE.search(sentence) or _TRUE_ZERO_RE.search(sentence):
        return None
    if any(p.search(sentence) for name, p in NOT_HELD if name in asked_not_held):
        return "metric"
    # A sentence that gives a figure too is kept whole: "GMROI is reported only
    # for Sofas (0.65 in Q4 2025); no GMROI figure is provided for Area Rugs" is
    # about a category the plan did not query, not about a period.
    if has_figure(sentence):
        return None
    if metrics_not_held(sentence) or _OTHER_LIMIT_RE.search(sentence):
        return None
    if any(y not in ("2024", "2025") for y in _YEAR_RE.findall(sentence)):
        return None
    if _SPLIT_WORDS_RE.search(sentence):
        return "split"
    if _PERIOD_WORDS_RE.search(sentence):
        return "period"
    return None


class _Kinds:
    """A pattern-like object for strip_sentences_matching that keeps what it found."""

    def __init__(self, asked_not_held: list[str]) -> None:
        self.asked = asked_not_held
        self.found: list[str] = []

    def search(self, text: str) -> bool | None:
        kind = no_data_kind(text, self.asked)
        if kind is None:
            return None
        self.found.append(kind)
        return True


def strip_no_data(answer: str, question: str) -> tuple[str, list[str]]:
    """The draft without the sentences no_data_kind takes out, and their kinds."""
    kinds = _Kinds([n for n in metrics_not_held(question)])
    kept = strip_sentences_matching(answer, kinds)  # type: ignore[arg-type]
    return kept.strip(), kinds.found


_LABEL_RE = re.compile(r"\b(?:19|20)\d{2}\b|\b[QH][1-4]\b|\[\d{1,2}\]", re.I)


def has_figure(text: str) -> bool:
    """A number other than a year, a quarter or half label, or a citation marker."""
    return bool(re.search(r"\d", _LABEL_RE.sub(" ", text)))


# The replan after every sentence was taken out, and the replies when the
# second draft still has nothing.
SPLIT_NOTE = "Split the period by quarter: plan one query for each quarter."
SPLIT_HINT = "Try asking for one quarter at a time, for example: Sofas revenue in Q1 2025."


# A question that names its period in full, planned twice, and still nothing:
# the period it named, and what the data holds. Never a hint to name the year
# (M2-A2-12 named it).
def not_found_line(periods: list[str]) -> str:
    named = " and ".join(periods) if periods else "this period"
    return (
        f"I could not find these figures for {named}. The data holds net revenue, units, "
        "orders and gross margin, plus stockout rates, days of supply and GMROI, for each "
        "category, for 2024 and 2025."
    )


# Gross profit in dollars: only the gmroi query returns it. category_summary has
# net revenue and gross margin %, and a writer left with those works the dollar
# figure out itself (M2-A2-12 run 3), which no source holds. "Gross profit
# margin" is the percentage, which category_summary has.
_GROSS_PROFIT_RE = re.compile(
    r"\bgross[- ]profits?\b(?!\s+(?:margin|%|percent))|\bgross[- ]margin\s+(?:dollars|\$)"
    r"|\bGP\s*(?:\$|dollars)|\$\s*GP\b",
    re.I,
)


def asks_gross_profit(question: str) -> bool:
    return bool(_GROSS_PROFIT_RE.search(question))


TOO_MANY_PARTS_HINT = (
    "Try asking for one year at a time, for example: Sofas revenue by month in 2025."
)
TOO_MANY_QUERIES_HINT = (
    "Try asking for one category at a time, for example: Sofas revenue by month in 2025."
)
