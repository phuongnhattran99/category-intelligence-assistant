"""The reply when no category of a turn is in the catalog - written by code (CM, 27/11 18:54-19:40).

"How did headboards do in 2025?" was answered by the model, in its own words
each time (S05 on a71f1fa, 27/11: "could not find a category named
Headboards", "isn't recognized", "no figures are available"), which the eval
could only guess at with phrases. The category manager decided:

  1. When every category the planner named this turn is unknown to the catalog
     and the turn searches no 10-K, code writes the reply, with no figures and
     no model call: 'No category named "Headboards".', then the closest catalog
     names with their product counts, or that none is close.
  2. A word the synonym table keeps apart from a broader category (headboards)
     leads with that category and says what it holds, from the table.
  3. Then the question back: which catalog category, and the period when
     neither the question nor a query carried from the turn before gives one
     (or the year, when it names a quarter without one, carried or not).

The closest names are CategoryCatalog.suggest: a shared stem, never a small
category first. A turn that names one known category and one unknown goes to
the model as before, with the same suggestions in the tool result.
"""

from __future__ import annotations

import re

from app.agent.clarify import (
    PERIOD_QUESTION,
    TIME_RE,
    Synonyms,
    mentions_synonym,
    year_missing,
    year_question,
)
from app.agent.plan import PlanOutcome, SalesQuery
from app.tools.catalog import SMALL_CATEGORY, CategoryCatalog, normalize

CLOSING_QUESTION = "Which catalog category do you mean?"

# "How are recliners doing?": the thing asked about, when the planner asks
# back instead of planning it. Not the company, the business as a whole, or
# the assistant.
_SUBJECT_RE = re.compile(
    r"\bhow\s+(?:are|is|did|was|were|has|have)\s+(?:the\s+|our\s+|my\s+)?"
    r"(?P<subject>[\w'&\- ]+?)\s+(?:do|doing|did|perform\w*|sell\w*|sold|go|going|went"
    r"|trend\w*|grow\w*|grew)\b",
    re.I,
)
_NOT_A_PRODUCT = {
    "we", "you", "u", "ya", "yourself", "it", "they", "things", "everything", "business",
    "sales", "revenue", "margins", "margin", "units", "the company", "company", "wayfair",
    "wayfair's", "we all", "us", "market", "markets", "competitors", "competition",
    "promotions", "promos", "promotion", "prices", "pricing", "customers", "traffic", "orders",
}  # fmt: skip


def unknown_subjects(question: str, catalog: CategoryCatalog, synonyms: Synonyms) -> list[str]:
    """What a "how is X doing" question asks about, when X is no catalog name or table word."""
    from app.agent.scope import (
        asks_about_brand,
        asks_about_market,
        names_competitor,
        without_retailers,
    )

    if names_competitor(question) or asks_about_brand(question) or asks_about_market(question):
        return []
    names: list[str] = []
    for found in _SUBJECT_RE.finditer(without_retailers(question)):
        subject = found.group("subject").strip()
        if subject.casefold() in _NOT_A_PRODUCT or not subject:
            continue
        if catalog.mentions(subject) or mentions_synonym(subject, synonyms):
            continue
        names.append(subject)
    return names


def unknown_names(queries: list[SalesQuery], catalog: CategoryCatalog) -> list[str]:
    """Every category the queries name, when none is in the catalog; otherwise []."""
    names: list[str] = []
    for query in queries:
        for name in query.categories:
            if catalog.resolve(name) is not None:
                return []
            if name not in names:
                names.append(name)
    return names


def _count(products: int) -> str:
    """'1,555 products', or for a category of SMALL_CATEGORY or fewer the warning
    the category line uses: 'only 10 products in the catalog' (CM 28/11)."""
    plural = "" if products == 1 else "s"
    if products <= SMALL_CATEGORY:
        return f"only {products} product{plural} in the catalog"
    return f"{products:,} product{plural}"


def closest(name: str, catalog: CategoryCatalog, synonyms: Synonyms) -> list[str]:
    """The suggestions for one unknown name, each with its count and any description."""
    key = normalize(name)
    shown: list[str] = []
    seen: list[str] = []
    for broader in synonyms.not_mapped.get(key, []):
        category = catalog.resolve(broader)
        if category is None:
            continue
        note = synonyms.describe.get(key)
        shown.append(
            f"{category.name} ({_count(category.products)}" + (f"; {note})" if note else ")")
        )
        seen.append(category.name)
    for other in catalog.suggest(name):
        category = catalog.resolve(other)
        if category is None or category.name in seen or len(shown) >= 3:
            continue
        shown.append(f"{category.name} ({_count(category.products)})")
        seen.append(category.name)
    return shown


def not_found_reply(
    names: list[str],
    question: str,
    outcome_queries: list[SalesQuery],
    catalog: CategoryCatalog,
    synonyms: Synonyms,
    *,
    carried: bool = False,
) -> str:
    parts: list[str] = []
    for name in names:
        # The planner's spelling, capitalised as a catalog name would be.
        name = name if any(ch.isupper() for ch in name) else name.title()
        options = closest(name, catalog, synonyms)
        if options:
            parts.append(f'No category named "{name}". Closest: {", ".join(options)}.')
        else:
            parts.append(f'No category named "{name}". No catalog category is close to that name.')
    parts.append(CLOSING_QUESTION)
    if not TIME_RE.search(question) and not carried:
        parts.append(PERIOD_QUESTION)
    else:
        missing = year_missing(question, PlanOutcome("plan", queries=outcome_queries))
        if missing:
            parts.append(year_question(missing))
    return " ".join(parts)
