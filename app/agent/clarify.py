"""Questions back decided in code, after the planner (week5-plan §7.2).

Two gaps of the golden set the planner closes only by luck:

  - F04 "What was revenue for Sofas?": no period, and the planner picks the
    latest quarter. Spike v8 (24/11) fixed it with a prompt rule and broke the
    mixed question and the questions that describe a change, so it is a rule
    in code here, applied to the plan the model made.
  - F03 "How are chairs doing?": "chairs" matches the 14-product category
    Chairs, which no category manager means (CM, 19/11). A synonym table
    marks such words ambiguous.

The period rule asks back only when every condition holds: the plan has a
sales query, no 10-K search (a plan with a search is an explanatory question)
and no query carried from the turn before; and the question names no time,
no change and no cause. Measured before it was written into the app, on the
six runs of 24-25/11 (798 turns): the first version also caught D22 ("What's
the tariff impact on our Sofas margin?", expected "no data") in five runs,
which is why searches and cause words were added; the final one fires on F03
and F04 only, plus R03 once, a known gap of the intent classifier where
asking back still beats answering (decisions log, 25/11 23:00).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.agent.periods import named_periods
from app.agent.plan import FALLBACK_CLARIFICATION, PlanOutcome, SalesQuery
from app.agent.scope import asks_about_market, compares_with_plan, names_competitor
from app.tools.catalog import CategoryCatalog, normalize

SYNONYMS_PATH = Path(__file__).resolve().parents[1] / "tools" / "data" / "synonyms.json"

TIME_RE = re.compile(
    r"""\b(19|20)\d{2}\b|\bQ[1-4]\b|\bH[12]\b|\bFY\s?\d{2,4}\b|
    \b(quarter|quarterly|month|monthly|year|yearly|annual|week|weekly|season|seasonal|holiday|
    january|february|march|april|may|june|july|august|september|october|november|december|
    jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|ytd|yoy|since|period|today|recent|recently|lately)\b|
    year[-\s]over[-\s]year|year[-\s]to[-\s]date|last\s+(year|quarter|month)""",
    re.I | re.X,
)
# A question about a change names no period and is still planned: the planner
# chooses one, and the Period line says which (R34, "the Sofas decline"). Not
# the same list as _CHANGE_WORDS_RE in app/agent/periods.py, which decides
# whether a figure is compared with last year; the two are merged later. "break
# down" and "up to" are no change: "Break down Sofas revenue" asks for a period.
CHANGE_RE = re.compile(
    r"""\b(change[sd]?|changing|grow|grew|grown|growth|growing|decline[sd]?|declining|
    drop(ped|s)?|fall|fell|fallen|falling|rise|rose|risen|rising|increase[sd]?|decrease[sd]?|
    up(?!\s+to\b)|(?<!\bbreak\s)(?<!\bbroken\s)(?<!\bbroke\s)down|
    compare[sd]?|comparison|vs|versus|trend(s|ing)?|better|worse|improve[sd]?|
    underperform(ed)?|outperform(ed)?|faster|slower|shift(ed)?|slump(ed)?|jump(ed)?|
    impact(s|ed)?|effect(s)?|affect(s|ed)?|why|cause[sd]?|driver(s)?|driven|factor(s)?|because)\b""",
    re.I | re.X,
)

PERIOD_QUESTION = (
    "Which period do you mean? The sales data covers January 2024 to December 2025: "
    "for example Q4 2025, or 2025 against 2024."
)
DATA_YEARS = (2024, 2025)
# A9 (3), CM 30/11 (decisions log 14:30): the fixed question when the category is missing.
CATEGORY_QUESTION = (
    "Which category do you mean? Name it as the catalog does, for example Sofas, "
    "Area Rugs or Desks."
)


# A quarter, half or month without its year (CM 27/11 19:20-19:30): with one
# reading inside the data it is answered and the Period line says which
# ("Sofa sales Q4 YoY?" can only be Q4 2025 against Q4 2024); with two it is
# asked ("Sofas sales in Q3?", "How did Sofas do in Q4 vs Q3?"), also when a
# query is carried from the turn before.
_PARTIAL_RE = re.compile(
    r"""\b(?P<part>Q[1-4]|H[12]|january|february|march|april|june|july|august|september|
    october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b""",
    re.I | re.X,
)
_RANGE_BETWEEN_RE = re.compile(r"\s*(?:to|through|thru|until|till|and|-|\u2013|\u2014)\s*", re.I)
_BETWEEN_BEFORE_RE = re.compile(r"\bbetween\s+$", re.I)
_YEAR_GIVEN_RE = re.compile(
    r"""\b(19|20)\d{2}\b|\bFY\s?'?\d{2,4}\b|\b(yoy|ly)\b|year[-\s]over[-\s]year|
    \b(last|this|prior|previous)\s+year\b|\ba\s+year\s+(ago|earlier)\b|
    \bsame\s+(period|quarter|half|month)\b""",
    re.I | re.X,
)


@dataclass(frozen=True)
class Synonyms:
    """The category manager's table (app/tools/data/synonyms.json).

    same: a word that means exactly one category. ambiguous: a word that covers
    several; the code asks which. not_mapped: a word the planner must not turn
    into a broader category on its own (headboards: CM 26/11). describe: what
    the not-found reply says of that broader category. groups: a
    category whose answer names its catalog group (Rugs at level 1). traps: tiny
    categories named by an everyday word, never to appear as a name in an
    answer about a broader category (app/agent/naming.py).
    """

    same: dict[str, str] = field(default_factory=dict)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)
    not_mapped: dict[str, list[str]] = field(default_factory=dict)
    describe: dict[str, str] = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)
    traps: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path = SYNONYMS_PATH) -> Synonyms:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            same={normalize(k): v for k, v in data.get("same", {}).items()},
            ambiguous={normalize(k): list(v) for k, v in data.get("ambiguous", {}).items()},
            not_mapped={normalize(k): list(v) for k, v in data.get("not_mapped", {}).items()},
            describe={normalize(k): str(v) for k, v in data.get("describe", {}).items()},
            groups={k: list(v) for k, v in data.get("groups", {}).items()},
            traps=list(data.get("traps", [])),
        )


def _join(options: list[str]) -> str:
    return options[0] if len(options) == 1 else ", ".join(options[:-1]) + " or " + options[-1]


def period_missing(question: str, outcome: PlanOutcome) -> bool:
    return (
        bool(outcome.queries)
        and not outcome.searches
        and not outcome.carried
        and not TIME_RE.search(question)
        and not CHANGE_RE.search(question)
    )


def year_missing(question: str, outcome: PlanOutcome) -> list[str]:
    """The quarters, halves or months the question names without a year, if that is asked back.

    Not for a question that compares with the market, another retailer or a
    plan: those have their own reply, and G09 ("Did Sofas underperform the
    market in Q4?") expects the year-over-year change, not a question.
    """
    if not outcome.queries or outcome.searches or _YEAR_GIVEN_RE.search(question):
        return []
    if asks_about_market(question) or names_competitor(question) or compares_with_plan(question):
        return []
    parts: list[str] = []
    previous = None
    for found in _PARTIAL_RE.finditer(question):
        part = found.group("part")
        part = part.upper() if part[0] in "qQhH" and len(part) == 2 else part.title()
        # A range is one part: "January to April", "between Q1 and Q3" (F9).
        if (
            previous is not None
            and parts
            and _RANGE_BETWEEN_RE.fullmatch(question[previous.end() : found.start()])
        ):
            and_ = question[previous.end() : found.start()].strip().lower() == "and"
            if not and_ or _BETWEEN_BEFORE_RE.search(question[: previous.start()]):
                parts[-1] = f"{parts[-1]} to {part}"
                previous = None
                continue
        if part not in parts:
            parts.append(part)
        previous = found
    return parts


def with_year(text: str, year: int) -> str:
    """Each quarter, half or month named without a year gets `year`.

    Left as it is when the text gives a year in any form ("2025", "LY", "last
    year", "the same quarter"): that year is the text's own.
    """
    if _YEAR_GIVEN_RE.search(text):
        return text
    return _PARTIAL_RE.sub(lambda m: f"{m.group('part')} {year}", text)


def year_question(parts: list[str]) -> str:
    first, last = DATA_YEARS
    return (
        f"Which year do you mean for {' and '.join(parts)}: {first} or {last}? "
        f"The sales data covers January {first} to December {last}."
    )


def ambiguous_names(outcome: PlanOutcome, synonyms: Synonyms) -> dict[str, list[str]]:
    """The model's own category names that the table marks ambiguous, with their options."""
    found: dict[str, list[str]] = {}
    for query in outcome.planned:
        for name in query.categories:
            options = synonyms.ambiguous.get(normalize(name))
            if options:
                found.setdefault(name, options)
    return found


def question_back(question: str, outcome: PlanOutcome, synonyms: Synonyms) -> str | None:
    """The question back the code asks instead of running the plan, or None."""
    parts = [
        f"Which {name.lower()} do you mean: {_join(options)}?"
        for name, options in ambiguous_names(outcome, synonyms).items()
    ]
    if period_missing(question, outcome):
        parts.append(PERIOD_QUESTION)
    else:
        missing = year_missing(question, outcome)
        if missing:
            parts.append(year_question(missing))
    return " ".join(parts) or None


def _tidy_names(names: list[str], synonyms: Synonyms, catalog: CategoryCatalog | None) -> list[str]:
    # The split name is joined before the table is read (27/11): with "dresser"
    # in the table, "Dressers" + "Chests" would otherwise become
    # "Dressers & Chests" and a stray "Chests".
    joined: list[str] = []
    i = 0
    while i < len(names):
        if (
            catalog is not None
            and i + 1 < len(names)
            and catalog.resolve(names[i]) is None
            and catalog.resolve(names[i + 1]) is None
            and catalog.resolve(f"{names[i]} & {names[i + 1]}") is not None
        ):
            # "Dressers & Chests" split in two by the planner (B07): two names
            # the catalog does not know, joined by "&", that it does.
            joined.append(f"{names[i]} & {names[i + 1]}")
            i += 2
        else:
            joined.append(names[i])
            i += 1
    out: list[str] = []
    for name in joined:
        name = synonyms.same.get(normalize(name), name)
        # The catalog's own spelling ("Accent chairs" -> "Accent Chairs", "Sofa"
        # -> "Sofas"): the tool resolves it the same way, and the Period line and
        # the plan check compare names as spelled (A3 run of 27/11, S17, S18).
        known = catalog.resolve(name) if catalog is not None else None
        name = known.name if known is not None else name
        if name not in out:  # "couch" and "Sofas" in one query are one category
            out.append(name)
    return out


def _typed(question: str, word: str) -> str | None:
    """The run of the question's words that normalizes to `word`, as typed, or None."""
    spaced = re.sub(r"\s+and\s+", " & ", question.replace("\u2019", "'"))
    words = re.findall(r"&|[A-Za-z][A-Za-z'\-]*", spaced)
    size = len(word.split())
    for start in range(len(words) - size + 1):
        typed = " ".join(words[start : start + size])
        if normalize(typed) == word:
            return typed
    return None


def mentions_synonym(question: str, synonyms: Synonyms) -> bool:
    """Whether the question names a category by a word of the table.

    "How did dressers do in Q4 2025?" names no keyword and no catalog name, and
    was refused as out of scope until 27/11, though the table maps "dressers".
    """
    keys = {*synonyms.same, *synonyms.ambiguous, *synonyms.not_mapped}
    return any(_typed(question, key) is not None for key in keys)


def categories_named(
    question: str, synonyms: Synonyms, catalog: CategoryCatalog | None = None
) -> list[str]:
    """The categories the question names by a catalog name or a word of the table.

    None for a word the table marks ambiguous ("Chairs": its options are
    asked) or rules out mapping ("headboards": the not-found reply).
    """
    if ambiguous_question(question, synonyms, catalog) or any(
        _typed(question, key) is not None for key in synonyms.not_mapped
    ):
        return []
    named = [c.name for c in catalog.mentions(question)] if catalog is not None else []
    for word, category in synonyms.same.items():
        if _typed(question, word) is not None and category not in named:
            named.append(category)
    return named


def keep_unmapped(question: str, outcome: PlanOutcome, synonyms: Synonyms) -> PlanOutcome:
    """Undo a mapping the category manager ruled out, when the planner made it itself.

    "How did headboards do in 2025?" must find no category and suggest the
    closest, not answer with Beds & Headboards, whose revenue is mostly beds
    (CM, 26/11). When the question names the broader category itself, it stays.
    """
    swaps: dict[str, str] = {}
    for word, broader in synonyms.not_mapped.items():
        typed = _typed(question, word)
        if typed is None:
            continue
        for name in broader:
            if _typed(question, normalize(name)) is None:
                swaps[name] = typed.title()
    if not swaps:
        return outcome

    def fix(queries: list[SalesQuery]) -> list[SalesQuery]:
        return [
            q.model_copy(update={"categories": [swaps.get(c, c) for c in q.categories]})
            for q in queries
        ]

    return replace(outcome, queries=fix(outcome.queries), planned=fix(outcome.planned))


def _name_pattern(name: str) -> str:
    words = r"[\s\u00a0\u202f]+".join(re.escape(w) for w in name.split())
    return rf"(?<![\w&]){words}(?![\w])"


def _named_in(text: str, name: str) -> bool:
    return re.search(_name_pattern(name), text, re.IGNORECASE) is not None


def typed_catalog_names(question: str, names: list[str], governed: set[str]) -> list[str]:
    """Catalog names written in the question word for word, longest first.

    A name inside a longer one typed ("Rugs" in "Area Rugs") counts only when
    it is also typed on its own ("Rugs vs Area Rugs").
    """
    rest, found = question, []
    for name in sorted(names, key=len, reverse=True):
        if normalize(name) in governed:
            continue
        pattern = re.compile(_name_pattern(name), re.IGNORECASE)
        if pattern.search(rest):
            found.append(name)
            rest = pattern.sub("\x00", rest)
    return found


def keep_typed_names(
    question: str, outcome: PlanOutcome, synonyms: Synonyms, catalog: CategoryCatalog | None
) -> PlanOutcome:
    """A catalog name the user typed in full is the category, not a longer one holding it.

    "Rugs H1 YoY" was planned as Area Rugs in 2 runs of 5 (S08, A3 run of
    28/11): the implicit mapping the category manager ruled out on 26/11.
    When the question names a catalog category word for word, and the planner
    chose a category whose name holds it (Area Rugs holds Rugs), the code puts
    back the one typed (CM 28/11). Not for a word the synonym table governs -
    "beds", "chairs", "coffee table", "tables" are mapped, asked about or
    trap names by decision, and the table wins.
    """
    if catalog is None:
        return outcome
    governed = {*synonyms.same, *synonyms.ambiguous, *synonyms.not_mapped}
    governed |= {normalize(t) for t in synonyms.traps}
    typed = typed_catalog_names(question, catalog.names, governed)
    if not typed:
        return outcome

    def fix(queries: list[SalesQuery]) -> list[SalesQuery]:
        out = []
        for q in queries:
            names: list[str] = []
            for c in q.categories:
                holders = [t for t in typed if t != c and _named_in(c, t)]
                if c not in typed and len(holders) == 1 and holders[0] not in q.categories:
                    c = holders[0]
                if c not in names:
                    names.append(c)
            out.append(q.model_copy(update={"categories": names}))
        return out

    return replace(outcome, queries=fix(outcome.queries), planned=fix(outcome.planned))


def tidy(outcome: PlanOutcome, synonyms: Synonyms, catalog: CategoryCatalog | None) -> PlanOutcome:
    """The plan with category names put the way the catalog spells them."""

    def fix(queries: list[SalesQuery]) -> list[SalesQuery]:
        return [
            q.model_copy(update={"categories": _tidy_names(q.categories, synonyms, catalog)})
            for q in queries
        ]

    return replace(outcome, queries=fix(outcome.queries), planned=fix(outcome.planned))


def ambiguous_question(
    question: str, synonyms: Synonyms, catalog: CategoryCatalog | None = None
) -> str | None:
    """The options question for a word the table marks ambiguous (S06), or None.

    Longer catalog names are taken out first: "Dining Tables & Seating" names
    one category, and its "Tables" is not the ambiguous word. A catalog name
    that is the ambiguous word itself ("Chairs") stays: the table rules it
    ambiguous, as for the planner's names (ambiguous_names).
    """
    masked = question.replace("\u2019", "'")
    if catalog is not None:
        for category in catalog.mentions(masked):
            if normalize(category.name) not in synonyms.ambiguous:
                masked = re.sub(re.escape(category.name), " ", masked, flags=re.I)
    parts = []
    for word, options in synonyms.ambiguous.items():
        typed = _typed(masked, word)
        if typed is not None:
            parts.append(f"Which {typed.lower()} do you mean: {_join(options)}?")
    return " ".join(parts) or None


def code_question_back(
    missing: str,
    question: str,
    synonyms: Synonyms | None,
    catalog: CategoryCatalog | None = None,
) -> str:
    """The question back the code writes when the planner asks (A9 (3), log 14:30)."""
    if synonyms is not None:
        options = ambiguous_question(question, synonyms, catalog)
        if options:
            return options
    if missing == "period":
        return PERIOD_QUESTION
    if missing in ("category", "ambiguous_category"):
        return CATEGORY_QUESTION
    names_category = bool(catalog is not None and catalog.mentions(question)) or bool(
        synonyms is not None and mentions_synonym(question, synonyms)
    )
    if not named_periods(question):
        return PERIOD_QUESTION
    if not names_category:
        return CATEGORY_QUESTION
    return FALLBACK_CLARIFICATION
