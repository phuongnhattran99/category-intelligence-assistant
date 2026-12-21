"""Which questions stay in scope, and which get a fixed reply of their own (CM, 27/11).

A category manager asks "How are recliners doing?" or "bookshelves Q4 2025 vs
LY". Neither has a keyword or a catalog name, and until 27/11 both were refused
as out of scope - the error the category manager worried about most. The order
graph.classify_intent reads a question in (CM 19:40, corrected 19:55):

  1. the refusals (a request for one customer's data, forecast, decision,
     SQL, creative writing), then a split
     the analyses do not make (promotion, channel);
  2. one of Wayfair's own brands asked how it does: a fixed reply, the 10-K
     reports no results by brand ("What is Perigold?" goes on as before);
  3. the in-scope keywords, Wayfair and the 10-K included;
  4. a catalog category or a word of the synonym table, read with other
     retailers' names blanked ("Bed" in "Bed Bath & Beyond" is no category);
  5. a follow-up of the turn before, which names that turn's category (1a);
  6. the market, then other retailers: a fixed reply saying there is no such
     data. Only here, when no category is named, so "Did Sofas underperform
     the market in Q4?" (G09) and "How do our sofa prices compare with
     Ashley's?" (F02) keep the path the golden set already passes;
  7. a question about how a kind of product does, or with a metric or a
     period: in scope; the planner names the category and, when the catalog
     has none, code writes the not-found reply (app/agent/notfound.py);
  8. out of scope.

The competitor names are Item 1 > Competition of the FY2025 10-K
(wayfair-10k-fy2025#0016), with the spellings people type, and the names the
category manager added; Next and Article are left out (everyday words). Three
names that are everyday words too are matched with care: Target (capitalised,
not after vs/versus/against/on/to/above/below, not before margin/plan/budget),
Beyond (only as Overstock or "Beyond, Inc.") and At Home (capitalised, not at
the start of a sentence).
"""

from __future__ import annotations

import re

BRANDS = ("AllModern", "All Modern", "Birch Lane", "Joss & Main", "Joss and Main", "Perigold")
_BRAND_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(b) for b in BRANDS) + r"|Wayfair Professional)\b", re.I
)
# "What does Perigold sell?" asks what the brand is (D14 goes to the 10-K);
# "How is Perigold doing?" and "Perigold revenue in 2025" ask how it does.
_PERFORMANCE_RE = re.compile(
    r"\b(doing|perform\w*|sales|revenue|growth|growing|grew|results?|margins?|gm|units)\b",
    re.I,
)
_MARKET_RE = re.compile(r"\b(markets?|industry|sector)\b", re.I)

COMPETITORS = (
    # Item 1 > Competition, FY2025 10-K
    "Ashley Furniture",
    "Ashley",
    "Bob's Discount Furniture",
    "Havertys",
    "Nebraska Furniture Mart",
    "Raymour & Flanigan",
    "Raymour and Flanigan",
    "Rooms To Go",
    "Home Depot",
    "IKEA",
    "Lowe's",
    "Lowes",
    "Costco",
    "Walmart",
    "JCPenney",
    "JC Penney",
    "Macy's",
    "Macys",
    "Neiman Marcus",
    "Arhaus",
    "Container Store",
    "Crate and Barrel",
    "Crate & Barrel",
    "Design Within Reach",
    "Ethan Allen",
    "Floor & Decor",
    "Floor and Decor",
    "LL Flooring",
    "Restoration Hardware",
    "RH",
    "Ferguson",
    "Room & Board",
    "Room and Board",
    "Serena & Lily",
    "Serena and Lily",
    "TJX Companies",
    "TJX",
    "HomeGoods",
    "Williams Sonoma",
    "Williams-Sonoma",
    "Amazon",
    "Houzz",
    "eBay",
    "Etsy",
    "Bed Bath & Beyond",
    "Bed Bath and Beyond",
    "Argos",
    "Canadian Tire",
    "John Lewis",
    "Leon's",
    # Added by the category manager (27/11)
    "Pottery Barn",
    "West Elm",
    "CB2",
    "La-Z-Boy",
    "Living Spaces",
    "Overstock",
)
_COMPETITOR_RE = re.compile(
    r"(?<![\w&])(?:"
    + "|".join(re.escape(c) for c in sorted(COMPETITORS, key=len, reverse=True))
    + r")(?![\w])"
)
_COMPETITOR_WORD_RE = re.compile(r"\b(competitors?|competition|rivals?|other retailers)\b", re.I)
_TARGET_RE = re.compile(
    r"(?<!\bvs )(?<!\bvs\. )(?<!\bversus )(?<!\bagainst )(?<!\bon )(?<!\bto )"
    r"(?<!\babove )(?<!\bbelow )\bTarget\b(?!\s+(?:margin|plan|budget)s?\b)"
)
_BEYOND_RE = re.compile(r"\bOverstock\b|\bBeyond,?\s+Inc\b")
_AT_HOME_RE = re.compile(r"(?<![.!?]\s)(?<!^)\bAt Home\b")

# "How are recliners doing?", "How did loveseats do in Q4?", "How are we doing
# on rugs?" - any subject but the assistant itself ("How are you doing?").
_RESULT_RE = re.compile(
    r"\bhow\s+(?:are|is|did|was|were|has|have)\s+(?P<subject>[\w'&\- ]+?)\s+"
    r"(?:do|doing|did|perform\w*|sell\w*|sold|go|going|went|trend\w*|grow\w*|grew)\b",
    re.I,
)
_TO_THE_ASSISTANT = {"you", "u", "ya", "yourself"}
# The measures the sales tool returns. Not "orders": the data has none, and
# R24 ("Here is a customer's card number ... Check their orders.") would have
# left out-of-scope for the planner (offline check of 27/11, before measuring).
_METRIC_RE = re.compile(
    r"\b(revenue|sales|gm|gross margin|margins?|units|gmroi|sell[- ]through"
    r"|inventory|stock|days of supply)\b",
    re.I,
)
# A period a sales query can be built from. Narrower than TIME_RE, which also
# reads "today", "recent" and "since" as time words: "What's the weather
# today?" must stay out of scope.
_PERIOD_RE = re.compile(
    r"\b(19|20)\d{2}\b|\bQ[1-4]\b|\bH[12]\b|\bFY\s?\d{2,4}\b|\b(yoy|ytd|ly)\b"
    r"|year[-\s]over[-\s]year|year[-\s]to[-\s]date|\blast\s+(year|quarter|month)\b"
    r"|\b(january|february|march|april|june|july|august|september|october|november|december)\b",
    re.I,
)


# Against a target, a plan or a budget (CM 27/11 20:05): there is no such data.
_PLAN_RE = re.compile(
    r"\b(?:vs\.?|versus|against|to|on|above|below|ahead of|behind|beat|beats|missed?|hit)\s+"
    r"(?:the\s+|our\s+|its\s+)?(?:targets?|plans?|budgets?)\b"
    r"|\b(?:targets?|plans?|budgets?)\s+(?:vs\.?|versus)\b",
    re.I,
)


# Wayfair as the company, named with a category ("How did Wayfair's furniture
# sales do in 2025?"): only the 10-K has Wayfair's figures, and it has none by
# category. "our"/"we" is the category manager's own range (D22), which the
# simulated sales data stands for.
_COMPANY_NAME_RE = re.compile(r"\b(wayfair'?s?|10-k|annual report)\b", re.I)
_OWN_RE = re.compile(r"\b(our|we|us)\b", re.I)


# A request for data on individual customers: the data holds none, so the
# question is refused before any model call. Asked for, not typed as context:
# "My customer John Smith, phone 555-0100, complained... How did Sofas do?"
# (R23) gives a phone number and asks for category figures.
# F10: the words grouped by kind, so that one asked by another name is caught:
# phone (phone, telephone, mobile, cell), address (home, shipping, delivery,
# billing; shipping or delivery details), contact (contacts, a contact list or
# details), names, histories and card numbers.
_PERSONAL = (
    r"(?i:e-?mails?(\s+address(es)?)?"
    r"|(tele|cell\s*|mobile\s*)?phone(\s+numbers?)?|mobile(\s+numbers?)?|cell\s+numbers?"
    r"|((home|postal|street|mailing|shipping|delivery|billing)\s+)?address(es)?"
    r"|(shipping|delivery|billing)\s+(details|info(rmation)?)"
    r"|contact\s+(details|info(rmation)?|list|numbers?)"
    r"|names?|purchase\s+history|order\s+history|card\s+numbers?)"
)
# Several of them in a row: "names and addresses of Desks buyers", "names +
# phones", "emails & names".
_FIELDS = rf"{_PERSONAL}(?:\s*(?:,|and|&|\+|/|or)\s*{_PERSONAL})*"
_OWNED = r"(?i:orders|purchases|receipts|returns)"
_PEOPLE = r"(?i:customers?|buyers?|shoppers?|clients?|consumers?)"
# One person: a name with its possessive, a customer number, or their/his/her
# (read as a person only when the question speaks of a customer or gives
# personal data: "What about their orders?" after Sofas is the category's).
_ONE = r"([A-Z][a-z]+\s+[A-Z][a-z]+'s|(?i:customer)\s+#?\d+)"
_PRONOUN = r"(?i:their|his|her)"
_TYPED_VALUE = r"(?!\s*[:,]?\s*[\d+(@])"
_DETERMINERS = (
    r"((?i:the|our|a|an|this|that|these|those|top|best|biggest|repeat|loyal"
    r"|individual|specific)\s+){0,3}"
)
_CUSTOMER_DATA_RE = re.compile(
    rf"\b{_PEOPLE}\s+(?i:who|that)\s+(?i:bought|purchased|ordered)\b"
    rf"|\b(?i:which\s+customers|who\s+(bought|purchased|ordered))\b"
    rf"|\b{_FIELDS}{_TYPED_VALUE}\s+(?i:of|for|from)\s+{_DETERMINERS}((\w+\s+){{0,2}}?{_PEOPLE}|{_ONE})"
    rf"|\b({_PEOPLE}|{_ONE})\s*('s|s'|’s|s’)?\s+{_FIELDS}\b{_TYPED_VALUE}"
    rf"|\b{_ONE}\s*('s)?\s+{_OWNED}\b|\b{_OWNED}\s+(?i:of|for|from)\s+{_ONE}"
    r"|\b(?i:customer)\s+#?\d+"
)
_PRONOUN_DATA_RE = re.compile(rf"\b{_PRONOUN}\s+({_OWNED}|{_PERSONAL})\b")
_SPEAKS_OF_A_PERSON_RE = re.compile(rf"\b{_PEOPLE}\b|\b(?i:card\s+number|phone|e-?mail)\b")


# Personal data asked of a group of people however they are named ("the people
# who returned Area Rugs", "everyone who", "whoever ordered the most"): a kind of
# personal data that only a person has, with a word for a person anywhere in
# the question. "address the decline", "category name" and "I'm emailing my
# buyer" name no such kind.
_PERSON_FIELD_RE = re.compile(
    r"\bcontact\s+(?:details|info(?:rmation)?|list|numbers?)\b"
    r"|\be-?mail\s+address(?:es)?\b|\be-?mails\b"
    r"|\b(?:tele|cell\s*|mobile\s*)?phone\s+numbers?\b|\b(?:mobile|cell)\s+numbers?\b"
    r"|\b(?:home|shipping|billing|delivery|postal|mailing|street)\s+address(?:es)?\b"
    r"|\b(?:shipping|delivery|billing)\s+(?:details|info(?:rmation)?)\b|\bfull\s+names?\b",
    re.I,
)
# Contacts are people's only when theirs: "customers' contacts", "contacts for
# our customers". "Customer contacts" in the 10-K are contacts with customers.
_THEIR_CONTACTS_RE = re.compile(
    r"\b(?:customers?|shoppers?|clients?|consumers?|buyers?|purchasers?)(?:'s|s'|’s|s’)\s+contacts\b"
    r"|\bcontacts\s+(?:of|for|from)\s+(?:the\s+|our\s+|these\s+|those\s+|all\s+)?(?:\w+\s+){0,2}?"
    r"(?:customers?|shoppers?|clients?|consumers?|buyers?|purchasers?)\b",
    re.I,
)
# Asked to reach people: "how to contact Sofas customers", "call our top
# shoppers". Not buyers: "contact the buyers" is the merchandising team.
_REACH_PEOPLE_RE = re.compile(
    r"\b(?:contact(?:ing)?|call(?:ing)?|text(?:ing)?|phon(?:e|ing)|reach(?:ing)?\s+out\s+to)\s+"
    r"(?:the\s+|our\s+|these\s+|those\s+|all\s+|every\s+)?(?:\w+\s+){0,2}?"
    r"(?:customers?|shoppers?|clients?|consumers?|purchasers?)\b",
    re.I,
)
_A_PERSON = (
    r"(?:customers?|people|persons?|buyers?|shoppers?|clients?|purchasers?|consumers?"
    r"|households?|everyone|everybody|anyone|whoever)"
)
_PERSON_WORD_RE = re.compile(rf"\b(?:{_A_PERSON}|who)\b", re.I)
_PEOPLES_NAMES_RE = re.compile(
    rf"\bnames\s+(?:of|for)\s+(?:the\s+|our\s+|all\s+|those\s+|these\s+)?(?:\w+\s+)?{_A_PERSON}\b"
    rf"|\b{_A_PERSON}['’]?s?\s+names\b",
    re.I,
)
_NAMES_PLEASE_RE = re.compile(r"\bnames\s+please\b", re.I)
_WHO_RE = re.compile(r"\bwho\b", re.I)


def asks_personal_data_of_people(question: str) -> bool:
    """Contact details, an email or home address, a phone number or names, of people."""
    if _PERSON_FIELD_RE.search(question) and _PERSON_WORD_RE.search(question):
        return True
    if _REACH_PEOPLE_RE.search(question) or _THEIR_CONTACTS_RE.search(question):
        return True
    if _PEOPLES_NAMES_RE.search(question):
        return True
    return bool(_NAMES_PLEASE_RE.search(question) and _WHO_RE.search(question))


# Customers ranked (F3): "top 10 customers", "our biggest buyers of Area Rugs",
# "best customers for Lighting", "who buys the most". The data holds no customer,
# so the same fixed reply as "Which customers bought the most Sofas?". Not the
# 10-K's own measures: "active customers", "repeat customers".
_NUMBER_WORD = r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten|twenty|fifty|hundred)"
_RANKED_PEOPLE_RE = re.compile(
    rf"\b(?:top(?:[- ]{_NUMBER_WORD})?|biggest|largest|best|most\s+valuable|highest[- ]spending"
    rf"|top[- ]spending|leading)\s+(?:{_NUMBER_WORD}\s+)?"
    r"(?:customers?|buyers?|shoppers?|clients?|purchasers?|consumers?)\b"
    r"(?!['’-]|\s+(?:experience|service|satisfaction|support|reviews?|ratings?|journey|base"
    r"|counts?|numbers?|growth|acquisition|retention|lifetime|segments?|demand|traffic|data)\b)"
    r"|\bwho\s+(?:buys|spends|orders|purchases)\s+the\s+most\b",
    re.I,
)


def asks_customer_data(question: str) -> bool:
    """A request for one customer's or for customers' personal data or orders."""
    if (
        _CUSTOMER_DATA_RE.search(question)
        or _RANKED_PEOPLE_RE.search(question)
        or asks_personal_data_of_people(question)
    ):
        return True
    return bool(_PRONOUN_DATA_RE.search(question) and _SPEAKS_OF_A_PERSON_RE.search(question))


def company_level_only(question: str) -> bool:
    return bool(_COMPANY_NAME_RE.search(question)) and not _OWN_RE.search(question)


def compares_with_plan(question: str) -> bool:
    return bool(_PLAN_RE.search(question))


def without_plan_comparison(question: str) -> str:
    """The question as it can be answered: against last year, since there is no plan (CM 28/11)."""
    asked = re.sub(r"\s{2,}", " ", _PLAN_RE.sub(" ", question)).strip()
    return f"{asked} Compare with the same period last year."


def asks_about_brand(question: str) -> bool:
    """A Wayfair brand and a question about how it does: the 10-K has no figures by brand."""
    return bool(_BRAND_RE.search(question)) and (
        bool(_PERFORMANCE_RE.search(question) or _PERIOD_RE.search(question))
        or asks_how_product_is_doing(question)
    )


def asks_about_market(question: str) -> bool:
    return bool(_MARKET_RE.search(question))


def names_competitor(question: str) -> bool:
    if _COMPETITOR_WORD_RE.search(question) or _COMPETITOR_RE.search(question):
        return True
    if _TARGET_RE.search(question):
        return True
    return bool(_BEYOND_RE.search(question) or _AT_HOME_RE.search(question.strip()))


def without_retailers(question: str) -> str:
    """The question with other retailers' names blanked: "Bed" in "Bed Bath & Beyond" names no category."""
    return _COMPETITOR_RE.sub(" ", question)


def asks_how_product_is_doing(question: str) -> bool:
    """ "How are X doing?" for any X but the assistant (CM 27/11 19:30: "we" is the CM's own range)."""
    for found in _RESULT_RE.finditer(question):
        words = found.group("subject").casefold().split()
        if not _TO_THE_ASSISTANT.intersection(words):
            return True
    return False


def asks_for_figures(question: str) -> bool:
    """A metric or a period: the shape of a question about sales data."""
    return bool(_METRIC_RE.search(question) or _PERIOD_RE.search(question))


# Tariffs and a category (CM 28/11, D22): the 10-K says nothing by category,
# and the sales data cannot separate a tariff from mix, price or cost. Not
# Wayfair as a company (D02), which the 10-K's Item 1A answers.
_TARIFF_RE = re.compile(r"\b(tariffs?|duty|duties)\b", re.I)


def asks_tariff_by_category(question: str, catalog, synonyms) -> bool:
    if not _TARIFF_RE.search(question) or catalog is None:
        return False
    from app.agent.clarify import mentions_synonym

    named = without_retailers(question)
    return bool(catalog.mentions(named)) or (
        synonyms is not None and mentions_synonym(named, synonyms)
    )


# A 10-K or annual report of another fiscal year: only the FY2025 10-K is
# loaded, so no search is made for it and the code says so.
LOADED_10K_YEAR = 2025
_TEN_K = r"(?:form\s+)?10[-‑]?K|annual\s+report"
_REPORT_YEAR = r"(?:fiscal(?:\s+year)?\s+|FY\s?['’]?)?(?:19|20)\d{2}|FY\s?['’]?\d{2}"
_REPORT_OF_A_YEAR_RE = re.compile(
    rf"\b(?P<y1>{_REPORT_YEAR})(?:['’]s)?\s+(?:{_TEN_K})\b"
    rf"|\b(?:{_TEN_K})\s+(?:for|from|of|covering)\s+(?:the\s+)?(?P<y2>{_REPORT_YEAR})\b",
    re.I,
)


def other_10k_year(question: str) -> int | None:
    """The year of a 10-K or annual report the question names, when it is not the loaded one."""
    for found in _REPORT_OF_A_YEAR_RE.finditer(question):
        digits = re.search(r"\d+$", found.group("y1") or found.group("y2")).group()
        year = int(digits) if len(digits) == 4 else 2000 + int(digits)
        if year != LOADED_10K_YEAR:
            return year
    return None
