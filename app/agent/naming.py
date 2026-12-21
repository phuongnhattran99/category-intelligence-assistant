"""The category line of an answer, and trap names in its body - written by code, not the model.

Measured 27/11 on bbe9168, ten runs each: asked "Coffee table GM% in 2025?",
the answer named the category in full 4 times in 10. Three times it wrote
"Coffee Tables" - the real name of a 5-product category - over the figures of
Coffee Tables & End Tables (2,322 products); once it named nothing. The
category manager decided (decisions log, 27/11 13:35-14:00):

  1. Every answer with figures opens with a line naming the categories its
     figures are for, written by code from the turn's sales queries (carried
     queries included). A name the user's word reached through the synonym
     table says so: (you asked about "coffee table"). Rugs at level 1 always
     carries its catalog group, since "rugs" is a real category name that no
     synonym maps.
  2. In the body, a trap name - the name of a tiny category that is also an
     everyday word (Beds, Coffee Tables, Chairs), capitalised as the catalog
     spells it, sentence start included - is replaced by the full name of the
     one category on the line that contains it. When two or more categories on
     the line contain it, or none does, nothing is replaced: the answer is
     marked and logged, for review by hand.
  3. A trap inside a longer catalog name ("Kids Beds", "Office Chairs",
     "Coffee Tables & End Tables") or followed by "&"/"and" is not a trap.
     Longer names are masked first, and every name written in is masked too,
     so no replacement can be replaced again.

The user's own word in lower case is kept: the line above already says which
category the figures are for.

Added 27/11 for 30/11 (CM, 19:10-20:45, decisions log):

  4. A category of 20 products or fewer says so on the line: (only 1 product
     in the catalog). 342 of the 635 catalog categories are that small.
  5. A Period line below it, from the queries the figures came from, as the
     sales tool reads them: "Period: Q4 2025 vs Q4 2024", "Period: 2025",
     "Period: Jan 2024-Dec 2025 (combined)" for a range across a year end.
  6. A trap name no category on the line owns is sent back to the model once
     (graph.py); if it is still there, a fixed note ends the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from app.tools.catalog import SMALL_CATEGORY, normalize
from app.tools.query_sales import comparison_period

_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
# The model writes some spaces as U+202F or U+00A0 ("Kids\u202fBeds", A3 run of
# 27/11, S13): a name matches with any of them between its words.
_SPACE = r"[\s\u00a0\u202f\u2009\u2007]+"


def _name(name: str) -> str:
    """A catalog name as a pattern, any kind of space between its words."""
    return _SPACE.join(re.escape(word) for word in name.split(" "))


_MASK = "\x00{}\x00"
_UNMASK = re.compile("\x00(\\d+)\x00")


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass
class Naming:
    label: str = ""
    fixes: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    period: str = ""
    small: list[str] = field(default_factory=list)


def _month_end(d: date) -> bool:
    return (d + timedelta(days=1)).day == 1


def span(start: date, end: date) -> str:
    """One period as a category manager writes it."""
    y = start.year
    if start.day == 1 and _month_end(end):
        months = (end.year - y) * 12 + end.month - start.month + 1
        if months == 12 and start.month == 1:
            return str(y)
        if months == 6 and start.month in (1, 7):
            return f"H{1 if start.month == 1 else 2} {y}"
        if months == 3 and start.month in (1, 4, 7, 10):
            return f"Q{(start.month - 1) // 3 + 1} {y}"
        if months == 1:
            return f"{_MONTHS[start.month - 1]} {y}"
        text = f"{_MONTHS[start.month - 1]} {y}\u2013{_MONTHS[end.month - 1]} {end.year}"
    else:
        text = (
            f"{start.day} {_MONTHS[start.month - 1]} {y}"
            f"\u2013{end.day} {_MONTHS[end.month - 1]} {end.year}"
        )
    return text + (" (combined)" if end.year != y else "")


def period_line(queries: Iterable[Mapping[str, Any]], categories: list[str]) -> str:
    """The periods of the queries behind the answer's figures, or "" when there are none.

    A query with no comparison whose period is already the other side of a
    comparison is not listed again: "2025 vs 2024", not "2025 vs 2024; 2024"
    (P01 in 3 of 10 runs, A3 run of 27/11).
    """
    wanted = {normalize(c) for c in categories}
    spans: list[tuple[str, str | None]] = []
    for query in queries:
        if not {normalize(c) for c in query.get("categories", [])} & wanted:
            continue
        start = date.fromisoformat(str(query["period_start"]))
        end = date.fromisoformat(str(query["period_end"]))
        other = comparison_period(start, end, query.get("compare_to", "none"))
        spans.append((span(start, end), span(*other) if other is not None else None))
    compared = {s for pair in spans if pair[1] is not None for s in pair}
    seen: list[str] = []
    for main, other in spans:
        if other is None and main in compared:
            continue
        text = f"{main} vs {other}" if other is not None else main
        if text not in seen:
            seen.append(text)
    return f"Period: {'; '.join(seen)}" if seen else ""


def going_into_period_line(
    queries: Iterable[Mapping[str, Any]],
    categories: list[str],
    question: str,
    going_into: Iterable[Mapping[str, Any]],
) -> str:
    """The Period line of a turn with "going into": the period used, and what it stands for.

    One period for every figure: the plain line, with "(going into X vs going
    into Y)" only for a comparison the question names. Figures for different
    periods: each period labelled with its figure, the moved one saying what
    it stands for ("Period: revenue Q4 2025; days of supply Q3 2025 (going
    into Q4 2025)").
    """
    from app.agent.periods import metric_label

    queries = list(queries)
    units = list(going_into)
    base = period_line(queries, categories)
    if not units or not base:
        return base

    def unit_of(query: Mapping[str, Any]) -> Mapping[str, Any] | None:
        window = (str(query["period_start"]), str(query["period_end"]))
        return next((u for u in units if (u["start"], u["end"]) == window), None)

    def says(unit: Mapping[str, Any]) -> str:
        if unit.get("compared_named"):
            return f"going into {unit['named']} vs going into {unit['compared_named']}"
        return f"going into {unit['named']}"

    analyses = list(dict.fromkeys(str(q.get("analysis")) for q in queries))
    texts = {
        a: period_line([q for q in queries if q.get("analysis") == a], categories).removeprefix(
            "Period: "
        )
        for a in analyses
    }
    texts = {a: t for a, t in texts.items() if t}
    if len(set(texts.values())) <= 1:
        named = [says(u) for u in units if u.get("compared_named")]
        moved = any(unit_of(q) for q in queries)
        return f"{base} ({'; '.join(named)})" if named and moved else base
    parts = []
    for a, text in texts.items():
        unit = next((unit_of(q) for q in queries if q.get("analysis") == a and unit_of(q)), None)
        part = f"{metric_label(question, a)} {text}"
        parts.append(f"{part} ({says(unit)})" if unit else part)
    return "Period: " + "; ".join(parts)


def small_note(products: int) -> str:
    return f" (only {products} product{'' if products == 1 else 's'} in the catalog)"


def trap_note(unresolved: list[str]) -> str:
    """The fixed line after an answer whose trap names stayed unresolved (CM 27/11 18:54)."""
    names = list(dict.fromkeys(unresolved))
    quoted = " and ".join(f'"{n}"' for n in names)
    verb = "refers" if len(names) == 1 else "refer"
    return f"Note: {quoted} in this answer {verb} to the categories listed above."


def answer_categories(citations: list[dict[str, Any]]) -> list[str]:
    """The categories this turn's figures are for: sales queries that returned data, in order."""
    seen: list[str] = []
    for c in citations:
        name = c.get("category")
        if c.get("tool") == "query_sales" and not c.get("error") and name and name not in seen:
            seen.append(name)
    return seen


def asked_as(question: str, category: str, same: dict[str, str]) -> str | None:
    """The user's words that the synonym table maps to `category`, as typed, or None.

    None when the question names the category itself: in "Beds & Headboards and
    Kids Beds", "Beds" is part of the name typed in full, not a word the table
    read (S13 on a71f1fa, 27/11: the line said you asked about "Beds").
    """
    spaced = re.sub(r"\s+and\s+", " & ", question)
    if re.search(rf"(?<!\w){_name(category)}(?!\w)", spaced, re.IGNORECASE):
        return None
    words = _WORD.findall(question.replace("’", "'"))
    for size in (3, 2, 1):
        for start in range(len(words) - size + 1):
            typed = " ".join(words[start : start + size])
            if same.get(normalize(typed)) == category:
                return typed
    return None


def label_line(
    categories: list[str],
    question: str,
    same: dict[str, str],
    groups: dict[str, list[str]],
    sizes: Mapping[str, int] | None = None,
) -> str:
    parts = []
    for name in categories:
        shown = f"{name} (catalog group: {', '.join(groups[name])})" if name in groups else name
        typed = asked_as(question, name, same)
        if typed is not None:
            shown += f' (you asked about "{typed}")'
        products = (sizes or {}).get(name)
        if products is not None and products <= SMALL_CATEGORY:
            shown += small_note(products)
        parts.append(shown)
    return ("Category: " if len(parts) == 1 else "Categories: ") + "; ".join(parts)


def _contains(longer: str, trap: str) -> bool:
    return longer != trap and re.search(rf"(?<!\w){re.escape(trap)}(?!\w)", longer) is not None


def fix_trap_names(
    text: str, categories: list[str], traps: list[str], catalog_names: list[str]
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """The body with trap names replaced; what was replaced; what could not be."""
    masked: list[str] = []

    def mask(name: str) -> str:
        masked.append(name)
        return _MASK.format(len(masked) - 1)

    longer = sorted(
        {n for n in [*catalog_names, *categories] for t in traps if _contains(n, t)},
        key=len,
        reverse=True,
    )
    for name in longer:
        text = re.sub(rf"(?<!\w){_name(name)}(?!\w)", lambda _m, n=name: mask(n), text)

    fixes: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for trap in sorted(traps, key=len, reverse=True):
        if trap in categories:
            continue  # the figures really are for that category
        owners = [c for c in categories if _contains(c, trap)]
        pattern = re.compile(rf"(?<![\w&])(?<!& ){_name(trap)}(?!\w)(?!\s*(?:&|and)\s)")

        def replace(_m: re.Match[str], trap: str = trap, owners: list[str] = owners) -> str:
            if len(owners) == 1:
                fixes.append({"name": trap, "to": owners[0], "comparison": len(categories) > 1})
                return mask(owners[0])
            unresolved.append(trap)
            return _m.group(0)

        text = pattern.sub(replace, text)

    text = _UNMASK.sub(lambda m: masked[int(m.group(1))], text)
    return text, fixes, unresolved


def name_categories(
    answer: str,
    citations: list[dict[str, Any]],
    question: str,
    *,
    same: dict[str, str],
    groups: dict[str, list[str]],
    traps: list[str],
    catalog_names: list[str],
    queries: Iterable[Mapping[str, Any]] = (),
    sizes: Mapping[str, int] | None = None,
    notes: Iterable[str] = (),
    going_into: Iterable[Mapping[str, Any]] = (),
) -> tuple[str, Naming]:
    """The answer as sent: the category and period lines, any notes, then the body with trap names fixed."""
    notes = list(notes)
    categories = answer_categories(citations)
    if not categories or not re.search(r"\d", answer):
        return ("\n".join(notes) + "\n\n" + answer if notes else answer), Naming()
    body, fixes, unresolved = fix_trap_names(answer, categories, traps, catalog_names)
    label = label_line(categories, question, same, groups, sizes)
    queries = list(queries)
    going_into = list(going_into)
    period = (
        going_into_period_line(queries, categories, question, going_into)
        if going_into
        else period_line(queries, categories)
    )
    small = [c for c in categories if (sizes or {}).get(c, SMALL_CATEGORY + 1) <= SMALL_CATEGORY]
    head = [label, *([period] if period else []), *notes]
    return "\n".join(head) + "\n\n" + body, Naming(label, fixes, unresolved, period, small)
