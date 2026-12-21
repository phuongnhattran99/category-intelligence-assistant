"""Checks code makes on the periods the planner chose (CM 28/11 15:57, A6).

The planner turns "Feb 2024" or "2025 vs 2024" into dates itself, and twice it
was wrong in ways the Period line showed but a reader had to catch:

  - P09 on 1437608: "Feb 2025 vs Feb 2024" planned February 2024 as 1-28
    February, a day of sales short - about 3-4% on a February comparison.
  - S09 on 1437608, 2 runs in 5: "Area rugs GM% 2025 vs 2024" planned as 2024
    against 2023, and once answered "I don't have any data for 2025".

So code (1) puts back 29 February when the question names February or a period
holding it and gives no day of its own; (2) checks that every year, quarter,
half or month the question names inside the data (2024-2025) is a period of the
plan, so the planner is asked once more and then the user; (3) cuts a sentence
saying a year of the data has no data. Turning named periods into dates in code
altogether is week 6.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from app.agent.plan import SalesQuery
from app.tools.query_sales import comparison_period

DATA_YEARS = (2024, 2025)

_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ]
    )
    for m in names
}
_MONTH_WORDS = "|".join(sorted(_MONTHS, key=len, reverse=True))

# -- 29 February -------------------------------------------------------------

# February, or a period holding it: Q1, H1, YTD or a named year (log 28/11 16:00).
_FEBRUARY_NAMED_RE = re.compile(
    r"\b(feb|february|q1|h1|ytd|year[-\s]to[-\s]date)\b|\b20\d{2}\b|\bFY\s*['’]?\s*\d{2}\b", re.I
)
# A day the user wrote: "Feb 1-28", "28 Feb", "2/28".
_DAY_GIVEN_RE = re.compile(
    r"\b(feb|february)\.?\s+\d{1,2}\b|\b\d{1,2}(st|nd|rd|th)?\s+(of\s+)?(feb|february)\b"
    r"|\b\d{1,2}/\d{1,2}\b",
    re.I,
)


def _leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def extend_leap_february(question: str, queries: list[SalesQuery]) -> tuple[list[SalesQuery], int]:
    """Queries ending 28 February of a leap year end on the 29th, when the question names February.

    Only for a range from the first of January or February, and only when the
    question names February or a period holding it and gives no day itself:
    "Feb 1-28, 2024" means the 28th (CM 28/11).
    """
    if not _FEBRUARY_NAMED_RE.search(question) or _DAY_GIVEN_RE.search(question):
        return queries, 0
    out, extended = [], 0
    for q in queries:
        end = q.period_end
        if (
            end.month == 2
            and end.day == 28
            and _leap(end.year)
            and q.period_start.day == 1
            and q.period_start.month in (1, 2)
            and q.period_start.year == end.year
        ):
            q = q.model_copy(update={"period_end": date(end.year, 2, 29)})
            extended += 1
        out.append(q)
    return out, extended


# -- named periods must be planned -------------------------------------------


@dataclass(frozen=True)
class Named:
    label: str
    start: date
    end: date
    whole_year: bool = False


def _month_end(year: int, month: int) -> date:
    first_next = date(year + month // 12, month % 12 + 1, 1)
    return first_next - timedelta(days=1)


_QUARTER_RE = re.compile(r"\bQ([1-4])\s*['’]?\s*(20\d{2}|\d{2})\b", re.I)
_HALF_RE = re.compile(r"\bH([12])\s*['’]?\s*(20\d{2}|\d{2})\b", re.I)
_MONTH_RE = re.compile(rf"\b({_MONTH_WORDS})\.?\s+(20\d{{2}})\b", re.I)
_YEAR_RE = re.compile(r"\b(?:FY\s*['’]?\s*)?(20\d{2})\b|\bFY\s*['’]?\s*(\d{2})\b", re.I)


def _year(text: str) -> int:
    y = int(text)
    return y + 2000 if y < 100 else y


# A season or holiday makes the period one the data has no kind for ("going
# into the 2024 holidays", S36): the period is asked for even with a year.
_SEASON_WORDS_RE = re.compile(
    r"\b(holidays?|seasons?|seasonal|christmas|thanksgiving|black\s+friday|cyber\s+monday"
    r"|back[- ]to[- ]school|summer|winter)\b",
    re.I,
)


def names_a_valid_period(question: str) -> bool:
    """A year, quarter, half or month inside the data, and no season or holiday."""
    return bool(named_periods(question)) and not _SEASON_WORDS_RE.search(question)


def named_periods(question: str) -> list[Named]:
    """The years, quarters, halves and months the question names inside the data."""
    found: list[Named] = []
    for named, _ in _every_named(question):
        if named.start.year in DATA_YEARS and named not in found:
            found.append(named)
    return found


def _every_named(question: str) -> list[tuple[Named, tuple[int, int]]]:
    """Every year, quarter, half and month the question names, with where it names it."""
    found: list[tuple[Named, tuple[int, int]]] = []
    for m in _QUARTER_RE.finditer(question):
        y, q = _year(m.group(2)), int(m.group(1))
        start = date(y, 3 * q - 2, 1)
        found.append((Named(f"Q{q} {y}", start, _month_end(y, 3 * q)), m.span()))
    for m in _HALF_RE.finditer(question):
        y, h = _year(m.group(2)), int(m.group(1))
        found.append((Named(f"H{h} {y}", date(y, 6 * h - 5, 1), _month_end(y, 6 * h)), m.span()))
    for m in _MONTH_RE.finditer(question):
        y, mo = int(m.group(2)), _MONTHS[m.group(1).lower().rstrip(".")]
        first = date(y, mo, 1)
        found.append((Named(f"{m.group(1).title()} {y}", first, _month_end(y, mo)), m.span()))
    taken = [span for _, span in found]
    for m in _YEAR_RE.finditer(question):
        if any(a <= m.start() < b for a, b in taken):
            continue
        y = _year(m.group(1) or m.group(2))
        found.append((Named(str(y), date(y, 1, 1), date(y, 12, 31), whole_year=True), m.span()))
    return found


def _windows(queries: list[SalesQuery]) -> list[tuple[date, date]]:
    out = []
    for q in queries:
        out.append((q.period_start, q.period_end))
        other = comparison_period(q.period_start, q.period_end, q.compare_to)
        if other is not None:
            out.append(other)
    return out


# "Dec 2024 to Feb 2025", "from 2024 through 2025", "Q3-Q4 2025": one window
# runs across the named periods, so it only has to reach into each of them.
_RANGE_RE = re.compile(
    r"\b(?:to|through|thru|until|till|since)\b|\bbetween\b.+\band\b|\w\s*[-–—]\s*\w", re.I
)


def missing_periods(question: str, queries: list[SalesQuery]) -> list[str]:
    """Named periods no window of the plan falls in. A year needs a window within that year.

    "2025 vs 2024" planned as one window over both years is missing both. When
    the question gives a range, a window reaching into the period is enough.
    """
    windows = _windows(queries)
    ranged = _RANGE_RE.search(question) is not None
    missing = []
    for named in named_periods(question):
        if any(named.start <= s and e <= named.end for s, e in windows):
            continue
        if ranged and any(s <= named.end and named.start <= e for s, e in windows):
            continue
        missing.append(named.label)
    return missing


# -- a follow-up the planner could not plan ----------------------------------
#
# "Is that better than 2024?" after "What was GMROI for Sofas in 2025?": the
# previous turn's queries are run again when the follow-up asks for nothing
# they do not cover. A period counts as covered when it is one of their
# periods or one they were compared with; any other word of time does not.

_OTHER_TIME_RE = re.compile(
    rf"\b(?:Q[1-4]|H[12]|FY|(?:19|20)\d{{2}}|{_MONTH_WORDS}|ly|yoy|ytd|qtd|mtd|today"
    r"|yesterday|recent\w*|since|holidays?|seasons?|seasonal|weeks?|weekly|months?"
    r"|monthly|quarters?|quarterly|years?|yearly|annual\w*)\b",
    re.I,
)


def asks_nothing_new(question: str, queries: list[SalesQuery]) -> bool:
    """No period beyond the queries' periods and those compared, and no figure they do not return."""
    if not queries:
        return False
    windows = _windows(queries)
    rest = question
    for named, (a, b) in _every_named(question):
        if not any(named.start <= s and e <= named.end for s, e in windows):
            return False
        rest = rest[:a] + " " * (b - a) + rest[b:]
    if _OTHER_TIME_RE.search(rest):
        return False
    analyses = {q.analysis for q in queries}
    return not any(r.search(question) for k, r in _METRIC_RES.items() if k not in analyses)


def names_no_time(question: str) -> bool:
    """No year, quarter, half or month, and no other word of time."""
    return not _every_named(question) and not _OTHER_TIME_RE.search(question)


def previous_periods(queries: list[SalesQuery]) -> list[str]:
    """The queries' periods as a reader names them, each with the period it was compared with."""
    out: list[str] = []
    for q in queries:
        label = period_name(q.period_start, q.period_end)
        other = comparison_period(q.period_start, q.period_end, q.compare_to)
        if other is not None:
            label = f"{label} against {period_name(*other)}"
        if label not in out:
            out.append(label)
    return out


# -- "no data for 2025" ------------------------------------------------------

_NO_DATA_FOR_YEAR_RE = re.compile(
    r"(?=.*\b(?:2024|2025)\b)(?=.*(?:\bno\s+(?:comparative\s+)?(?:data|figures?|results?)\b"
    r"|\b(?:do|does)(?:n['’]t| not) have (?:any )?(?:data|figures?)\b"
    r"|\bnot (?:available|provided)\b|\bisn['’]t (?:available|provided)\b"
    r"|\bunavailable\b))",
    re.I | re.S,
)


def says_year_has_no_data(sentence: str) -> bool:
    """A sentence saying 2024 or 2025 has no data: the data covers both (CM 28/11)."""
    return _NO_DATA_FOR_YEAR_RE.match(sentence) is not None


# -- a point in time, and windows too short for stock (A9 (5)) ----------------
#
# GR-11 on 1dea87d, 3 runs of 3: "Did Sofas exit 2025 with lower days of supply
# than they had at the end of 2024?" was planned as 31 December alone. No weekly
# snapshot falls on that day, so days of supply was empty and the answer said
# there was no data (decisions log 01/12 19:33; CM 30/11 12:14 item 5).

PERIOD_METRICS = ("inventory_health", "gmroi")
# Snapshots are weekly: a shorter window can hold none.
SHORT_WINDOW_DAYS = 7
POINT_IN_TIME_RE = re.compile(
    r"\b(at\s+the\s+end\s+of|end\s+of|end-of|exit(ed|ing|s)?|close\s+of|closing"
    r"|year[- ]?end|as\s+of|as\s+at)\b",
    re.I,
)


_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip


def period_name(start: date, end: date) -> str:
    """A window as a reader names it: 2025, Q3 2025, H1 2025, March 2025, or its dates."""
    if start.day == 1 and end == _month_end(end.year, end.month) and start.year == end.year:
        months = end.month - start.month + 1
        if months == 12:
            return str(end.year)
        if months == 6 and start.month in (1, 7):
            return f"H{1 if start.month == 1 else 2} {end.year}"
        if months == 3 and start.month in (1, 4, 7, 10):
            return f"Q{(start.month - 1) // 3 + 1} {end.year}"
        if months == 1:
            return f"{_MONTH_NAMES[end.month - 1]} {end.year}"
    return f"{start.day} {start:%b %Y}\u2013{end.day} {end:%b %Y}"


def widen_points(question: str, queries: list[SalesQuery]) -> tuple[list[SalesQuery], int]:
    """A stock figure at a point is the figure for the named period it closes.

    "end of 2025" is 2025: days of supply from the period's last snapshot over
    the period's average daily sales. Only for inventory and GMROI, only when
    the question names the period, and only for a window inside it that is
    shorter than it.
    """
    if not POINT_IN_TIME_RE.search(question):
        return queries, 0
    named = named_periods(question)
    out, widened = [], 0
    for q in queries:
        if q.analysis in PERIOD_METRICS:
            closing = [
                n
                for n in named
                if n.start <= q.period_start
                and q.period_end <= n.end
                and (q.period_start, q.period_end) != (n.start, n.end)
            ]
            if closing:
                n = min(closing, key=lambda n: n.end - n.start)
                q = q.model_copy(update={"period_start": n.start, "period_end": n.end})
                widened += 1
        out.append(q)
    return out, widened


def short_windows(queries: list[SalesQuery]) -> int:
    """Windows of inventory or GMROI queries, current or compared, shorter than a week."""
    count = 0
    for q in queries:
        if q.analysis not in PERIOD_METRICS:
            continue
        other = comparison_period(q.period_start, q.period_end, q.compare_to)
        for start, end in [(q.period_start, q.period_end), *([other] if other else [])]:
            if (end - start).days + 1 < SHORT_WINDOW_DAYS:
                count += 1
    return count


def _inside_data(window: list[str] | None) -> bool:
    if not window:
        return False
    start, end = (date.fromisoformat(d) for d in window)
    return start.year in DATA_YEARS and end.year in DATA_YEARS


def empty_windows(outcomes: list[tuple[dict, dict]]) -> list[tuple[int, str, date, date]]:
    """Each stock window inside the data whose every figure is empty: (result index, kind, start, end).

    `outcomes` pairs each result with its source, which holds the windows as
    dates. Revenue of 0 is a figure, so a summary is never empty here.
    """
    found: list[tuple[int, str, date, date]] = []
    for index, (data, source) in enumerate(outcomes):
        if data.get("analysis") not in PERIOD_METRICS or data.get("error"):
            continue
        keys = (
            ("gmroi",)
            if data.get("analysis") == "gmroi"
            else (
                "best_sellers_out_of_stock_pct",
                "other_products_out_of_stock_pct",
                "days_of_supply",
            )
        )
        for window, dates in (("current", "period"), ("comparison", "comparison_period")):
            figures = data.get(window)
            if (
                figures
                and _inside_data(source.get(dates))
                and all(figures.get(k) is None for k in keys)
            ):
                start, end = (date.fromisoformat(d) for d in source[dates])
                found.append((index, str(data.get("analysis")), start, end))
    return found


def empty_in_scope(outcomes: list[tuple[dict, dict]]) -> bool:
    return bool(empty_windows(outcomes))


# -- "going into" a period of the data ---------------------------------------
#
# "Days of supply going into Q4 2025" is the position on entering Q4: the end
# of Q3 2025, not the end of Q4. A period after one of these phrases, with a
# year of the data, is read as the period just before it, of the same kind.
# Without a year, or with a year after the data, the phrase asks about the
# future and is refused (graph.py).

GOING_INTO_PHRASE = r"(?:going|heading|coming)\s+into|enter(?:ing|s)?"
_ARTICLE = r"(?:the\s+|this\s+|our\s+)?"
_PERIOD_WITH_YEAR = (
    r"(?:Q[1-4]\s*['’]?\s*(?:20\d{2}|\d{2})|H[12]\s*['’]?\s*(?:20\d{2}|\d{2})"
    rf"|(?:{_MONTH_WORDS})\.?\s+20\d{{2}}|(?:FY\s*['’]?\s*)?20\d{{2}}|FY\s*['’]?\s*\d{{2}})"
)
# A year followed by one of these is a season, not a period the data names.
_NOT_A_PERIOD = (
    r"\s+(?:holiday|holidays|holiday season|season|peak|sale|sales event|christmas"
    r"|black friday|cyber|back[- ]to[- ]school|spring|summer|fall|autumn|winter)\b"
)
_COMPARED = (
    r"\s*(?:vs\.?|versus|against|compared\s+(?:to|with))\s+"
    rf"(?:(?:{GOING_INTO_PHRASE})\s+)?{_ARTICLE}"
)
_GOING_INTO_UNIT_RE = re.compile(
    rf"\b(?:{GOING_INTO_PHRASE})\s+{_ARTICLE}(?P<x>{_PERIOD_WITH_YEAR})\b(?!{_NOT_A_PERIOD})"
    rf"(?:{_COMPARED}(?P<c>{_PERIOD_WITH_YEAR})\b(?!{_NOT_A_PERIOD}))?",
    re.I,
)
_DATA_YEAR_AHEAD_RE = re.compile(
    rf"\b(?:{GOING_INTO_PHRASE})\b[^?.!]{{0,30}}\b(?:fy\s?)?['’]?(?:20)?2[45]\b", re.I
)

METRIC_WORDS = {
    "inventory_health": r"days\s+of\s+supply|dos|out[- ]of[- ]stock|oos|in[- ]stock|stock|inventory"
    r"|availability",
    "gmroi": r"gmroi",
    "category_summary": r"net\s+revenue|revenue|sales|units(?:\s+sold)?|sold|gross\s+margin|margin"
    r"|gm\s?%|gm|gross\s+profit|orders|aov|average\s+order\s+value|price",
}
_METRIC_RES = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in METRIC_WORDS.items()}
_DEFAULT_LABEL = {"category_summary": "sales", "inventory_health": "inventory", "gmroi": "GMROI"}
_CLAUSE_BREAK_RE = re.compile(r"[,;?]|\band\b|\bbut\b|\bwhile\b", re.I)


@dataclass(frozen=True)
class GoingInto:
    """One "going into X" in a question: X, the period read instead, and any explicit comparison."""

    named: str
    start: date
    end: date
    named_start: date
    named_end: date
    compared_named: str = ""
    compared_start: date | None = None
    compared_end: date | None = None
    analyses: tuple[str, ...] = ()
    span: tuple[int, int] = (0, 0)


def _named(text: str) -> Named | None:
    found = _all_named(text)
    return found[0] if found else None


def _all_named(text: str) -> list[Named]:
    """Like named_periods, without the limit to the years of the data."""
    out: list[Named] = []
    for m in _QUARTER_RE.finditer(text):
        y, q = _year(m.group(2)), int(m.group(1))
        out.append(Named(f"Q{q} {y}", date(y, 3 * q - 2, 1), _month_end(y, 3 * q)))
    for m in _HALF_RE.finditer(text):
        y, h = _year(m.group(2)), int(m.group(1))
        out.append(Named(f"H{h} {y}", date(y, 6 * h - 5, 1), _month_end(y, 6 * h)))
    for m in _MONTH_RE.finditer(text):
        y, mo = int(m.group(2)), _MONTHS[m.group(1).lower().rstrip(".")]
        first = date(y, mo, 1)
        out.append(Named(period_name(first, _month_end(y, mo)), first, _month_end(y, mo)))
    if not out:
        for m in _YEAR_RE.finditer(text):
            y = _year(m.group(1) or m.group(2))
            out.append(Named(str(y), date(y, 1, 1), date(y, 12, 31), whole_year=True))
    return out


def _before(n: Named) -> tuple[date, date]:
    other = comparison_period(n.start, n.end, "previous_period")
    assert other is not None
    return other


def _clause_analyses(question: str, at: int) -> tuple[str, ...]:
    """The kinds of figure named in the clause just before a "going into"."""
    head = question[:at]
    breaks = list(_CLAUSE_BREAK_RE.finditer(head))
    clause = head[breaks[-1].end() :] if breaks else head
    return tuple(k for k, r in _METRIC_RES.items() if r.search(clause))


def going_into(question: str) -> list[GoingInto] | None:
    """Each "going into X" with X in the data, or None when one cannot be read.

    None: a year of the data follows the phrase but no period of a known kind
    does ("the 2024 holidays"), or the period before X is outside the data
    ("going into Q1 2024"). The caller asks for the period then.
    """
    units: list[GoingInto] = []
    taken: list[tuple[int, int]] = []
    for m in _GOING_INTO_UNIT_RE.finditer(question):
        x = _named(m.group("x"))
        if x is None or x.start.year not in DATA_YEARS:
            continue
        start, end = _before(x)
        if start.year not in DATA_YEARS:
            return None
        c_named, c_start, c_end = "", None, None
        if m.group("c"):
            c = _named(m.group("c"))
            if c is None:
                return None
            c_start, c_end = _before(c)
            if c_start.year not in DATA_YEARS:
                return None
            c_named = c.label
        units.append(
            GoingInto(
                x.label,
                start,
                end,
                x.start,
                x.end,
                c_named,
                c_start,
                c_end,
                _clause_analyses(question, m.start()),
                m.span(),
            )
        )
        taken.append(m.span())
    for m in _DATA_YEAR_AHEAD_RE.finditer(question):
        if not any(a <= m.start() < b for a, b in taken):
            return None
    return units


def without_going_into(question: str, units: list[GoingInto]) -> str:
    """The question with each "going into X" blanked, for the check on named periods."""
    out = question
    for u in units:
        a, b = u.span
        out = out[:a] + " " * (b - a) + out[b:]
    return out


def shift_going_into(
    question: str, units: list[GoingInto], queries: list[SalesQuery]
) -> list[SalesQuery] | None:
    """The queries with each going-into window moved to the period before, or None.

    With no other period named, every query is moved. With another one named
    too, only the queries for the figure named just before the phrase are
    moved; None when that figure cannot be told.
    """
    if not units:
        return queries
    mixed = len(units) > 1 or bool(_all_named(without_going_into(question, units)))
    out: list[SalesQuery] = []
    moved = 0
    for q in queries:
        window = (q.period_start, q.period_end)
        unit = next(
            (
                u
                for u in units
                if window == (u.named_start, u.named_end)
                and (not mixed or q.analysis in u.analyses)
            ),
            None,
        )
        if unit is None:
            unit = next((u for u in units if q.analysis in u.analyses), None) if mixed else units[0]
        if unit is not None:
            update: dict = {"period_start": unit.start, "period_end": unit.end}
            if unit.compared_start is not None:
                compared = (unit.compared_start, unit.compared_end)
                kinds = ("same_period_last_year", "previous_period")
                kind = next(
                    (k for k in kinds if comparison_period(unit.start, unit.end, k) == compared),
                    None,
                )
                if kind is None:
                    return None
                update["compare_to"] = kind
            q = q.model_copy(update=update)
            moved += 1
        if q not in out:
            out.append(q)
    return out if moved else None


def metric_label(question: str, analysis: str) -> str:
    m = _METRIC_RES[analysis].search(question) if analysis in _METRIC_RES else None
    return m.group(0).lower() if m else _DEFAULT_LABEL.get(analysis, analysis)


# -- one kind of comparison in a turn -----------------------------------------
#
# Every figure of a turn is compared the same way. The way the question names
# (last year, the quarter before, or the period itself) is used for all of
# them; none named, stock and GMROI figures are compared with the same period
# last year, and a comparison with the period before that nobody asked for
# becomes the same period last year: Q4 against Q3 reads the season, not the
# business.

STOCK_ANALYSES = frozenset({"inventory_health", "gmroi"})
# "Last year", "LY" or "last quarter" alone can name the period itself ("last
# quarter's Sofas revenue", "Sofas revenue Q4 LY"); after vs, than, over, from,
# with or to it names a comparison. YoY, a year earlier and the same period last
# year always do.
_AGAINST = r"\b(?:vs\.?|v\.?|versus|than|against|over|from|with|to)\s+(?:the\s+)?"
_LAST_YEAR_RE = re.compile(
    r"\byoy\b|\by/y\b|year[- ]over[- ]year|\ba year (ago|earlier|before)\b"
    r"|\bsame (period|quarter|month|time) (last|a|the previous|the prior) year\b"
    rf"|{_AGAINST}(ly|(last|prior|previous) year)\b",
    re.I,
)
_PERIOD_BEFORE_RE = re.compile(
    r"\bqoq\b|\bq/q\b|quarter[- ]over[- ]quarter|\bsequential(ly)?\b|month[- ]over[- ]month"
    rf"|\bmom\b|{_AGAINST}(previous|prior|last) (quarter|month|period)\b",
    re.I,
)
# "Q4 LY" is the fourth quarter of the year before.
_LAST_YEAR_QUARTER_RE = re.compile(r"\b(?:Q([1-4])|H([12]))\s+LY\b", re.I)
_BARE_QUARTER_RE = re.compile(
    r"\b(?:Q([1-4])|H([12]))\b(?!\s*['’]?\s*(?:20)?\d{2}\b)(?!\s+LY\b)", re.I
)


def _named_with_bare(question: str, year: int) -> list[Named]:
    """The periods a question names; "Q2" with no year takes the year of the turn."""
    found = _all_named(question)
    for m in _BARE_QUARTER_RE.finditer(question):
        found += _all_named(f"Q{m.group(1)} {year}" if m.group(1) else f"H{m.group(2)} {year}")
    for m in _LAST_YEAR_QUARTER_RE.finditer(question):
        before = year - 1
        found += _all_named(f"Q{m.group(1)} {before}" if m.group(1) else f"H{m.group(2)} {before}")
    out: list[Named] = []
    for n in found:
        if all((n.start, n.end) != (o.start, o.end) for o in out):
            out.append(n)
    return out


def stated_comparisons(question: str, year: int) -> tuple[set[str], list[Named]]:
    """The kinds of comparison a question names, "other" for a period that is neither."""
    kinds: set[str] = set()
    if _LAST_YEAR_RE.search(question):
        kinds.add("same_period_last_year")
    if _PERIOD_BEFORE_RE.search(question):
        kinds.add("previous_period")
    named = sorted(_named_with_bare(question, year), key=lambda n: n.end)
    if len(named) >= 2:
        main = named[-1]
        for other in named[:-1]:
            window = (other.start, other.end)
            if window == comparison_period(main.start, main.end, "same_period_last_year"):
                kinds.add("same_period_last_year")
            elif window == comparison_period(main.start, main.end, "previous_period"):
                kinds.add("previous_period")
            else:
                kinds.add("other")
    return kinds, named


def _last_year_in_data(q: SalesQuery) -> bool:
    window = comparison_period(q.period_start, q.period_end, "same_period_last_year")
    return bool(window) and all(d.year in DATA_YEARS for d in window)


# A question about a rise or a fall: it is about a change, so a figure the
# planner left without a comparison is compared with the same period a year
# before ("Why did Sofas revenue fall in Q4 2025?").
_CHANGE_WORDS_RE = re.compile(
    r"\b(?:fall(?:s|en|ing)?|fell|drop(?:s|ped|ping)?|declin(?:e|es|ed|ing)"
    r"|grow(?:s|n|ing|th)?|grew|ris(?:e|es|en|ing)|rose"
    r"|increas(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)"
    r"|(?<!break )(?<!broken )(?<!broke )down|up(?! to\b)"
    r"|why|a factor|driv(?:e|es|en|ing)|drove)\b",
    re.I,
)


def asks_about_a_change(question: str) -> bool:
    return _CHANGE_WORDS_RE.search(question) is not None


def unify_comparison(
    question: str, queries: list[SalesQuery], carried: list[SalesQuery] = ()
) -> tuple[list[SalesQuery], int]:
    """The queries with one kind of comparison, and how many were changed."""
    if not queries:
        return queries, 0
    year = max(q.period_end for q in queries).year
    kinds, named = stated_comparisons(question, year)
    if not kinds:
        earlier = {q.compare_to for q in carried if q.compare_to != "none"}
        kinds = earlier if len(earlier) == 1 else set()
    windows = {(q.period_start, q.period_end) for q in queries}
    if len(windows) >= 2 and windows <= {(n.start, n.end) for n in named}:
        return queries, 0  # each period the question names is its own query
    if "other" in kinds or len(kinds) > 1:
        return queries, 0
    out: list[SalesQuery] = []
    changed = 0
    # A question about a change: only the queries for the periods it names, or
    # every query when it names none.
    about_a_change = asks_about_a_change(question)
    asked = {(n.start, n.end) for n in named}
    for q in queries:
        compare = q.compare_to
        if kinds:
            compare = next(iter(kinds))
        else:
            if compare == "previous_period":
                compare = "same_period_last_year"
            if q.analysis in STOCK_ANALYSES and compare == "none":
                compare = "same_period_last_year"
            if (
                compare == "none"
                and about_a_change
                and (not asked or (q.period_start, q.period_end) in asked)
            ):
                compare = "same_period_last_year"
        if compare == "same_period_last_year" and not _last_year_in_data(q):
            compare = "none"
        if compare != q.compare_to:
            q = q.model_copy(update={"compare_to": compare})
            changed += 1
        out.append(q)
    return out, changed


# -- a figure a fixed line covers ---------------------------------------------

_DAYS_OF_SUPPLY_RE = re.compile(
    r"\bdays?[- ]of[- ]supply\b|\bDOS\b|\bweeks?[- ]of[- ]supply\b", re.I
)


class CoveredFigure:
    """A pattern-like object: a sentence on days of supply for a window a fixed line covers.

    Such a sentence names the window, or no period at all. One that names
    another period is about that period and stays.
    """

    def __init__(self, windows: list[tuple[date, date]]):
        self.windows = {(s, e) for s, e in windows}

    def search(self, text: str) -> bool | None:
        if not _DAYS_OF_SUPPLY_RE.search(text):
            return None
        named = {(n.start, n.end) for n in _all_named(text)}
        if not named or named & self.windows:
            return True
        return None


# -- windows outside the data ----------------------------------------------------
#
# The sales data covers January 2024 to December 2025. A window outside it is
# never queried: its sums would read as 0, and a change against them as the
# whole figure. A period the question names outside the data gets a fixed
# reply; a comparison window the plan reaches outside it is dropped, and so is
# a query whose own period lies outside it.

DATA_START = date(2024, 1, 1)
DATA_END = date(2025, 12, 31)


def outside_data(start: date, end: date) -> bool:
    return start < DATA_START or end > DATA_END


def named_outside(question: str) -> list[Named]:
    """The years, quarters, halves and months the question names outside the data."""
    found: list[Named] = []
    for named, _ in _every_named(question):
        if outside_data(named.start, named.end) and named.label not in {n.label for n in found}:
            found.append(named)
    return found


def named_inside(question: str) -> list[Named]:
    return [n for n in named_periods(question) if not outside_data(n.start, n.end)]


def ask_instead(named: Named) -> str:
    """The same kind of period in both years of the data: "2025 vs 2024", "Q1 2025 vs Q1 2024"."""
    year = str(named.start.year)
    return f"{named.label.replace(year, '2025')} vs {named.label.replace(year, '2024')}"


def asked_metric(question: str) -> str:
    """The figure the question names, as it names it ("revenue"), or ""."""
    found = [m for r in _METRIC_RES.values() for m in [r.search(question)] if m]
    if not found:
        return ""
    word = min(found, key=lambda m: m.start()).group(0)
    return word if word.isupper() else word.lower()


def within_data(queries: list[SalesQuery]) -> tuple[list[SalesQuery], int, list[SalesQuery]]:
    """The queries inside the data, how many comparisons were dropped, and those outside it.

    A comparison window outside the data is dropped and the query compares with
    nothing; a query whose own period is outside the data is returned apart.
    """
    kept: list[SalesQuery] = []
    outside: list[SalesQuery] = []
    dropped = 0
    for q in queries:
        if outside_data(q.period_start, q.period_end):
            outside.append(q)
            continue
        other = comparison_period(q.period_start, q.period_end, q.compare_to)
        if other is not None and outside_data(*other):
            q = q.model_copy(update={"compare_to": "none"})
            dropped += 1
        kept.append(q)
    if dropped:
        kept = _against_the_year_before(kept)
    return kept, dropped, outside


def _against_the_year_before(queries: list[SalesQuery]) -> list[SalesQuery]:
    """Two queries for a period and the same period a year before become one compared with it.

    "2025 vs 2024" planned as 2024 against 2023 and 2025 alone: once the 2023
    comparison is dropped, 2025 is compared with 2024 in one query, so the
    change comes from the data and the Period line reads 2025 vs 2024.
    """
    out = list(queries)
    for later in queries:
        if later.compare_to != "none":
            continue
        before = comparison_period(later.period_start, later.period_end, "same_period_last_year")
        earlier = next(
            (
                q
                for q in out
                if q is not later
                and q.compare_to == "none"
                and (q.period_start, q.period_end) == before
                and q.analysis == later.analysis
                and q.categories == later.categories
            ),
            None,
        )
        if earlier is not None and later in out:
            out.remove(earlier)
            out[out.index(later)] = later.model_copy(update={"compare_to": "same_period_last_year"})
    return out


# -- figures by quarter, month or half -----------------------------------------
#
# GR2-15 ("Show the trend in Sofas revenue by quarter in 2025") was planned as
# one query for the year, and the answer said there were no quarterly figures;
# A18 ("each quarter of 2025") was planned as Q2 and Q4 alone. Code makes one
# query for each part of the period the question names. An average ("average
# monthly revenue") is one figure, not twelve, and is left to the planner.

_SPLIT_UNIT_RE = re.compile(
    r"\b(?:by|per|each|every)\s+(?P<a>quarter|month|half|halve)s?\b"
    r"|\b(?P<b>quarter|month)ly\b"
    r"|\b(?P<c>quarter|month|half)[- ]by[- ](?:quarter|month|half)\b",
    re.I,
)
_AVERAGE_RE = re.compile(r"\b(?:average|avg|mean|typical)\b", re.I)
_UNIT_MONTHS = {"month": 1, "quarter": 3, "half": 6}
# One year by month. More parts: the question is asked for one year at a time.
MAX_SPLIT_PARTS = 12
# Athena queries one turn may start side by side once a period is split. One
# per category and query; two for stock (its out-of-stock and days-of-supply
# templates). A comparison period is read by the same query.
MAX_SPLIT_ATHENA_QUERIES = 24


def athena_queries(queries: list[SalesQuery]) -> int:
    """How many Athena queries the tool starts for these queries."""
    return sum(len(q.categories) * (2 if q.analysis == "inventory_health" else 1) for q in queries)


def split_unit(question: str) -> str | None:
    """ "quarter", "month" or "half" when the question asks for figures by each one."""
    if _AVERAGE_RE.search(question):
        return None
    m = _SPLIT_UNIT_RE.search(question)
    if m is None:
        return None
    unit = (m.group("a") or m.group("b") or m.group("c")).lower()
    return "half" if unit.startswith("half") else unit


def without_split_words(question: str) -> str:
    return _SPLIT_UNIT_RE.sub(" ", question)


def split_parts(start: date, end: date, unit: str) -> list[tuple[date, date]]:
    """The calendar quarters, months or halves of a window, cut to the window."""
    months = _UNIT_MONTHS[unit]
    parts: list[tuple[date, date]] = []
    day = start
    while day <= end:
        first = (day.month - 1) // months * months + 1
        last = _month_end(day.year, first + months - 1)
        parts.append((max(date(day.year, first, 1), start), min(last, end)))
        day = last + timedelta(days=1)
    return parts


# A range of months or quarters: "from March to June 2025", "Mar-Jun 2025",
# "between Q1 and Q3 2025", "November to February 2025". "and" makes a range
# only after "between": "March and June 2025" names two months. The first end
# takes the year of the second when it names none, the year before when its
# month comes later in the year.
_RANGE_SEP = r"\s*(?P<sep>to|through|thru|until|till|and|-|\u2013|\u2014)\s*"
_MONTH_RANGE_RE = re.compile(
    rf"\b(?:(?P<between>between)\s+)?(?:from\s+)?(?P<m1>{_MONTH_WORDS})\.?(?:\s+(?P<y1>20\d{{2}}))?"
    rf"{_RANGE_SEP}(?P<m2>{_MONTH_WORDS})\.?\s+(?P<y2>20\d{{2}})\b",
    re.I,
)
_QUARTER_RANGE_RE = re.compile(
    r"\b(?:(?P<between>between)\s+)?(?:from\s+)?Q(?P<q1>[1-4])(?:\s+(?P<y1>20\d{2}))?"
    + _RANGE_SEP
    + r"Q(?P<q2>[1-4])\s+(?P<y2>20\d{2})\b",
    re.I,
)


def named_ranges(question: str) -> list[tuple[date, date]]:
    """The ranges of months or quarters the question names inside the data, in order."""
    found: list[tuple[date, date]] = []
    for pattern, kind in ((_MONTH_RANGE_RE, "month"), (_QUARTER_RANGE_RE, "quarter")):
        for m in pattern.finditer(question):
            if m.group("sep").lower() == "and" and not m.group("between"):
                continue
            if kind == "month":
                first, last = _MONTHS[m.group("m1").lower()], _MONTHS[m.group("m2").lower()]
            else:
                first, last = 3 * int(m.group("q1")) - 2, 3 * int(m.group("q2"))
            y2 = int(m.group("y2"))
            y1 = int(m.group("y1")) if m.group("y1") else (y2 if first <= last else y2 - 1)
            start, end = date(y1, first, 1), _month_end(y2, last)
            if start <= end and y1 in DATA_YEARS and y2 in DATA_YEARS:
                found.append((start, end))
    return sorted(set(found))


def split_range_hint(unit: str, category: str = "Sofas") -> str:
    """What to ask instead, when a split was asked for and the plan could not be split.

    Never what the question lacked: it is shown when the question named the
    year and the range too (CM, F9). Each form is one the assistant splits.
    """
    if unit == "month":
        return (
            "I could not break this down by month. Try this form: "
            f"{category} revenue by month from March to June 2025."
        )
    if unit == "quarter":
        return (
            "I could not break this down by quarter. Try this form: "
            f"{category} revenue by quarter from Q1 to Q3 2025."
        )
    return (
        "I could not break this down by half-year. Try this form: "
        f"{category} revenue for H1 2025 and H2 2025."
    )


def unsplit(queries: list[SalesQuery], unit: str) -> bool:
    """A query whose window holds more than one quarter, month or half."""
    return any(len(split_parts(q.period_start, q.period_end, unit)) > 1 for q in queries)


def split_queries(
    question: str, queries: list[SalesQuery], unit: str
) -> tuple[list[SalesQuery], int]:
    """One query per part of each period the question names, and how many parts.

    The periods are the ones the question names inside the data, or the
    queries' own when it names none (a follow-up: "and by month?"). Each
    analysis and set of categories the plan asked for gets every part, with no
    comparison: the comparison rules applied after this one decide it. No
    period with more than one part: the queries unchanged and 0.
    """
    ranges = named_ranges(question)
    spans = list(ranges) + [
        (n.start, n.end)
        for n in named_periods(question)
        if not any(start <= n.start and n.end <= end for start, end in ranges)
    ]
    if not spans:
        spans = sorted({(q.period_start, q.period_end) for q in queries})
    parts: list[tuple[date, date]] = []
    for start, end in spans:
        for part in split_parts(start, end, unit):
            if part not in parts:
                parts.append(part)
    if len(parts) <= len(spans):
        return queries, 0
    groups: list[tuple[str, tuple[str, ...]]] = []
    for q in queries:
        group = (q.analysis, tuple(q.categories))
        if group not in groups:
            groups.append(group)
    out = [
        SalesQuery(
            analysis=analysis,
            categories=list(categories),
            period_start=start,
            period_end=end,
            compare_to="none",
        )
        for analysis, categories in groups
        for start, end in parts
    ]
    return out, len(parts)
