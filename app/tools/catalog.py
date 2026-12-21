"""The category allow-list: the model names a category, the catalog decides its level (D8).

"Sofas" is a level-3 category in WANDS and "Area Rugs" a level-2 one; the third
milestone question mixes them. The model only ever says a name. This module
maps it to (level, canonical name) from a list built out of dim_product by
`python -m ingest.category_list`, and nothing outside that list can reach SQL.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "data" / "categories.json"

# Words of a question, keeping "&" and apostrophes inside names ("Beds & Headboards",
# "Valentine's Day").
_WORD_RE = re.compile(r"[A-Za-z0-9&'\-]+")
# Catalog names that are also everyday or metric words ("sales", "the range"):
# a question names one of these only when it writes the name as the catalog does.
EXACT_ONLY = frozenset({"Sale", "Furniture Sale", "Ranges", "Closeout"})

# At or under this many products a category is "small": the category line warns,
# and a suggestion never leads with one (CM, 27/11 19:20-19:30; 342 of 635).
SMALL_CATEGORY = 20

# Words that name no product: how a question is asked, a measure or a period.
STEM_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "the",
        "of",
        "for",
        "with",
        "in",
        "on",
        "to",
        "by",
        "vs",
        "versus",
        "how",
        "what",
        "which",
        "who",
        "why",
        "is",
        "are",
        "was",
        "were",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "sales",
        "sale",
        "revenue",
        "margin",
        "margins",
        "gm",
        "units",
        "unit",
        "stock",
        "inventory",
        "supply",
        "days",
        "performance",
        "results",
        "result",
        "trend",
        "trends",
        "growth",
        "q1",
        "q2",
        "q3",
        "q4",
        "h1",
        "h2",
        "ytd",
        "yoy",
        "ly",
        "fy",
        "last",
        "year",
        "quarter",
        "month",
        "week",
        "total",
        "our",
        "my",
        "we",
        "us",
    ]
)

# WANDS fills missing levels with these. They name no category a person means.
PLACEHOLDERS = frozenset({"unspecified", "uncategorized"})


def normalize(name: str) -> str:
    """Case, spacing and a plural "s" do not change which category a name means."""
    folded = " ".join(name.split()).casefold()
    return folded[:-1] if len(folded) > 3 and folded.endswith("s") else folded


def _stem_words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return [w for w in words if w not in STEM_STOPWORDS and not w.isdigit()]


def _same_stem(a: str, b: str) -> bool:
    if len(a) < 4 or len(b) < 4:
        return normalize(a) == normalize(b)
    return a[:4] == b[:4]


@dataclass(frozen=True)
class Category:
    level: int
    name: str
    products: int


class CategoryCatalog:
    def __init__(self, categories: Iterable[Category]) -> None:
        self._by_key: dict[str, list[Category]] = {}
        for category in categories:
            if category.level not in (1, 2, 3):
                raise ValueError(f"level must be 1, 2 or 3: {category}")
            if not category.name or normalize(category.name) in {
                normalize(p) for p in PLACEHOLDERS
            }:
                continue
            self._by_key.setdefault(normalize(category.name), []).append(category)
        self._names = sorted({c.name for options in self._by_key.values() for c in options})

    def __len__(self) -> int:
        return sum(len(options) for options in self._by_key.values())

    @property
    def names(self) -> list[str]:
        """Every category name, as the catalog spells it."""
        return list(self._names)

    def resolve(self, name: str) -> Category | None:
        """The category a name means, or None.

        A name found at several levels means the one covering the most products
        ("Rugs" the department rather than a small sub-list of the same name);
        on a tie, the broader level.
        """
        options = self._by_key.get(normalize(name))
        if not options:
            return None
        return max(options, key=lambda c: (c.products, -c.level))

    def mentions(self, text: str) -> list[Category]:
        """The categories a question names, longest names first.

        Every run of up to as many words as the longest name is looked up the
        way `resolve` looks up a name, so "sofa", "Sofas" and "Area Rugs" are
        found, and "Dressers & Chests" as one name. Used to keep a question in
        scope when it names a category but no keyword (baseline of 20/11: 17
        golden questions such as "How did Desks do in Q3 2025?" were refused).
        """
        # Phones type a curly apostrophe; the catalog stores a straight one.
        text = text.replace("\u2019", "'")
        words = [w.strip("'-") for w in _WORD_RE.findall(text)]
        words = [w for w in words if w]
        longest = max((len(k.split()) for k in self._by_key), default=0)
        found: list[Category] = []
        for size in range(min(longest, len(words)), 0, -1):
            for start in range(len(words) - size + 1):
                typed = " ".join(words[start : start + size])
                category = self.resolve(typed)
                if category is not None and category.name in EXACT_ONLY and typed != category.name:
                    continue
                if category is not None and category not in found:
                    found.append(category)
        return found

    def suggest(self, name: str, n: int = 3) -> list[str]:
        """The closest catalog names, by shared stem, at most `n` (CM, 27/11 19:30-19:40).

        A suggestion shares a stem with a word of `name`: the first four letters
        after normalize(), or the whole word for words under four letters ("bed",
        "rug", "tv"). Metric, period and question words never count. Spelling
        alone suggested nonsense: difflib offered Chandeliers for "recliners" and
        Live Plants for "loveseats". A category of SMALL_CATEGORY products or
        fewer is never listed before a larger one; when there is none larger,
        it is still listed (CM 28/11).
        """
        wanted = _stem_words(name)
        found: dict[str, Category] = {}
        for candidate in self._names:
            words = _stem_words(candidate)
            if any(_same_stem(w, c) for w in wanted for c in words):
                category = self.resolve(candidate)
                if category is not None:
                    found.setdefault(category.name, category)
        folded = name.casefold()
        ranked = sorted(
            found.values(),
            key=lambda c: (
                c.products <= SMALL_CATEGORY,
                -difflib.SequenceMatcher(None, folded, c.name.casefold()).ratio(),
                -c.products,
                c.name,
            ),
        )
        # Small categories come after any larger one; with none larger they
        # are still listed (CM 28/11, loveseats): their counts say how small.
        return [c.name for c in ranked[:n]]

    @classmethod
    def load(cls, path: str | Path | None = None) -> CategoryCatalog:
        path = Path(path) if path else DEFAULT_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"no category list at {path}; build it from dim_product with "
                "`uv run --group ingest python -m ingest.category_list`"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(Category(c["level"], c["name"], c["products"]) for c in data["categories"])
