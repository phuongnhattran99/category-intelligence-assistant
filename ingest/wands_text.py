"""Build one retrieval text per WANDS product, and read the WANDS queries and labels.

The WANDS benchmark labels products, not passages, so each product becomes one
text and one vector. The text is the product's name, class, category path,
description and features, one field per line, with empty fields left out.

Features hold what WANDS queries often ask for, such as colour, material and
size ("bar stool 24 inches height"), so they are kept, but they come last. The
text is cut at --max-chars, and the tail of the feature list goes first, at a
feature boundary, never in the middle of one. A description that alone runs
past the cap is cut at a word boundary, and then no features follow.

Why a cap in characters rather than tokens: a token count here is an estimate
either way (ingest.sec_10k.estimate_tokens), and the real count only comes
back from Bedrock. So embed a sample first, read "actual / estimate" in the
output of ingest.embed, then choose the cap (week4-plan section 4.2). A cap of
about 300 tokens also keeps every product under the roughly 500-token document
limit of Cohere Rerank 3.5, so rerank never splits a product into pieces.

Measured on the real files (18/11): 42,994 products, 480 queries and 233,448
labels; 6,008 products have no description. A different count means the file
was read wrongly (it is tab-separated despite the .csv name), so the command
stops unless --any-counts is given.

Output rows are what ingest.embed reads: chunk_id (the product_id),
chunk_text and est_tokens, plus truncated. With --queries-out, queries are
written the same way, with chunk_id "q<query_id>"; embed them with
--input-type search_query.

Usage:
    uv run --group ingest python -m ingest.wands_text --wands data/raw/wands/dataset \\
        --max-chars 1200 --sample 1000 --seed 2025 --out data/interim/wands/sample-c1200.jsonl
    uv run --group ingest python -m ingest.wands_text --wands data/raw/wands/dataset \\
        --max-chars 1200 --out data/interim/wands/products-c1200.jsonl \\
        --queries-out data/interim/wands/queries.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ingest.sec_10k import estimate_tokens

EXPECTED_COUNTS = {"products": 42_994, "queries": 480, "labels": 233_448}
# Graded relevance for NDCG (week4-plan D3). Unlabelled products count as 0.
GAIN = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
# 80% of the 16.2M tokens a day that the us. profile allows (week4-plan D1).
TOKEN_BUDGET = 13_000_000

PRODUCT_COLUMNS = (
    "product_id",
    "product_name",
    "product_class",
    "category hierarchy",
    "product_description",
    "product_features",
)
QUERY_COLUMNS = ("query_id", "query", "query_class")
LABEL_COLUMNS = ("query_id", "product_id", "label")
FEATURE_SEPARATOR = "|"


@dataclass(frozen=True)
class ProductText:
    product_id: str
    text: str
    truncated: bool


@dataclass(frozen=True)
class Query:
    query_id: str
    query: str
    query_class: str


@dataclass(frozen=True)
class Label:
    query_id: str
    product_id: str
    label: str

    @property
    def gain(self) -> int:
        return GAIN[self.label]


def _clean(value: str | None) -> str:
    return " ".join((value or "").split())


def render_features(raw: str) -> list[str]:
    """Turn 'color : white|capacity:112' into ['color: white', 'capacity: 112']."""
    out: list[str] = []
    for piece in raw.split(FEATURE_SEPARATOR):
        piece = _clean(piece)
        if not piece:
            continue
        key, sep, value = piece.partition(":")
        out.append(f"{key.strip()}: {value.strip()}" if sep and key.strip() else piece)
    return out


def _cut_words(text: str, limit: int) -> str:
    """The longest prefix of whole words within limit characters (a hard cut if none fits)."""
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    cut = text[: limit + 1].rsplit(" ", 1)[0] if " " in text[: limit + 1] else ""
    return cut if cut and len(cut) <= limit else text[:limit]


def product_text(
    name: str,
    product_class: str,
    category: str,
    description: str,
    features: str,
    max_chars: int | None = None,
) -> tuple[str, bool]:
    """Return the text for one product and whether it was cut to max_chars."""
    head = "\n".join(s for s in (_clean(name), _clean(product_class), _clean(category)) if s)
    if max_chars is not None and len(head) > max_chars:
        return _cut_words(head, max_chars), True

    def joined(*parts: str) -> str:
        return "\n".join(p for p in parts if p)

    text = head
    description = _clean(description)
    if description:
        candidate = joined(text, description)
        if max_chars is None or len(candidate) <= max_chars:
            text = candidate
        else:
            room = max_chars - len(text) - (1 if text else 0)
            return joined(text, _cut_words(description, room)), True

    kept: list[str] = []
    truncated = False
    for feature in render_features(features or ""):
        candidate = joined(text, "; ".join([*kept, feature]))
        if max_chars is not None and len(candidate) > max_chars:
            truncated = True
            break
        kept.append(feature)
    return joined(text, "; ".join(kept)), truncated


def _rows(path: Path, columns: Sequence[str]) -> Iterable[dict[str, str]]:
    csv.field_size_limit(1 << 30)  # descriptions and feature lists run long
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}; got {reader.fieldnames}")
        yield from reader


def read_products(path: Path, max_chars: int | None = None) -> list[ProductText]:
    products = []
    for row in _rows(path, PRODUCT_COLUMNS):
        text, truncated = product_text(
            row["product_name"],
            row["product_class"],
            row["category hierarchy"],
            row["product_description"],
            row["product_features"],
            max_chars,
        )
        products.append(ProductText(row["product_id"].strip(), text, truncated))
    ids = [p.product_id for p in products]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: product_id is not unique")
    if any(not p.text for p in products):
        raise ValueError(f"{path}: a product has no text at all")
    return products


def read_queries(path: Path) -> list[Query]:
    queries = [
        Query(row["query_id"].strip(), _clean(row["query"]), _clean(row["query_class"]))
        for row in _rows(path, QUERY_COLUMNS)
    ]
    ids = [q.query_id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: query_id is not unique")
    return queries


def read_labels(path: Path) -> list[Label]:
    labels = []
    for row in _rows(path, LABEL_COLUMNS):
        label = row["label"].strip()
        if label not in GAIN:
            raise ValueError(f"{path}: unknown label {label!r}; expected one of {sorted(GAIN)}")
        labels.append(Label(row["query_id"].strip(), row["product_id"].strip(), label))
    return labels


def sample(products: Sequence[ProductText], size: int, seed: int) -> list[ProductText]:
    """A reproducible sample, kept in file order."""
    if size >= len(products):
        return list(products)
    picked = sorted(random.Random(seed).sample(range(len(products)), size))
    return [products[i] for i in picked]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def product_rows(products: Iterable[ProductText]) -> Iterable[dict]:
    for p in products:
        yield {
            "chunk_id": p.product_id,
            "chunk_text": p.text,
            "est_tokens": estimate_tokens(p.text),
            "truncated": p.truncated,
        }


def query_rows(queries: Iterable[Query]) -> Iterable[dict]:
    for q in queries:
        yield {
            "chunk_id": f"q{q.query_id}",
            "chunk_text": q.query,
            "est_tokens": estimate_tokens(q.query),
        }


def _percentile(values: Sequence[int], p: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wands", type=Path, required=True, help="the WANDS dataset/ directory")
    parser.add_argument("--max-chars", type=int, help="cut each product text to this length")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, help="write only this many products")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--queries-out", type=Path)
    parser.add_argument(
        "--any-counts", action="store_true", help="do not stop when the counts differ from WANDS"
    )
    args = parser.parse_args(argv)
    if args.max_chars is not None and args.max_chars <= 0:
        parser.error("--max-chars must be positive")

    products = read_products(args.wands / "product.csv", args.max_chars)
    queries = read_queries(args.wands / "query.csv")
    labels = read_labels(args.wands / "label.csv")
    counts = {"products": len(products), "queries": len(queries), "labels": len(labels)}
    print(", ".join(f"{v:,} {k}" for k, v in counts.items()))
    if counts != EXPECTED_COUNTS and not args.any_counts:
        sys.exit(
            f"Expected {EXPECTED_COUNTS}. A different count usually means the file was read"
            " with the wrong delimiter or quoting; pass --any-counts for another dataset."
        )

    tokens = [estimate_tokens(p.text) for p in products]
    cut = sum(p.truncated for p in products)
    cap = f"{args.max_chars:,} chars" if args.max_chars else "no cap"
    print(f"  {cap}: {cut:,} of {len(products):,} products cut ({cut / len(products):.1%})")
    print(
        f"  estimated tokens per product: median {statistics.median(tokens):.0f},"
        f" p99 {_percentile(tokens, 0.99)}, max {max(tokens)}"
    )
    total = sum(tokens)
    print(f"  estimated tokens, whole catalog at this cap: {total:,}")

    chosen = sample(products, args.sample, args.seed) if args.sample else products
    written = write_jsonl(args.out, product_rows(chosen))
    which = f"sample of {written:,} (seed {args.seed})" if args.sample else f"{written:,} products"
    print(f"  wrote {which} -> {args.out}")
    if args.sample:
        sample_tokens = sum(estimate_tokens(p.text) for p in chosen)
        print(
            f"  the sample holds {sample_tokens:,} estimated tokens. Embed it into a directory"
            " of its own, then keep\n"
            f"  {total:,} x (actual / estimate) at or under {TOKEN_BUDGET:,}"
            " (week4-plan section 4.2)."
        )
    elif total > TOKEN_BUDGET:
        print(
            f"  Above the {TOKEN_BUDGET:,}-token budget for one day, before calibration:"
            " consider a lower --max-chars."
        )
    if args.queries_out:
        n = write_jsonl(args.queries_out, query_rows(queries))
        print(f"  wrote {n} queries -> {args.queries_out} (embed with --input-type search_query)")


if __name__ == "__main__":
    main()
