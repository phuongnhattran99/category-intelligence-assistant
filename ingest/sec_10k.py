"""Split a 10-K filing into cited, size-bounded chunks for retrieval.

Input is the inline-XBRL HTML that SEC EDGAR serves. Output is one record per
chunk, carrying everything a citation needs: the Item and section it came
from, a link to that Item in the filing, and the text itself.

Decisions, and why:

- Only Items 1, 1A, 7 and 7A by default. Item 8 is the financial statements:
  tables that read badly as prose, and whose numbers belong to the structured
  data path, not to text retrieval.
- Sections come from the filing's own headings. Bold paragraphs are first
  level, italic or bold-italic paragraphs second level (risk factor titles in
  Item 1A are bold-italic). The section path is therefore something a reader
  can find in the document, never an invented label.
- Chunks hold about 400 tokens. Cohere Rerank 3.5 on Bedrock scores at most
  about 500 tokens per document, query included; a longer document is cut
  into pieces and scored piece by piece, so the cited unit and the scored
  unit would differ.
- Tables become their own chunks, rendered row by row with currency and
  percent signs re-attached, and split by rows with the header repeated when
  too long. A table cut mid-row would cite numbers without their labels.
- Overlap between consecutive text chunks is whole trailing sentences, up to
  about 50 tokens, never a sentence fragment: chunk text is shown to users as
  the citation.

Token counts are an estimate, not Cohere's tokenizer: words, numbers and
punctuation marks are counted and scaled up by TOKEN_FACTOR. Calibrate the
factor against the input token count Bedrock reports on the first real
embedding run.

Usage:
    uv run python -m ingest.sec_10k data/raw/sec/w-20251231.htm \\
        --doc-id wayfair-10k-fy2025 --fiscal-year 2025 \\
        --source-url https://www.sec.gov/Archives/edgar/data/1616707/000161670726000027/w-20251231.htm \\
        --out data/interim/wayfair-10k-fy2025.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path

DEFAULT_ITEMS = ("1", "1A", "7", "7A")
TARGET_TOKENS = 400
OVERLAP_TOKENS = 50
# Subword tokenizers split some words in two; numbers such as 12,457 already
# count as three pieces here. 1.15 leaves room for the first and is checked
# against Bedrock's reported counts before it is trusted.
TOKEN_FACTOR = 1.15

_VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "wbr"}
_HIDDEN_TAGS = {"ix:header", "script", "style", "head", "title"}
_ITEM_RE = re.compile(r"^item\s+(\d{1,2}[a-c]?)\s*[.:]\s*(.*)$", re.IGNORECASE)
_PART_RE = re.compile(r"^part\s+[ivx]+$", re.IGNORECASE)
_PAGE_ARTIFACT_RE = re.compile(r"^(\d{1,3}|table of contents)$", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“])")
_PIECE_RE = re.compile(r"\w+|[^\w\s]")
_BULLETS = ("•", "·", "▪", "◦", "-")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(_PIECE_RE.findall(text)) * TOKEN_FACTOR)


@dataclass
class Block:
    """A paragraph or a table, in document order."""

    kind: str  # "text" or "table"
    text: str
    bold: float = 0.0
    italic: float = 0.0
    rows: list[list[str]] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    fiscal_year: int
    item: str
    section: str
    kind: str
    chunk_text: str
    source_url: str
    est_tokens: int
    is_synthetic: bool = False


class _BlockParser(HTMLParser):
    """Flatten filing HTML into paragraphs and tables, keeping bold and italic share."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self._stack: list[tuple[str, bool, str]] = []
        self._hidden = 0
        self._runs: list[tuple[str, bool, bool]] = []
        self._pending_anchors: list[str] = []
        self._table_depth = 0
        self._rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    # -- tags ---------------------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        style = (attributes.get("style") or "").replace(" ", "").lower()
        if tag in _VOID_TAGS:
            if tag == "br" and not self._hidden and not self._table_depth:
                self._flush()
            return
        hidden = "display:none" in style or tag in _HIDDEN_TAGS
        self._stack.append((tag, hidden, style))
        if hidden:
            self._hidden += 1
            return
        if self._hidden:
            return
        if tag == "div" and attributes.get("id"):
            self._pending_anchors.append(attributes["id"] or "")
        if tag == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._flush()
                self._rows = []
        elif self._table_depth == 1 and tag == "tr":
            self._row = []
        elif self._table_depth == 1 and tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag in ("div", "p", "li") and not self._table_depth:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_TAGS:
            return
        was_hidden = False
        while self._stack:
            open_tag, hidden, _ = self._stack.pop()
            if hidden:
                self._hidden -= 1
                was_hidden = True
            if open_tag == tag:
                break
        if self._hidden or was_hidden:
            return
        if tag == "table" and self._table_depth:
            self._table_depth -= 1
            if not self._table_depth:
                self._emit_table()
        elif self._table_depth == 1 and tag in ("td", "th") and self._cell is not None:
            if self._row is not None:
                self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif self._table_depth == 1 and tag == "tr" and self._row is not None:
            if any(self._row):
                self._rows.append(self._row)
            self._row = None
        elif tag in ("div", "p", "li") and not self._table_depth:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._hidden:
            return
        if self._table_depth:
            if self._cell is not None:
                self._cell.append(data)
            return
        bold = italic = False
        for open_tag, _, style in self._stack:
            if (
                open_tag in ("b", "strong")
                or "font-weight:700" in style
                or "font-weight:bold" in style
            ):
                bold = True
            if open_tag in ("i", "em") or "font-style:italic" in style:
                italic = True
            # An explicit normal weight or style on a nearer element wins.
            if "font-weight:400" in style or "font-weight:normal" in style:
                bold = False
            if "font-style:normal" in style:
                italic = False
        self._runs.append((data, bold, italic))

    # -- emitting -------------------------------------------------------------

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        text = " ".join("".join(data for data, _, _ in self._runs).split())
        if text:
            visible = sum(len(data.strip()) for data, _, _ in self._runs) or 1
            bold = sum(len(data.strip()) for data, b, _ in self._runs if b) / visible
            italic = sum(len(data.strip()) for data, _, i in self._runs if i) / visible
            self.blocks.append(Block("text", text, bold, italic, anchors=self._pending_anchors))
            self._pending_anchors = []
        self._runs = []

    def _emit_table(self) -> None:
        rows = [row for row in self._rows if any(row)]
        if rows:
            text = "\n".join(_render_row(row) for row in rows)
            self.blocks.append(Block("table", text, rows=rows, anchors=self._pending_anchors))
            self._pending_anchors = []
        self._rows = []


def _render_row(cells: Sequence[str]) -> str:
    """Join one table row, re-attaching '$' to the number after it and '%' or ')' to the one before."""
    out: list[str] = []
    prefix = ""
    for cell in cells:
        if not cell:
            continue
        if cell == "$":
            prefix = "$"
            continue
        if cell in ("%", ")", ")%", "%)") and out:
            out[-1] += cell
            continue
        out.append(prefix + cell)
        prefix = ""
    return " | ".join(out)


def parse_blocks(html_text: str) -> list[Block]:
    parser = _BlockParser()
    parser.feed(html_text)
    parser.close()
    return [b for b in parser.blocks if not _PAGE_ARTIFACT_RE.match(b.text)]


def _is_heading_block(block: Block) -> bool:
    return block.kind == "text" and block.bold >= 0.9


def _heading_level(block: Block) -> int | None:
    """1 for bold headings, 2 for italic or bold-italic ones, None for body text."""
    text = block.text
    if block.kind != "text" or text.startswith(_BULLETS):
        return None
    if block.bold >= 0.9 and len(text) <= 400:
        return 2 if block.italic >= 0.9 else 1
    if block.italic >= 0.9 and block.bold < 0.1 and len(text) <= 120 and not text.endswith("."):
        return 2
    return None


@dataclass
class ItemSection:
    item: str
    title: str
    anchor: str | None
    blocks: list[Block]


def split_items(blocks: Sequence[Block]) -> list[ItemSection]:
    """Cut the document at every bold 'Item N.' heading.

    The table of contents lists the same Items, but inside a table, so it never
    matches: only standalone bold paragraphs count as headings. Cross-references
    such as 'see Part I, Item 1A' sit inside body text and are not bold.
    """
    sections: list[ItemSection] = []
    current: ItemSection | None = None
    for block in blocks:
        if _is_heading_block(block):
            match = _ITEM_RE.match(block.text)
            if match:
                current = ItemSection(
                    item=match.group(1).upper(),
                    title=block.text,
                    anchor=block.anchors[-1] if block.anchors else None,
                    blocks=[],
                )
                sections.append(current)
                continue
            if _PART_RE.match(block.text) or block.text.upper() == "SIGNATURES":
                current = None
                continue
        if current is not None:
            current.blocks.append(block)
    return sections


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END_RE.split(text) if s]


def _split_long(text: str, budget: int) -> list[str]:
    """Pack sentences into pieces within budget; a single oversized sentence is cut by words."""
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _sentences(text):
        if estimate_tokens(sentence) > budget:
            if current:
                pieces.append(" ".join(current))
                current = []
            words = sentence.split()
            part: list[str] = []
            for word in words:
                if part and estimate_tokens(" ".join([*part, word])) > budget:
                    pieces.append(" ".join(part))
                    part = []
                part.append(word)
            if part:
                pieces.append(" ".join(part))
            continue
        if current and estimate_tokens(" ".join([*current, sentence])) > budget:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _overlap_tail(text: str, limit: int) -> str:
    """Whole trailing sentences up to limit tokens; empty if even the last sentence is longer."""
    tail: list[str] = []
    for sentence in reversed(_sentences(text)):
        if estimate_tokens(" ".join([sentence, *tail])) > limit:
            break
        tail.insert(0, sentence)
    return " ".join(tail)


def _chunk_text_blocks(paragraphs: Sequence[str], budget: int, overlap: int) -> list[str]:
    bodies: list[str] = []
    current: list[str] = []

    def emit() -> None:
        if current:
            bodies.append("\n\n".join(current))

    for paragraph in paragraphs:
        pieces = (
            [paragraph] if estimate_tokens(paragraph) <= budget else _split_long(paragraph, budget)
        )
        for piece in pieces:
            candidate = "\n\n".join([*current, piece])
            if current and estimate_tokens(candidate) > budget:
                emit()
                tail = _overlap_tail(bodies[-1], overlap)
                current = [tail] if tail and estimate_tokens(f"{tail}\n\n{piece}") <= budget else []
            current.append(piece)
    emit()
    return bodies


def _chunk_table(
    block: Block,
    budget: int,
    lead: Sequence[str] = (),
    legend: Sequence[str] = (),
) -> list[str]:
    """Render a table, split by rows when too long, repeating lead-in, header and legend."""
    lines = [_render_row(row) for row in block.rows]
    header_count = 0
    for row in block.rows:
        if row and not row[0]:
            header_count += 1
        else:
            break
    head = [*lead, *lines[:header_count]]
    body = lines[header_count:]
    tail = list(legend)
    if estimate_tokens("\n".join([*head, *body, *tail])) <= budget or not body:
        return ["\n".join([*head, *body, *tail])]
    pieces: list[str] = []
    current: list[str] = []
    for line in body:
        if current and estimate_tokens("\n".join([*head, *current, line, *tail])) > budget:
            pieces.append("\n".join([*head, *current, *tail]))
            current = []
        current.append(line)
    if current:
        pieces.append("\n".join([*head, *current, *tail]))
    return pieces


# A paragraph ending in a colon right before a table introduces it ("The
# following table summarizes ... :"); short paragraphs right after a table that
# start like a footnote or a legend ("(1) ...", "* ...", "NM - Not Meaningful")
# explain it. Kept apart, both become fragments that cite nothing on their own.
# Length alone is not enough for a legend: a short sentence of narrative right
# after a table would be swallowed into it.
LEAD_IN_MAX_TOKENS = 80
LEGEND_MAX_TOKENS = 30
LEGEND_MAX_PARAGRAPHS = 3
_LEGEND_RE = re.compile(r"^(\(\s*[0-9A-Za-z*]{1,3}\s*\)|[*†‡]|NM\b|N/M\b)")


def _table_context(blocks: Sequence[Block], at: int) -> tuple[list[int], list[int]]:
    """Indexes of the lead-in before the table at `at` and of the legend after it."""
    lead: list[int] = []
    before = at - 1
    if (
        before >= 0
        and blocks[before].kind == "text"
        and blocks[before].text.rstrip().endswith(":")
        and estimate_tokens(blocks[before].text) <= LEAD_IN_MAX_TOKENS
    ):
        lead.append(before)
    legend: list[int] = []
    after = at + 1
    while (
        after < len(blocks)
        and len(legend) < LEGEND_MAX_PARAGRAPHS
        and blocks[after].kind == "text"
        and estimate_tokens(blocks[after].text) <= LEGEND_MAX_TOKENS
        and _LEGEND_RE.match(blocks[after].text)
    ):
        # A colon-ended paragraph followed by another table introduces that
        # table instead; leave it to be its lead-in.
        introduces_next = (
            blocks[after].text.rstrip().endswith(":")
            and after + 1 < len(blocks)
            and blocks[after + 1].kind == "table"
        )
        if introduces_next:
            break
        legend.append(after)
        after += 1
    return lead, legend


def chunk_item(
    section: ItemSection,
    *,
    target: int = TARGET_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[tuple[str, str, str]]:
    """Return (section path, kind, chunk text) for one Item, in document order."""
    label = f"Item {section.item}"
    level1: str | None = None
    level2: str | None = None
    groups: list[tuple[tuple[str | None, str | None], list[Block]]] = []
    for block in section.blocks:
        level = _heading_level(block)
        if level == 1:
            level1, level2 = block.text, None
            continue
        if level == 2:
            level2 = block.text
            continue
        key = (level1, level2)
        if groups and groups[-1][0] == key:
            groups[-1][1].append(block)
        else:
            groups.append((key, [block]))

    out: list[tuple[str, str, str]] = []
    for (h1, h2), blocks in groups:
        path = " > ".join(x for x in (label, h1, h2) if x)
        # The full Item title carries words like "Risk Factors" or "Management's
        # Discussion" that a question may use, so it heads the chunk text.
        header = " > ".join(x for x in (section.title, h1, h2) if x)
        budget = target - estimate_tokens(header) - 2
        attached: set[int] = set()
        context: dict[int, tuple[list[int], list[int]]] = {}
        for i, block in enumerate(blocks):
            if block.kind == "table":
                lead, legend = _table_context(blocks, i)
                context[i] = (lead, legend)
                attached.update(lead, legend)
        paragraphs: list[str] = []
        for i, block in enumerate(blocks):
            if i in attached:
                continue
            if block.kind == "table":
                out.extend(_text_chunks(path, header, paragraphs, budget, overlap))
                paragraphs = []
                lead, legend = context[i]
                pieces = _chunk_table(
                    block,
                    budget,
                    lead=[blocks[j].text for j in lead],
                    legend=[blocks[j].text for j in legend],
                )
                out.extend((path, "table", f"{header}\n\n{piece}") for piece in pieces)
            else:
                paragraphs.append(block.text)
        out.extend(_text_chunks(path, header, paragraphs, budget, overlap))
    return out


def _text_chunks(
    path: str, header: str, paragraphs: Sequence[str], budget: int, overlap: int
) -> list[tuple[str, str, str]]:
    return [
        (path, "text", f"{header}\n\n{body}")
        for body in _chunk_text_blocks(paragraphs, budget, overlap)
    ]


def build_chunks(
    html_text: str,
    *,
    doc_id: str,
    fiscal_year: int,
    source_url: str,
    doc_type: str = "10-K",
    items: Iterable[str] = DEFAULT_ITEMS,
    target: int = TARGET_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    wanted = [i.upper() for i in items]
    by_item = {s.item: s for s in split_items(parse_blocks(html_text))}
    missing = [i for i in wanted if i not in by_item]
    if missing:
        raise ValueError(f"Items not found in the filing: {', '.join(missing)}")
    chunks: list[Chunk] = []
    for item in wanted:
        section = by_item[item]
        url = f"{source_url}#{section.anchor}" if section.anchor else source_url
        for path, kind, text in chunk_item(section, target=target, overlap=overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks):04d}",
                    doc_id=doc_id,
                    doc_type=doc_type,
                    fiscal_year=fiscal_year,
                    item=item,
                    section=path,
                    kind=kind,
                    chunk_text=text,
                    source_url=url,
                    est_tokens=estimate_tokens(text),
                )
            )
    return chunks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("html", type=Path)
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--fiscal-year", type=int, required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--items", default=",".join(DEFAULT_ITEMS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--find", help="print the chunks that contain this phrase")
    args = parser.parse_args(argv)

    chunks = build_chunks(
        args.html.read_text(encoding="utf-8", errors="replace"),
        doc_id=args.doc_id,
        fiscal_year=args.fiscal_year,
        source_url=args.source_url,
        items=args.items.split(","),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    sizes = [c.est_tokens for c in chunks]
    print(f"{len(chunks)} chunks -> {args.out}")
    for item in args.items.split(","):
        mine = [c for c in chunks if c.item == item.upper()]
        tables = sum(c.kind == "table" for c in mine)
        print(f"  Item {item.upper():<3} {len(mine):>4} chunks ({tables} tables)")
    print(
        f"  estimated tokens per chunk: min {min(sizes)}, median {statistics.median(sizes):.0f},"
        f" max {max(sizes)}; total {sum(sizes):,}"
    )
    over = [c.chunk_id for c in chunks if c.est_tokens > TARGET_TOKENS]
    if over:
        sys.exit(f"over the {TARGET_TOKENS}-token target: {', '.join(over)}")
    if args.find:
        hits = [c for c in chunks if args.find.lower() in " ".join(c.chunk_text.split()).lower()]
        print(f'\n"{args.find}": {len(hits)} chunk(s)')
        for c in hits:
            print(f"  {c.chunk_id}  {c.section}  ({c.est_tokens} tokens)")


if __name__ == "__main__":
    main()
