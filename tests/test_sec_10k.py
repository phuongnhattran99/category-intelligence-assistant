"""Tests for the 10-K parser and chunker.

The fixture mimics the markup EDGAR serves for an inline-XBRL 10-K: a hidden
XBRL header, a table of contents that links to every Item, styled spans
instead of heading tags, page numbers and "Table of Contents" links between
pages, and financial tables with '$' and '%' in cells of their own.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingest.sec_10k import (
    TARGET_TOKENS,
    build_chunks,
    estimate_tokens,
    main,
    parse_blocks,
    split_items,
)

BOLD = "font-weight:700"
ITALIC = "font-style:italic;font-weight:400"
BOLD_ITALIC = "font-style:italic;font-weight:700"
PLAIN = "font-weight:400"
URL = "https://www.sec.gov/Archives/edgar/data/1/000/x-20251231.htm"


def para(text: str, style: str = PLAIN) -> str:
    return f'<div><span style="{style}">{text}</span></div>'


def page_break(number: int) -> str:
    return (
        f'<div style="text-align:center"><span style="{PLAIN}">{number}</span></div>'
        '<hr style="page-break-after:always"/>'
        f'<div><a href="#toc"><span style="{PLAIN};text-decoration:underline">'
        "Table of Contents</span></a></div>"
    )


def heading(anchor: str, text: str) -> str:
    return f'<div id="{anchor}"></div>{para(text, BOLD)}'


LONG_SENTENCE = (
    "Net revenue grew because customers bought larger and more expensive items across "
    "every major category in the home furnishings assortment this year."
)

FILING = f"""<html><head><title>x-20251231</title></head><body>
<div style="display:none"><ix:header><ix:hidden>HIDDEN XBRL CONTEXT 999999</ix:hidden></ix:header></div>
<table>
  <tr><td><a href="#a1">Item&#160;1.</a></td><td>Business</td></tr>
  <tr><td><a href="#a7">Item&#160;7.</a></td><td>MD&amp;A</td></tr>
</table>
{para("PART I", BOLD)}
{heading("a1", "Item 1.&#160;&#160;&#160; Business")}
{para("Overview", BOLD)}
{para("We sell furniture online. See Part II, Item 7, for results.")}
{para("Human Capital", BOLD)}
{para("Compensation and Benefits", ITALIC)}
{para("We pay competitively.")}
{para("•Wayfair Professional: A one-stop Pro shop.", BOLD_ITALIC)}
{page_break(4)}
{heading("a1a", "Item 1A. Risk Factors")}
{para("Risks Related to Macroeconomic Conditions", BOLD)}
{para("Global economic conditions may hurt our business.", BOLD_ITALIC)}
{para("Consumer spending on home goods falls when confidence falls.")}
{heading("a1b", "Item 1B. Unresolved Staff Comments")}
{para("None.")}
{para("PART II", BOLD)}
{heading("a7", "Item 7. Management&#8217;s Discussion and Analysis")}
{para("Net revenue", BOLD)}
{para("The following table presents net revenue:")}
<table>
  <tr><td></td><td></td><td>Year Ended December 31,</td></tr>
  <tr><td></td><td></td><td>2025</td><td></td><td>2024</td><td></td><td>% Change</td></tr>
  <tr><td>Net revenue</td><td></td><td>$</td><td>12,457</td><td></td><td>$</td><td>11,851</td>
      <td></td><td>5.1</td><td>%</td></tr>
  <tr><td>Net loss</td><td></td><td>$</td><td>(313</td><td>)</td><td>$</td><td>(492</td><td>)</td></tr>
</table>
{para("NM - Not Meaningful")}
{para("Net revenue increased due primarily to higher average order value.")}
{page_break(41)}
{para("Liquidity", BOLD)}
{"".join(para(LONG_SENTENCE) for _ in range(40))}
{heading("a7a", "Item 7A. Quantitative and Qualitative Disclosure About Market Risk")}
{para("Interest rate risk is limited.")}
{heading("a8", "Item 8. Financial Statements")}
{para("STATEMENT ONLY IN ITEM 8")}
</body></html>"""


@pytest.fixture(scope="module")
def chunks():
    return build_chunks(FILING, doc_id="x-10k-fy2025", fiscal_year=2025, source_url=URL)


def texts(chunks, item=None):
    return [c.chunk_text for c in chunks if item is None or c.item == item]


def test_items_split_on_headings_not_on_the_table_of_contents():
    items = [s.item for s in split_items(parse_blocks(FILING))]
    assert items == ["1", "1A", "1B", "7", "7A", "8"]


def test_only_requested_items_are_kept(chunks):
    assert {c.item for c in chunks} == {"1", "1A", "7", "7A"}
    everything = "\n".join(texts(chunks))
    assert "STATEMENT ONLY IN ITEM 8" not in everything
    assert "None." not in everything


def test_hidden_xbrl_and_page_artifacts_are_dropped(chunks):
    everything = "\n".join(texts(chunks))
    assert "HIDDEN XBRL CONTEXT" not in everything
    assert "Table of Contents" not in everything
    bodies = [t.split("\n\n", 1)[1] for t in texts(chunks)]
    assert all(line.strip() not in {"4", "41"} for b in bodies for line in b.splitlines())


def test_a_cross_reference_in_body_text_does_not_start_an_item(chunks):
    item1 = "\n".join(texts(chunks, "1"))
    assert "See Part II, Item 7, for results." in item1


def test_section_paths_follow_the_filings_own_headings(chunks):
    sections = {c.section for c in chunks}
    assert "Item 1 > Overview" in sections
    assert "Item 1 > Human Capital > Compensation and Benefits" in sections
    assert (
        "Item 1A > Risks Related to Macroeconomic Conditions > "
        "Global economic conditions may hurt our business."
    ) in sections
    assert "Item 7 > Net revenue" in sections


def test_a_bold_bullet_is_body_text_not_a_heading(chunks):
    sections = {c.section for c in chunks}
    assert not any("Wayfair Professional" in s for s in sections)
    assert any("•Wayfair Professional" in t for t in texts(chunks, "1"))


def test_chunk_text_starts_with_the_full_item_title_and_headings(chunks):
    first = next(c for c in chunks if c.section == "Item 7 > Net revenue")
    assert first.chunk_text.startswith(
        "Item 7. Management’s Discussion and Analysis > Net revenue\n\n"
    )


def test_tables_reattach_signs_and_keep_lead_in_and_legend(chunks):
    table = next(c for c in chunks if c.kind == "table")
    assert table.section == "Item 7 > Net revenue"
    body = table.chunk_text.split("\n\n", 1)[1]
    assert body.splitlines() == [
        "The following table presents net revenue:",
        "Year Ended December 31,",
        "2025 | 2024 | % Change",
        "Net revenue | $12,457 | $11,851 | 5.1%",
        "Net loss | $(313) | $(492)",
        "NM - Not Meaningful",
    ]
    narrative = [
        c.chunk_text for c in chunks if c.section == "Item 7 > Net revenue" and c.kind == "text"
    ]
    assert len(narrative) == 1
    assert "higher average order value" in narrative[0]
    assert "NM - Not Meaningful" not in narrative[0]


def test_every_chunk_stays_within_the_token_target(chunks):
    assert max(c.est_tokens for c in chunks) <= TARGET_TOKENS
    assert all(c.est_tokens == estimate_tokens(c.chunk_text) for c in chunks)


def test_long_sections_split_with_whole_sentence_overlap(chunks):
    liquidity = [c for c in chunks if c.section == "Item 7 > Liquidity"]
    assert len(liquidity) >= 2
    for previous, current in zip(liquidity, liquidity[1:], strict=False):
        prev_body = previous.chunk_text.split("\n\n", 1)[1]
        next_body = current.chunk_text.split("\n\n", 1)[1]
        assert next_body.startswith(LONG_SENTENCE)
        assert prev_body.endswith(LONG_SENTENCE)


def test_overlap_never_crosses_a_section_boundary(chunks):
    first_7a = next(c for c in chunks if c.item == "7A")
    assert LONG_SENTENCE not in first_7a.chunk_text


def test_metadata_and_citation_link(chunks):
    c = next(c for c in chunks if c.item == "7")
    assert c.source_url == f"{URL}#a7"
    assert (c.doc_id, c.doc_type, c.fiscal_year, c.is_synthetic) == (
        "x-10k-fy2025",
        "10-K",
        2025,
        False,
    )
    assert [c.chunk_id for c in chunks] == [f"x-10k-fy2025#{i:04d}" for i in range(len(chunks))]


def test_a_missing_item_is_an_error_not_an_empty_result():
    with pytest.raises(ValueError, match="Items not found in the filing: 9A"):
        build_chunks(FILING, doc_id="x", fiscal_year=2025, source_url=URL, items=["7", "9A"])


def test_cli_writes_jsonl_and_finds_a_phrase(tmp_path, capsys):
    source = tmp_path / "x.htm"
    source.write_text(FILING, encoding="utf-8")
    out = tmp_path / "out" / "chunks.jsonl"
    main(
        [
            str(source),
            "--doc-id",
            "x-10k-fy2025",
            "--fiscal-year",
            "2025",
            "--source-url",
            URL,
            "--out",
            str(out),
            "--find",
            "higher average order value",
        ]
    )
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows and rows[0]["doc_id"] == "x-10k-fy2025"
    assert "Item 7 > Net revenue" in capsys.readouterr().out


REAL_FILING = Path(__file__).resolve().parents[1] / "data/raw/sec/w-20251231.htm"


@pytest.mark.skipif(
    not REAL_FILING.exists(), reason="the real 10-K is not committed; see week2-plan §3.2"
)
def test_real_wayfair_filing():
    chunks = build_chunks(
        REAL_FILING.read_text(encoding="utf-8", errors="replace"),
        doc_id="wayfair-10k-fy2025",
        fiscal_year=2025,
        source_url=URL,
    )
    assert {c.item for c in chunks} == {"1", "1A", "7", "7A"}
    assert max(c.est_tokens for c in chunks) <= TARGET_TOKENS
    hits = [c for c in chunks if "higher average order value" in " ".join(c.chunk_text.split())]
    assert [c.section for c in hits] == ["Item 7 > Net revenue"]
