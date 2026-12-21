"""The demo page carries the note CM approved word for word, and the repository the
WANDS notice: its MIT licence and the paper to cite."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOTE = (
    "Sales, margin and inventory figures in this demo are simulated and do not reflect "
    "Wayfair's actual results. This is an independent portfolio project, not affiliated "
    "with or endorsed by Wayfair. Answers about the 10-K are based on Wayfair's public "
    "annual report on Form 10-K for the fiscal year ended December 31, 2025. Product "
    "categories come from the public WANDS dataset (MIT License). The assistant reports "
    "figures; it does not forecast or give business recommendations, and it can make "
    'mistakes. Questions about hypothetical scenarios ("what if…", "had we…") are '
    "answered with actual figures only; they are not estimates of what would have happened. "
    "Please do not enter personal or confidential information."
)


def test_the_demo_page_shows_the_note_word_for_word():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    (note,) = re.findall(r'<p id="demo-note">(.*?)</p>', page, re.S)
    assert note == NOTE


def test_the_wands_notice_has_its_licence_and_citation():
    notice = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "Copyright (c) 2021 ecir2022" in notice
    assert "Permission is hereby granted, free of charge" in notice
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in notice
    assert "WANDS: Dataset for Product Search Relevance Assessment" in notice
    assert "44th European Conference on Information Retrieval" in notice
    assert "https://github.com/wayfair/WANDS" in notice


def test_the_readme_cites_wands_and_points_to_the_notice():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "WANDS: Dataset for Product Search Relevance Assessment" in readme
    assert "European Conference on Information Retrieval" in readme
    assert "THIRD_PARTY_NOTICES.md" in readme
    assert "MIT License" in readme
