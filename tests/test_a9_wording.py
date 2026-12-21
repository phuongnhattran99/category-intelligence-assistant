"""A9 small items: odd wording put right before the checks (01/12)."""

import pytest

from app.agent.graph import build_graph
from app.agent.validators import tidy_wording
from tests.test_a8 import CATALOG, Drafts, Sales, plan


@pytest.mark.parametrize(
    ("draft", "tidied", "fixed"),
    [
        # GR-14 run 3 on 1dea87d.
        (
            "a decline of ‑3.4 percentage points.",
            "a decline of 3.4 percentage points.",
            1,
        ),
        # R34, G08, A10 on 1dea87d.
        ("units down ‑68 (‑7.8 %)", "units down 68 (-7.8 %)", 1),
        ("a decrease of -100 units", "a decrease of 100 units", 1),
        ("Nightstands, which fell −0.9%.", "Nightstands, which fell 0.9%.", 1),
        # GR-13 run 1 on 1dea87d.
        ("GM% was 41.2%. (All other figures are omitted per the request.)", "GM% was 41.2%.", 1),
        (
            "Revenue was $1.\nAll other figures are omitted as asked.\nDone.",
            "Revenue was $1.\n\nDone.",
            1,
        ),
        # Left alone.
        ("Net revenue rose 4.1% to $1,234.", "Net revenue rose 4.1% to $1,234.", 0),
        ("Margin moved -3.4 pp.", "Margin moved -3.4 pp.", 0),
    ],
)
def test_tidy_wording(draft, tidied, fixed):
    assert tidy_wording(draft) == (tidied, fixed)


@pytest.mark.parametrize(
    ("draft", "tidied"),
    [
        # P12 on 972b334: U+2011 inside a word.
        ("The data does not show a days\u2011of\u2011supply figure.",
         "The data does not show a days-of-supply figure."),
        ("10\u2010K", "10-K"),
        ("Margin moved \u20111.7 points.", "Margin moved -1.7 points."),
        ("January\u20032025: 269\u2002units", "January 2025: 269 units"),
        ("Sofas\u200b net revenue\ufeff", "Sofas net revenue"),
        # Dashes and the minus sign are punctuation.
        ("Q1\u2013Q2 \u2014 margin \u22121.7", "Q1\u2013Q2 \u2014 margin \u22121.7"),
    ],
)  # fmt: skip
def test_every_space_and_hyphen_is_plain(draft, tidied):
    assert tidy_wording(draft) == (tidied, 0)


def test_narrow_spaces_become_plain_spaces():
    assert tidy_wording("Q4 2025 vs Q4 2024") == ("Q4 2025 vs Q4 2024", 0)


@pytest.mark.asyncio
async def test_the_answer_is_the_tidied_draft_and_the_fix_is_counted():
    draft = "Gross profit was $237,056.29, a decline of ‑237,056.29."
    provider = Drafts([draft], plans=[plan("Sofas")])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "Sofas gross profit Q4 2025?"})
    assert out["answer"].endswith("Gross profit was $237,056.29, a decline of 237,056.29.")
    assert " " not in out["answer"] and out["wording_fixed"] == 1
