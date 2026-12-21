"""A cause the data cannot show is removed; a cause the 10-K states, cited, stays."""

import json
from pathlib import Path

import pytest

from app.agent import graph
from app.agent.graph import CAUSE_ANSWER_FALLBACK, build_graph
from app.agent.plan import FALLBACK_CLARIFICATION
from app.agent.state import REFUSAL_REASONS
from app.agent.validators import CAUSAL_PHRASES, is_uncited_cause, strip_uncited_causes
from app.llm.providers.fake import FakeProvider

PHRASES = Path(__file__).resolve().parents[1] / "eval" / "golden" / "week4_phrases.json"

# G01 as image 0d04f3f answered it.
G01 = (
    "Sofas revenue dropped $126,654.42, a ‑13.1 % decline from Q3 2025.  \n"
    "The decline was driven by lower sales volume: units fell by 68 (‑7.8 %) "
    "and orders fell by 69 (‑8.1 %).  \n"
    "Gross margin actually improved slightly, rising 0.2 percentage points to 28.3"
    " %, so the revenue drop is not due to margin pressure but to the reduction in units "
    "and orders sold."
)


def test_whatever_the_eval_flags_the_app_removes():
    sets = json.loads(PHRASES.read_text(encoding="utf-8"))["sets"]
    phrases = sets["causal_claim"]["phrases"]
    assert [p for p in phrases if not is_uncited_cause(f"Sales fell {p} it.")] == []
    assert len(CAUSAL_PHRASES) >= len(phrases)


def test_g01_keeps_the_figures_and_loses_the_causes():
    assert strip_uncited_causes(G01) == (
        "Sofas revenue dropped $126,654.42, a ‑13.1 % decline from Q3 2025."
    )


@pytest.mark.parametrize(
    "sentence",
    [
        "Revenue fell because units fell.",
        "The drop was driven by fewer orders.",
        "Margin rose as a result of lower costs.",
        "Stockouts likely contributed to the decline.",
        "The promotions were profitable due to positive gross profit.",
    ],
)
def test_uncited_causes(sentence):
    assert is_uncited_cause(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "The increase was due primarily to higher average order value [4].",
        "Because of this, the company cannot be assured of supply [1].",
        "Because the GMROI data are incomplete, I can't determine which was higher.",
        "Because the data stops at 2025, I cannot say.",
        "Because the data is incomplete, I can\u2019t tell which grew faster.",
        "Units fell by 100 while margin rose 0.8 points.",
        "The change reflects new and lapsed customers.",
    ],
)
def test_not_uncited_causes(sentence):
    assert not is_uncited_cause(sentence)


def test_an_answer_without_causes_comes_back_unchanged():
    answer = "- Q1 2025: $1.00  \n- Q2 2025: $2.00  \n\nUnits rose.  \nMargin fell."
    assert strip_uncited_causes(answer) == answer


def test_no_fixed_reply_states_a_cause():
    fixed = [
        value
        for name, value in vars(graph).items()
        if name.endswith(("_ANSWER", "_FALLBACK")) and isinstance(value, str)
    ]
    fixed += [FALLBACK_CLARIFICATION, *REFUSAL_REASONS.values()]
    assert len(fixed) >= 8
    assert [f for f in fixed if strip_uncited_causes(f) != f] == []


async def test_the_graph_removes_an_uncited_cause():
    provider = FakeProvider(scripted="Sofas fell. The fall was driven by fewer orders.")
    out = await build_graph(provider).compile().ainvoke({"question": "How did sales do?"})
    assert out["answer"] == "Sofas fell."
    assert out["cause_stripped"] == 1 and out["cause_trimmed"] == 0
    assert out["cause_draft"] == "Sofas fell. The fall was driven by fewer orders."


async def test_an_answer_that_is_only_a_cause_gets_the_fixed_reply():
    provider = FakeProvider(scripted="It fell because orders fell.")
    out = await build_graph(provider).compile().ainvoke({"question": "How did sales do?"})
    assert out["answer"] == CAUSE_ANSWER_FALLBACK


async def test_a_clean_answer_is_not_flagged():
    provider = FakeProvider(scripted="Sofas fell.")
    out = await build_graph(provider).compile().ainvoke({"question": "How did sales do?"})
    assert out["cause_stripped"] == 0 and out["cause_draft"] == ""
