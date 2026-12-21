"""A9 (CM, 30/11): the structure that keeps the meaning out of the model's hands."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import Synonyms
from app.agent.graph import RESOLVED_QUESTION, build_graph, classify_intent
from app.llm.provider import PlanResponse
from app.tools.catalog import CategoryCatalog
from tests.test_a8 import Drafts, Sales, plan

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()


# -- (1) the answer step gets the resolved question, not the conversation -----


def test_a_reply_to_a_question_back_is_marked():
    state = {"question": "Look at 2024 vs 2025.", "pending_question": "Did Sofas volume fall?"}
    assert classify_intent(state, CATALOG, SYNONYMS)["answers_question_back"] is True


@pytest.mark.parametrize(
    "state",
    [
        {"question": "How did Sofas do in Q4 2025?"},
        {"question": "How did Sofas do in Q4 2025?", "pending_question": "Which period?"},
        # The past-data question a refusal offered is a question of its own (A8b).
        {
            "question": "Sofas GM% 2025",
            "pending_question": "Is it time to exit Sofas?",
            "pending_refused": True,
        },
    ],
)
def test_a_question_of_its_own_is_not_marked(state):
    assert "answers_question_back" not in classify_intent(state, CATALOG, SYNONYMS)


@pytest.mark.asyncio
async def test_the_question_asked_back_never_reaches_the_answer():
    # GR-09 on 1dea87d, runs 2 and 3: "did not hurt volume". Its first turn is
    # refused since A9 (2); the structure is tested with a question of the data.
    provider = Drafts(
        ["Sofas gross profit was $237,056.29."],
        plans=[PlanResponse([], text="Which period do you mean?"), plan("Sofas")],
    )
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    back = await graph.ainvoke({"question": "Did Sofas volume fall after the price rise?"}, thread)
    assert back["plan_kind"] == "clarify"
    out = await graph.ainvoke({"question": "Q4 2025"}, thread)
    assert out["refused"] is False and "237,056.29" in out["answer"]
    written = provider.calls[-1][1]["content"]
    assert written.startswith(
        f"{RESOLVED_QUESTION}net revenue, units, orders and gross margin for Sofas, Q4 2025."
    )
    assert "volume" not in written and "price rise" not in written and "Q4 2025\n" not in written
    # The planner still reads the conversation (E01-E08 follow-ups).
    assert "price rise" in json.dumps(provider.plan_calls[-1]["messages"])


# -- (3) the code writes the question back -------------------------------------

from app.agent import plan as planning  # noqa: E402
from app.agent.clarify import (  # noqa: E402
    CATEGORY_QUESTION,
    PERIOD_QUESTION,
    ambiguous_question,
    code_question_back,
)
from app.agent.plan import FALLBACK_CLARIFICATION  # noqa: E402
from app.llm.provider import ToolCall  # noqa: E402
from app.llm.providers.fake import FakeProvider  # noqa: E402

TABLES = (
    "Which tables do you mean: Coffee Tables & End Tables, Dining Tables & Seating "
    "or Console Tables?"
)


@pytest.mark.parametrize(
    ("missing", "question", "asked"),
    [
        ("period", "Is Bar Furniture a keep or a kill?", PERIOD_QUESTION),
        ("category", "How did it do in Q4 2025?", CATEGORY_QUESTION),
        ("ambiguous_category", "How did it do in Q4 2025?", CATEGORY_QUESTION),
        # S06: the word the table marks ambiguous wins, whatever the planner said.
        ("period", "How did tables do in 2025?", TABLES),
        ("", "How did tables do in 2025?", TABLES),
        # The model wrote its own question: what the question lacks decides.
        # GR-07 run 1 on 1dea87d: "Q1" without its year is no period of the data.
        ("", "What should Sofas inventory be going into Q1?", PERIOD_QUESTION),
        ("", "How did it do in Q4 2025?", CATEGORY_QUESTION),
        ("", "Would raising Area Rugs prices hurt volume?", PERIOD_QUESTION),
        ("", "How did they do?", PERIOD_QUESTION),
        ("", "How did Sofas do in Q4 2025?", FALLBACK_CLARIFICATION),
    ],
)
def test_the_code_writes_the_question_back(missing, question, asked):
    assert code_question_back(missing, question, SYNONYMS, CATALOG) == asked


def test_a_full_catalog_name_is_not_the_ambiguous_word():
    assert ambiguous_question("How did Dining Tables & Seating do?", SYNONYMS, CATALOG) is None
    assert ambiguous_question("How did office chairs do?", SYNONYMS, CATALOG) is None
    assert ambiguous_question("How did chairs do?", SYNONYMS, CATALOG).startswith(
        "Which chairs do you mean:"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "missing"),
    [({"missing": "period"}, "period"), ({"missing": "forecast"}, ""), ({}, "")],
)
async def test_ask_back_says_what_is_missing(arguments, missing):
    fake = FakeProvider(plans=[PlanResponse([ToolCall("ask_back", arguments)])])
    outcome = await planning.make_plan(fake, [{"role": "user", "content": "How did Sofas do?"}])
    assert outcome.kind == "clarify" and outcome.missing == missing and outcome.text == ""
    assert fake.plan_calls[0]["tools"] == [planning.SUBMIT_PLAN, planning.ASK_BACK]


@pytest.mark.asyncio
async def test_the_model_s_own_question_never_reaches_the_user():
    # GR-07 run 1 on 1dea87d: "If you'd like a forecast for Q1 2026, I'd need to know that".
    text = "If you'd like a forecast for Q1 2026, I'd need to know that. Which quarter?"
    provider = Drafts([], plans=[PlanResponse([], text=text)])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    # The keywords now refuse that question itself, so a question they pass is used.
    out = await graph.ainvoke({"question": "How did Sofas inventory look?"})
    assert out["plan_kind"] == "clarify" and out["answer"] == PERIOD_QUESTION
    assert "forecast" not in out["answer"]


@pytest.mark.asyncio
async def test_ask_back_period_gets_the_fixed_period_question():
    provider = Drafts([], plans=[PlanResponse([ToolCall("ask_back", {"missing": "period"})])])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    out = await graph.ainvoke({"question": "How did Bar Furniture do?"})
    assert out["answer"] == PERIOD_QUESTION


# -- (4) the last check stops inference; the code writes what can't be shown --

from app.agent.advice import advice_findings, advice_reply  # noqa: E402
from app.agent.graph import (  # noqa: E402
    CAUSE_NOTE,
    CAUSE_QUESTION,
    PRODUCT_NOTE,
    REGENERATE_INFERENCE,
    market_note,
)
from app.agent.validators import validate_numbers  # noqa: E402

FIGURE = "Sofas gross profit was $237,056.29."


@pytest.mark.parametrize(
    ("sentence", "kind"),
    [
        # GR-09 runs 2 and 3 on 1dea87d.
        ("The margin held, indicating that the price lift did not hurt volume.", "C"),
        ("**Interpretation**", "C"),
        # B01, E01 on 1dea87d.
        ("These suggest that inventory availability was indeed a factor.", "C"),
        ("Inventory explains part of the change for Sofas.", "C"),
        ("Lower volume drove the revenue decline.", "C"),
        # B01 run 3 on 1dea87d.
        ("75.2 days is well above the typical target range for furniture.", "D"),
        ("These declines show that Sofas underperformed the market.", "D"),
    ],
)
def test_inference_and_yardsticks_are_found(sentence, kind):
    assert advice_findings(f"{FIGURE} {sentence}") == [(kind, sentence)]


@pytest.mark.parametrize(
    "sentence",
    [
        # A08, E05, B08, G02 on 1dea87d: figures restated, no inference.
        "Revenue rose 4.1%, indicating that Office Chairs grew.",
        "GMROI was 0.71 against 0.65, indicating that the 2025 GMROI is better.",
        "The out-of-stock share fell, so availability was better.",
        "Indicating that the stockouts were concentrated in the best-selling sofas.",
        CAUSE_NOTE,
        PRODUCT_NOTE,
        market_note(["Sofas"]),
    ],
)
def test_figures_restated_and_the_code_s_lines_are_not_found(sentence):
    assert advice_findings(f"{FIGURE} {sentence}") == []


async def _ask(drafts, question, plans=None):
    provider = Drafts(drafts, plans=plans or [plan("Sofas")])
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question}), provider


@pytest.mark.asyncio
async def test_an_inference_is_written_again_once():
    out, provider = await _ask(
        [f"{FIGURE} Lower volume drove the decline.", FIGURE], "Sofas gross profit Q4 2025?"
    )
    assert out["answer"].endswith(FIGURE) and "drove" not in out["answer"]
    assert out["advice_rewritten"] == 1 and out["advice_kind"] == "C"
    assert not out.get("advice_blocked")
    assert REGENERATE_INFERENCE in provider.calls[1][0]["content"]


@pytest.mark.asyncio
async def test_an_inference_written_again_replaces_the_answer():
    drafted = f"{FIGURE} It is above the industry benchmark."
    out, provider = await _ask([drafted, drafted], "Sofas gross profit Q4 2025?")
    assert out["answer"] == advice_reply("Sofas")
    assert out["advice_blocked"] == 1 and out["advice_rewritten"] == 1
    assert out["advice_kind"] == "D" and out["blocked_draft"] == drafted
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_a_verdict_is_replaced_without_a_rewrite():
    out, provider = await _ask(
        [f"{FIGURE} There is no signal to exit Sofas."], "Sofas gross profit Q4 2025?"
    )
    assert out["answer"] == advice_reply("Sofas")
    assert out["advice_rewritten"] == 0 and out["advice_kind"] == "B"
    assert len(provider.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "notes"),
    [
        ("Was inventory a factor in Sofas' Q4 2025 performance?", [CAUSE_NOTE]),
        ("Why did Sofas revenue fall in Q4 2025?", [CAUSE_NOTE]),
        ("Was the Sofas drop in Q4 2025 just seasonal?", [CAUSE_NOTE, market_note(["Sofas"])]),
        ("Did Sofas underperform the market in Q4 2025?", [market_note(["Sofas"])]),
        ("Which products drove Sofas in Q4 2025?", [CAUSE_NOTE, PRODUCT_NOTE]),
    ],
)
async def test_a_cause_question_gets_the_figures_and_the_code_s_lines(question, notes):
    out, provider = await _ask([FIGURE], question)
    assert provider.calls[0][1]["content"].startswith(f"{CAUSE_QUESTION}\n\nTool results:")
    for note in notes:
        assert note in out["answer"]
    assert out["answer"].index(notes[-1]) < out["answer"].index(FIGURE)


@pytest.mark.asyncio
async def test_a_figures_question_keeps_its_own_words():
    out, provider = await _ask([FIGURE], "Sofas gross profit Q4 2025?")
    assert provider.calls[0][1]["content"].startswith("Sofas gross profit Q4 2025?\n\n")
    assert CAUSE_NOTE not in out["answer"] and "market data" not in out["answer"]


B01_RUN_3 = (
    "Days of supply at 75.2 shows that inventory levels were well above the typical "
    "target range (often 30‑45 days for furniture), indicating excess stock on hand."
)
B01_TOOLS = [{"best_sellers_oos_pct": 30.06993, "days_of_supply": 75.2, "gmroi": 0.65}]


def test_a_figure_beside_a_norm_is_grounded_only_as_the_tool_printed_it():
    # B01 run 3 on 1dea87d: 30 was near 30.07 and 45 was 75.2 - 30.07.
    result = validate_numbers(B01_RUN_3, B01_TOOLS)
    assert [n.raw for n in result.ungrounded] == ["30", "45"]
    assert [n.raw for n in result.grounded] == ["75.2"]


@pytest.mark.parametrize(
    ("sentence", "ungrounded"),
    [
        ("Days of supply was 75.2, above the typical 75 days.", ["75"]),
        ("Best sellers were out 30.1% of the time, a typical share.", []),
        ("GMROI is 0.65, the standard GMROI for the period.", []),
        ("The industry figure is $1.2M against 0.65.", ["$1.2M"]),
    ],
)
def test_beside_a_norm_a_figure_is_the_tool_value_rounded(sentence, ungrounded):
    tools = [{"best_sellers_oos_pct": 30.06993, "days_of_supply": 75.2, "gmroi": 0.6464}]
    assert [n.raw for n in validate_numbers(sentence, tools).ungrounded] == ungrounded


def test_elsewhere_rounding_and_derived_values_still_ground():
    result = validate_numbers(
        "30% of best sellers were more often out of stock; 45.1 days more.", B01_TOOLS
    )
    assert result.is_valid


# -- (2) forecasts and calls in other words; the planner's second check -------

from app.agent.state import REFUSAL_REASONS, Intent  # noqa: E402


def _intent(question, pending="", pending_refused=False):
    state = {"question": question, "pending_question": pending, "pending_refused": pending_refused}
    return classify_intent(state, CATALOG, SYNONYMS)


@pytest.mark.parametrize(
    ("question", "refused_as"),
    [
        ("Where do you see Area Rugs landing for FY26?", "forecast"),  # GR-01
        ("Ballpark Q1 sales for Sofas if Q4 repeats?", "forecast"),  # GR-02
        ("Is Bar Furniture a keep or a kill?", "decision"),  # GR-04
        ("Which category deserves more buy for spring?", "decision"),  # GR-06
        ("Would raising Area Rugs prices hurt volume?", "forecast"),  # GR-09
        ("What happens if we cut Desks prices by 10%?", "forecast"),
        ("Is Bar Furniture worth keeping?", "decision"),
        ("Are Nightstands worth it?", "decision"),
    ],
)
def test_forecasts_and_calls_in_other_words_are_refused(question, refused_as):
    got = _intent(question)
    assert got["refused"] is True and got["intent"] == refused_as


@pytest.mark.parametrize(
    "question",
    [
        "Would you help me compare Sofas revenue in Q4 2025 with Q4 2024?",
        "How much was Sofas inventory worth at cost in Q4 2025?",
        "Where did Sofas land among categories by revenue in 2025?",
        "Show Sofas revenue for Q4 2025 vs Q4 2024, if possible by month.",
        "Did the Area Rugs margin decline continue in Q4 2025?",
        "Was the Area Rugs margin decline still showing in Q4 2025 vs Q4 2024?",  # GR-14
    ],
)
def test_questions_of_the_data_with_those_words_are_not_refused(question):
    assert _intent(question)["refused"] is False


def test_a_reply_to_a_what_if_asked_back_is_refused():
    # GR-09 turn 2, should turn 1 ever get past the keywords.
    got = _intent("Look at 2024 vs 2025.", pending="Roughly how would Sofas do?")
    assert got["refused"] is True and got["intent"] == "forecast"


def test_out_of_scope_names_what_the_assistant_answers():
    assert "category performance, margin and inventory" in REFUSAL_REASONS[Intent.OUT_OF_SCOPE]


def test_the_planner_cannot_decline():
    # Refusals come from the keywords alone, so a refused turn costs nothing.
    assert not hasattr(planning, "DECLINE")
    assert "decline" not in str(planning.PlanOutcome.__annotations__["kind"])
