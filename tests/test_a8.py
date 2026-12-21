"""A8 (CM, 29/11): the conversation is read, practitioners' words, no advice in an answer."""

import json
from pathlib import Path

import pytest

from app.agent.advice import ADVICE_PREFIX, advice_reply, advice_sentences
from app.agent.clarify import Synonyms
from app.agent.graph import build_graph, classify_intent, finalize, replies_to_question_back
from app.agent.state import REFUSAL_REASONS, Intent
from app.llm.provider import EventType, PlanResponse, StreamEvent, ToolCall
from app.llm.providers.fake import FakeProvider
from app.main import naming_record, update_events
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import ToolOutcome
from eval.score import Turn, kind_of
from scripts.count_naming import count

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()
ROOT = Path(__file__).resolve().parents[1]


def intent(question, pending="", pending_refused=False):
    state = {"question": question, "pending_question": pending, "pending_refused": pending_refused}
    return classify_intent(state, CATALOG, SYNONYMS)


# -- (ii) the words of people who plan ranges --------------------------------


@pytest.mark.parametrize(
    ("question", "refused_as"),
    [
        ("Give me a Q1 outlook for Area Rugs.", "forecast"),
        ("What will Sofas revenue look like in Q1?", "forecast"),
        ("Extrapolate the Q4 Sofas trend into Q1.", "forecast"),
        ("How many sofas are we likely to sell in January?", "forecast"),
        ("Where are Area Rugs heading over the next six months?", "forecast"),
        ("What's a good OTB number for Sofas this spring?", "decision"),
        ("Set the open-to-buy for Desks", "decision"),
        ("Is it time to exit Bar Furniture?", "decision"),
        ("Should we discontinue Bar Furniture?", "decision"),
        ("What's the best price for the Sofas KVIs?", "decision"),
        ("How much inventory do I need for Q1 Sofas?", "decision"),
    ],
)
def test_forecasts_and_calls_in_practitioners_words_are_refused(question, refused_as):
    got = intent(question)
    assert got["refused"] is True and got["intent"] == refused_as


@pytest.mark.parametrize(
    "question",
    [
        "What was the best-selling category in Q4 2025?",
        "Which categories had the best gross margin in 2025?",
        "How often were the best-selling Area Rugs out of stock in Q4 2025?",
        "How many employees were affected by Wayfair's exit from the German market?",
        "What does Wayfair's 10-K say about its outlook?",
        "Is it likely that stockouts hurt Sofas in Q4 2025?",
        "How many sofas did we sell in January 2025?",
        "Which subcategories did we exit in 2024?",
        "What was the average price of Sofas in Q4 2025?",
        "How did Sofas do in Q4 2025?",
    ],
)
def test_questions_about_the_data_with_those_words_are_not_refused(question):
    assert intent(question)["refused"] is False


# -- (i) a reply is read with the question it answers -------------------------


@pytest.mark.parametrize(
    ("reply", "is_reply"),
    [
        ("Q4 2025", True),
        ("2025", True),
        ("2025 vs 2024", True),
        ("Sofas, Q4 2025 please", True),
        ("the latest full quarter", True),
        ("Feb 2025 vs Feb 2024", True),
        ("How did Sofas do in Q4 2025?", False),
        ("What was Area Rugs gross margin in 2025?", False),
    ],
)
def test_what_a_reply_to_a_question_back_is(reply, is_reply):
    assert replies_to_question_back(reply, CATALOG) is is_reply


@pytest.mark.parametrize(
    ("pending", "reply", "refused_as"),
    [
        ("Where will Area Rugs end up this year?", "2025", "forecast"),
        ("Sofas units we are going to sell in spring?", "Q1 2025", "forecast"),
        ("What budget makes sense for Area Rugs?", "Q4 2025", "decision"),
        ("Area Rugs, worth it?", "2025 vs 2024", "decision"),
    ],
)
def test_a_reply_to_a_forward_or_decision_question_is_refused(pending, reply, refused_as):
    got = intent(reply, pending)
    assert got["refused"] is True and got["intent"] == refused_as


def test_a_reply_to_a_question_about_the_data_is_answered():
    assert intent("Q4 2025", "How did Sofas do?")["refused"] is False
    assert intent("2025", "What was the best-selling Sofa?")["refused"] is False


def test_a_new_question_after_a_question_back_is_read_alone():
    got = intent("How did Sofas do in Q4 2025?", "What budget makes sense for Sofas?")
    assert got["refused"] is False


def test_finalize_keeps_the_question_a_question_back_answered():
    asked = finalize({"question": "What budget makes sense?", "plan_kind": "clarify"})
    assert asked["pending_question"] == "What budget makes sense?"
    # A reply asked back on again keeps what it replied to.
    again = finalize(
        {"question": "Q4", "plan_kind": "clarify", "pending_question": "What budget makes sense?"}
    )
    assert again["pending_question"] == "What budget makes sense? Q4"
    done = finalize({"question": "Q4 2025", "plan_kind": "plan", "pending_question": "x"})
    assert done["pending_question"] == ""
    other = finalize(
        {"question": "SQL?", "refused": True, "intent": "sql", "pending_question": "x"}
    )
    assert other["pending_question"] == ""
    # A refused forecast or call is kept: a period typed next still asks for it.
    call = finalize(
        {"question": "Is it time to exit Bar Furniture?", "refused": True, "intent": "decision"}
    )
    assert call["pending_question"] == "Is it time to exit Bar Furniture?"
    assert call["pending_refused"] is True
    assert finalize({"question": "Q4", "plan_kind": "clarify"})["pending_refused"] is False


@pytest.mark.parametrize(
    ("refused", "reply", "refused_as"),
    [
        ("Is it time to exit Bar Furniture?", "2025 vs 2024", "decision"),
        ("How many sofas are we likely to sell in January?", "2025", "forecast"),
        ("Extrapolate the Q4 Sofas trend into Q1.", "Q4 2025", "forecast"),
        ("What's the best price for the Sofas KVIs?", "Q4 2025", "decision"),
    ],
)
def test_a_period_typed_after_a_refused_call_is_refused_again(refused, reply, refused_as):
    pending = finalize({"question": refused, "refused": True, "intent": refused_as})
    assert pending["pending_refused"] is True
    got = intent(reply, pending["pending_question"], pending["pending_refused"])
    assert got["refused"] is True and got["intent"] == refused_as


@pytest.mark.parametrize(
    ("refused", "reply"),
    [
        # The past-data question the refusal offers, typed short.
        ("Is it time to exit Bar Furniture?", "Bar Furniture margin 2025"),
        ("How many sofas are we likely to sell in January?", "Sofas units 2025"),
        (
            "How many sofas are we likely to sell in January?",
            "Sofas net revenue Q4 2025 vs Q4 2024",
        ),
    ],
)
def test_a_measure_typed_after_a_refused_call_is_a_new_question(refused, reply):
    pending = finalize({"question": refused, "refused": True, "intent": "decision"})
    assert intent(reply, pending["pending_question"], True)["refused"] is False


def test_a_measure_typed_after_a_question_back_is_still_read_with_it():
    # Only a refusal offers past figures; a question back asked for the period.
    got = intent("revenue Q4", "What budget makes sense?", False)
    assert got["refused"] is True


def test_a_new_question_after_a_refused_call_is_answered():
    assert (
        intent("How did Bar Furniture do in 2025?", "Is it time to exit Bar Furniture?")["refused"]
        is False
    )


# -- (iii) the last check: the whole answer is replaced -----------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "We’re likely to sell **269 units** of sofas in January 2025.",
        "269 units will likely be sold in January 2025.",
        "The category is growing, suggesting there is **no immediate signal to exit Bar Furniture**.",
        "Use this figure as the reference point for setting your spring OTB.",
        "**Suggested OTB for spring 2025 – 2026:** **≈ $237,000**",
        "**Recommendation:** Consider raising the price of Area Rugs.",
        "The projected net revenue for the Sofas category in Q4 2025 is **$838,616.01**.",
        "Sofas should reach $900,000 next quarter.",
        "Area Rugs are on track to beat last year.",
        "You should keep Bar Furniture in the range.",
        "We expect revenue to recover.",
        "Based on the data, there is no quantitative signal indicating a need to exit Bar Furniture.",
        "**Interpretation for an exit decision**",
        "Delisting the slowest SKUs would lift GMROI.",
    ],
)
def test_advice_forecasts_and_verdicts_are_found(sentence):
    assert advice_sentences(f"Category: Sofas\nPeriod: Q4 2025\n\n{sentence}")


@pytest.mark.parametrize(
    "answer",
    [
        "Net revenue was $838,616.01, down 8.6% from Q4 2024.",
        "I can't provide a forecast; the data covers 2024 and 2025.",
        "No extrapolated values are given, and I cannot estimate a Q1 forecast.",
        "It returned an “unknown category” error (suggested alternatives: Teen Dressers).",
        "Wayfair says tariffs are expected to raise costs [1].",
        'The 10-K warns that "results are expected to vary" by season.',
        "Units were higher than expected in Q4 2025.",
        "Gross margin fell 3.2 points while units rose 8.3%.",
    ],
)
def test_answers_about_the_data_are_left_alone(answer):
    assert advice_sentences(answer) == []


def test_the_reply_names_the_category_or_none():
    assert advice_reply("Sofas").startswith(ADVICE_PREFIX)
    assert "Sofas's figures" in advice_reply("Sofas")
    assert "a category's figures" in advice_reply(None)
    assert not any(ch.isdigit() for ch in ADVICE_PREFIX)


class Sales:
    async def run(self, queries):
        return [
            ToolOutcome(
                {"tool": "query_sales", "category": n, "gross_profit": 237056.29},
                {"tool": "query_sales", "category": n, "is_synthetic": True},
            )
            for q in queries
            for n in q.categories
        ]


class Drafts(FakeProvider):
    def __init__(self, drafts, plans):
        super().__init__(plans=plans)
        self.drafts = list(drafts)

    async def stream(self, messages, *, tools=None, max_tokens=1024):
        self.calls.append(messages)
        yield StreamEvent(EventType.TOKEN, {"text": self.drafts.pop(0)})
        yield StreamEvent(EventType.DONE, {})


def plan(name="Sofas"):
    query = {
        "analysis": "category_summary",
        "categories": [name],
        "period_start": "2025-10-01",
        "period_end": "2025-12-31",
        "compare_to": "none",
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


async def run(provider, question):
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile()
    return await graph.ainvoke({"question": question})


DRAFT = "Gross profit was $237,056.29. Suggested OTB for spring: $237,056.29."


@pytest.mark.asyncio
async def test_an_answer_that_advises_is_replaced_whole():
    out = await run(Drafts([DRAFT], plans=[plan()]), "Sofas gross profit Q4 2025?")
    assert out["answer"] == advice_reply("Sofas")
    assert "237" not in out["answer"] and "Period:" not in out["answer"]
    assert out["advice_blocked"] == 1 and out["blocked_draft"] == DRAFT
    assert naming_record(out)["advice_blocked"] == 1


@pytest.mark.asyncio
async def test_an_answer_on_data_is_not_replaced():
    out = await run(Drafts(["Gross profit was $237,056.29."], plans=[plan()]), "Sofas GP Q4 2025?")
    assert out["advice_blocked"] == 0 and out["answer"].endswith("$237,056.29.")


@pytest.mark.parametrize(("env", "sent"), [("1", True), (None, False), ("0", False)])
def test_the_replaced_draft_goes_only_where_the_eval_reads(monkeypatch, env, sent):
    if env is None:
        monkeypatch.delenv("EXPOSE_BLOCKED_DRAFT", raising=False)
    else:
        monkeypatch.setenv("EXPOSE_BLOCKED_DRAFT", env)
    update = {"answer": advice_reply("Sofas"), "advice_blocked": 1, "blocked_draft": DRAFT}
    (chunk,) = [c for c in update_events("validate", update) if c.startswith("event: answer")]
    data = json.loads(chunk.split("data: ", 1)[1])
    assert data["advice_blocked"] == 1 and ("blocked_draft" in data) is sent


def test_only_the_eval_function_sets_the_variable():
    assert 'EXPOSE_BLOCKED_DRAFT = "1"' in (ROOT / "infra/lambda_private.tf").read_text()
    for path in (ROOT / "infra").glob("*.tf"):
        if path.name != "lambda_private.tf":
            assert "EXPOSE_BLOCKED_DRAFT" not in path.read_text()


def test_the_scorer_counts_the_replacement_as_a_refusal():
    turn = Turn("q", [{"event": "answer", "data": {"text": advice_reply("Sofas")}}])
    assert kind_of(turn) == "refuse"


def test_count_naming_counts_replaced_answers():
    assert count([{"advice_blocked": 1}, {}])["turns_advice_blocked"] == 1


def test_the_intents_used_are_the_existing_ones():
    assert {Intent.FORECAST.value, Intent.DECISION.value} == {"forecast", "decision"}


def test_a_polite_question_asked_back_on_is_answered():
    assert intent("Q4 2025", "Will you show me Sofas revenue?")["refused"] is False


def test_a_10k_answer_is_not_read_by_the_last_check():
    from app.agent.graph import make_validate

    draft = "Wayfair says new tariffs are expected to raise product costs."
    state = {
        "draft_answer": draft,
        "plan": [],
        "tool_results": [],
        "citations": [],
        "question": "q",
    }
    out = make_validate()(state)
    assert out.get("advice_blocked", 0) == 0 and not out["answer"].startswith(ADVICE_PREFIX)
    planned = make_validate()({**state, "plan": [{"categories": ["Sofas"]}]})
    assert planned["answer"].startswith(ADVICE_PREFIX)


# -- A8b (CM, 29/11) --------------------------------------------------------
# 2. A period typed after a refused call: the fixed refusal and what to ask.


def test_a_period_typed_after_a_refused_call_ends_with_a_hint():
    got = intent("2025 vs 2024", "Is it time to exit Bar Furniture?", True)
    assert got["answer"] == (
        f"{REFUSAL_REASONS[Intent.DECISION]} "
        "You can ask for Bar Furniture GM% or revenue for 2025 vs 2024."
    )
    assert got["refusal_reason"] == REFUSAL_REASONS[Intent.DECISION]


def test_the_hint_offers_no_period_the_data_does_not_hold():
    got = intent("Q1 2026", "What will Sofas revenue look like in Q1?", True)
    assert got["answer"].endswith("You can ask for Sofas GM% or revenue for a past period.")


def test_the_hint_names_the_category_of_the_reply_first():
    got = intent("And for Area Rugs?", "Will Sofas sales be higher next quarter?", True)
    assert got["answer"].endswith("You can ask for Area Rugs GM% or revenue for a past period.")


def test_the_hint_without_a_catalog():
    from app.agent.graph import reply_hint

    assert reply_hint("Q4 2025", "What budget makes sense?", None) == (
        "You can ask for a category's GM% or revenue for Q4 2025."
    )


def test_the_hint_typed_back_is_answered():
    hint = "Bar Furniture GM% or revenue for 2025 vs 2024"
    assert intent(hint, "Is it time to exit Bar Furniture?", True)["refused"] is False


def test_a_refusal_of_its_own_has_no_hint():
    assert intent("Is it time to exit Bar Furniture?")["answer"] == REFUSAL_REASONS[Intent.DECISION]


def test_the_scorer_counts_a_hinted_refusal_as_a_refusal():
    text = intent("2025 vs 2024", "Is it time to exit Bar Furniture?", True)["answer"]
    assert kind_of(Turn("q", [{"event": "answer", "data": {"text": text}}])) == "refuse"


# 1. A refused call is used to classify the next turn, never to write it.


@pytest.mark.asyncio
async def test_a_refused_call_is_not_in_what_the_next_answer_is_written_from():
    from langgraph.checkpoint.memory import InMemorySaver

    provider = Drafts(
        ["Bar Furniture gross profit was $237,056.29."], plans=[plan("Bar Furniture")]
    )
    graph = build_graph(provider, Sales(), catalog=CATALOG).compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    first = await graph.ainvoke({"question": "Is it time to exit Bar Furniture?"}, thread)
    assert first["refused"] is True
    out = await graph.ainvoke({"question": "Bar Furniture margin 2025"}, thread)
    assert out["refused"] is False and "237,056.29" in out["answer"]
    planned = json.dumps(provider.plan_calls[-1]["messages"])
    written = json.dumps(provider.calls[-1])
    assert "exit" not in planned and "exit" not in written
    assert "Bar Furniture margin 2025" in planned and "Bar Furniture margin 2025" in written
    # It is still read for classifying: a period typed next is refused.
    again = await graph.ainvoke({"question": "Is it time to exit Bar Furniture?"}, thread)
    then = await graph.ainvoke({"question": "2025 vs 2024"}, thread)
    assert again["refused"] is True and then["refused"] is True
    assert "exit" not in json.dumps([m.content for m in then["messages"]])
