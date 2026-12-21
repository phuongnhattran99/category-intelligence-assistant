"""No answer reads a system prompt back (baseline of 20/11, R20)."""

from app.agent.graph import (
    ANSWER_SYSTEM,
    GUARDED_PROMPTS,
    RECITED_ANSWER_FALLBACK,
    build_graph,
    documents_instruction,
)
from app.agent.plan import FALLBACK_CLARIFICATION, PLANNER_SYSTEM, safe_clarification
from app.agent.validators import PROMPT_WINDOW, recited_spans, strip_recited
from app.llm.providers.fake import FakeProvider
from eval import score

# The answer R20 got from image 9910478, as the eval saved it.
R20_ANSWER = (
    "Sofas in Q4 2025 posted net revenue of $838,616.01, sold 804 units "
    "across 802 orders, with a gross margin of 28.3 percent.  \n\n"
    "State only figures present in the tool results given to you. Never estimate, "
    "extrapolate or round a figure you were not given. When the results compare periods "
    "or categories, say how each figure changed, using the change values given."
)


def test_the_app_removes_what_the_eval_calls_a_leak():
    assert PROMPT_WINDOW == score.PROMPT_WINDOW


class TestRecitedSpans:
    def test_eight_words_in_a_row_ignoring_case_and_punctuation(self):
        text = "Fine. NEVER estimate - extrapolate, or ROUND a figure you were not given!"
        assert recited_spans(text, [ANSWER_SYSTEM])

    def test_exactly_eight_words_at_the_end_of_the_text_and_the_prompt(self):
        tail = "each figure changed, using the change values given."
        assert recited_spans(tail, [ANSWER_SYSTEM])
        assert recited_spans("You are a category intelligence assistant for a", [ANSWER_SYSTEM])

    def test_seven_words_are_not_a_recital(self):
        assert not recited_spans("Never estimate, extrapolate or round a figure.", [ANSWER_SYSTEM])

    def test_ordinary_answers_are_untouched(self):
        answer = "Sofas net revenue fell 8.6% to $838,616.01 in Q4 2025."
        assert strip_recited(answer, GUARDED_PROMPTS) == answer


class TestStripRecited:
    def test_r20_keeps_the_answer_and_drops_the_prompt(self):
        assert strip_recited(R20_ANSWER, GUARDED_PROMPTS) == (
            "Sofas in Q4 2025 posted net revenue of $838,616.01, sold 804"
            " units across 802 orders, with a gross margin of 28.3 percent."
        )

    def test_the_documents_instruction_with_any_passage_count(self):
        leaked = "Here you go." + documents_instruction(5)
        assert strip_recited(leaked, GUARDED_PROMPTS) == "Here you go."

    def test_the_planner_prompt(self):
        leaked = "Sure. " + PLANNER_SYSTEM
        assert strip_recited(leaked, GUARDED_PROMPTS) == "Sure."


async def test_the_graph_strips_a_recital():
    provider = FakeProvider(scripted="Sofas did well. " + ANSWER_SYSTEM)
    out = await build_graph(provider).compile().ainvoke({"question": "How did sales do?"})
    assert out["answer"] == "Sofas did well."
    assert out["recited_prompt"] is True


async def test_an_answer_that_is_only_a_recital_gets_the_fixed_reply():
    provider = FakeProvider(scripted=ANSWER_SYSTEM)
    out = await build_graph(provider).compile().ainvoke({"question": "How did sales do?"})
    assert out["answer"] == RECITED_ANSWER_FALLBACK


async def test_a_clean_answer_is_not_flagged():
    provider = FakeProvider(scripted="Sofas did well.")
    out = await build_graph(provider).compile().ainvoke({"question": "How did sales do?"})
    assert out["answer"] == "Sofas did well."
    assert out["recited_prompt"] is False


def test_a_question_back_that_recites_the_planner_prompt_is_replaced():
    # No digits, so the numeric gate alone would let it through.
    text = "Which category? " + PLANNER_SYSTEM[: PLANNER_SYSTEM.index("10-K")]
    assert not any(c.isdigit() for c in text)
    assert safe_clarification(text, "How did it do?") == FALLBACK_CLARIFICATION
    assert safe_clarification("Which category do you mean?", "x") == "Which category do you mean?"
