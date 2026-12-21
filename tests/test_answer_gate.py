"""An empty answer must not pass the gate as a perfect one.

An answer with no figures scores traceability 1.0 (0/0), so before this gate a
blank reply went straight to the reader. Offline, against a scripted provider.
"""

import pytest

from app.agent.graph import EMPTY_ANSWER_FALLBACK, build_graph
from app.llm.provider import EventType, StreamEvent
from app.llm.providers.fake import FakeProvider


class Sequence(FakeProvider):
    """Returns the scripted answers in order; the last one repeats."""

    def __init__(self, *answers):
        super().__init__()
        self._answers = list(answers)

    async def stream(self, messages, *, tools=None, max_tokens=1024):
        self.calls.append(messages)
        text = self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]
        if text:
            yield StreamEvent(EventType.TOKEN, {"text": text})
        yield StreamEvent(EventType.DONE, {})


QUESTION = {
    "question": "Why did revenue decline?",
    "tool_results": [{"revenue": 45231}],
}


@pytest.mark.asyncio
class TestEmptyAnswerGate:
    @pytest.mark.parametrize("blank", ["", "   \n "])
    async def test_blank_twice_ends_with_a_plain_apology(self, blank):
        provider = Sequence(blank)
        out = await build_graph(provider).compile().ainvoke(QUESTION)
        assert out["answer"] == EMPTY_ANSWER_FALLBACK
        assert out["is_complete"] is True
        assert len(provider.calls) == 2, "expected exactly one regeneration"

    async def test_the_retry_says_the_answer_was_empty(self):
        provider = Sequence("", "Revenue was 45231.")
        await build_graph(provider).compile().ainvoke(QUESTION)
        retry_system = provider.calls[1][0]["content"]
        assert "was empty" in retry_system
        assert "not in the tool results" not in retry_system

    async def test_blank_then_grounded_ships_the_grounded_answer(self):
        provider = Sequence("", "Revenue was 45231.")
        out = await build_graph(provider).compile().ainvoke(QUESTION)
        assert out["answer"] == "Revenue was 45231."
        assert out["traceability_rate"] == 1.0

    async def test_an_ungrounded_retry_still_names_the_figures(self):
        provider = Sequence("Revenue was 99999.")
        await build_graph(provider).compile().ainvoke(QUESTION)
        assert "not in the tool results" in provider.calls[1][0]["content"]
        assert "was empty" not in provider.calls[1][0]["content"]

    async def test_a_short_real_answer_is_not_blank(self):
        provider = Sequence("No data available.")
        out = await build_graph(provider).compile().ainvoke(QUESTION)
        assert out["answer"] == "No data available."
        assert len(provider.calls) == 1
