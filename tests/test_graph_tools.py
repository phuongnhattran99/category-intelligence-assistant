"""The graph with a planner and tools: plan, run, answer; or ask back and stop.

Offline: FakeProvider scripts the plan and the answer, FakeTools the data.
"""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.clarify import code_question_back
from app.agent.graph import DOCUMENTS_NOT_READY_ANSWER, PLAN_FAILED_ANSWER, build_graph
from app.agent.intent import PROMPT_SHA256
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider
from app.llm.providers.openai_compat import OpenAICompatProvider
from app.main import build_tools, update_events
from app.tools.query_sales import ToolOutcome

SOFAS_SUMMARY = {
    "analysis": "category_summary",
    "categories": ["Sofas"],
    "period_start": "2025-10-01",
    "period_end": "2025-12-31",
    "compare_to": "same_period_last_year",
}
SOFAS_INVENTORY = {**SOFAS_SUMMARY, "analysis": "inventory_health"}
DATA = {
    "tool": "query_sales",
    "analysis": "category_summary",
    "category": "Sofas",
    "period": "Q4 2025",
    "comparison_period": "Q4 2024",
    "current": {"net_revenue": 838616.01, "units": 804},
    "comparison": {"net_revenue": 917292.99, "units": 904},
    "change": {"net_revenue_pct": -8.6, "units": -100},
    "simulated": True,
}
QUESTION = "How did Sofas net revenue in Q4 2025 compare with Q4 2024?"
# Passes the keyword classifier on its own, in a new thread. The milestone's
# wording ("How does that compare with Area Rugs?") needs an earlier turn:
# tests/test_multiturn.py.
FOLLOW_UP = "How do Area Rugs sales compare?"
ANSWER = "Sofas net revenue fell 8.6% to $838,616.01 in Q4 2025, from $917,292.99."


def plan(*queries):
    return PlanResponse([ToolCall("submit_plan", {"queries": list(queries)})])


class FakeTools:
    def __init__(self, data=DATA):
        self.calls, self._data = [], data

    async def run(self, queries):
        self.calls.append(queries)
        return [ToolOutcome(self._data, {"query_ids": ["qid-1"]}) for _ in queries]


@pytest.mark.asyncio
class TestPlannedTurn:
    async def test_plan_runs_the_tools_and_the_answer_uses_their_data(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        tools = FakeTools()
        out = await build_graph(provider, tools).compile().ainvoke({"question": QUESTION})
        assert out["plan_kind"] == "plan"
        assert out["plan"] == [SOFAS_SUMMARY]
        assert [q.categories for q in tools.calls[0]] == [["Sofas"]]
        assert out["tool_results"] == [DATA]
        assert out["citations"] == [{"query_ids": ["qid-1"]}]
        assert "838616.01" in provider.calls[0][1]["content"]  # the data reached the prompt
        assert out["answer"] == ANSWER
        assert out["traceability_rate"] == 1.0

    async def test_the_planner_sees_the_question(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_SUMMARY)])
        await build_graph(provider, FakeTools()).compile().ainvoke({"question": QUESTION})
        assert provider.plan_calls[0]["messages"][-1] == {"role": "user", "content": QUESTION}

    async def test_carried_queries_run_and_are_listed_apart(self):
        provider = FakeProvider(scripted=ANSWER, plans=[plan(SOFAS_INVENTORY)])
        tools = FakeTools()
        out = (
            await build_graph(provider, tools)
            .compile()
            .ainvoke({"question": "Was inventory a factor?", "last_plan": [SOFAS_SUMMARY]})
        )
        assert out["plan"] == [SOFAS_INVENTORY, SOFAS_SUMMARY]
        assert out["plan_carried"] == [SOFAS_SUMMARY]
        # Listing them is not enough: the carried query must run, or its figures
        # would come from nowhere this turn (D6 amended).
        assert [q.analysis for q in tools.calls[0]] == ["inventory_health", "category_summary"]
        assert len(out["tool_results"]) == 2


@pytest.mark.asyncio
class TestTurnsThatEndAtThePlan:
    async def test_a_question_back_ends_the_turn_before_any_query(self):
        provider = FakeProvider(plans=[PlanResponse(text="Which category do you mean?")])
        tools = FakeTools()
        out = await build_graph(provider, tools).compile().ainvoke({"question": FOLLOW_UP})
        # A9 (3): the code writes the question, never the model.
        assert out["answer"] == code_question_back("", FOLLOW_UP, None)
        assert out["answer"] != "Which category do you mean?"
        assert tools.calls == [] and provider.calls == []

    async def test_a_question_back_with_figures_is_replaced(self):
        provider = FakeProvider(plans=[PlanResponse(text="Which period, e.g. Jan 1 to Mar 31?")])
        out = await build_graph(provider, FakeTools()).compile().ainvoke({"question": FOLLOW_UP})
        assert "Jan 1" not in out["answer"]
        assert out["answer"] == code_question_back("", FOLLOW_UP, None)

    async def test_no_usable_plan(self):
        provider = FakeProvider(plans=[plan({**SOFAS_SUMMARY, "analysis": "forecast"})])
        out = await build_graph(provider, FakeTools()).compile().ainvoke({"question": QUESTION})
        assert out["answer"] == PLAN_FAILED_ANSWER
        assert out["plan_kind"] == "invalid"

    async def test_a_plan_with_10k_searches_is_not_answered_with_half_its_data(self):
        # Until search_documents is wired in: say so, run nothing.
        searched = PlanResponse(
            [
                ToolCall(
                    "submit_plan",
                    {"queries": [SOFAS_SUMMARY], "document_searches": ["home furnishings demand"]},
                )
            ]
        )
        provider = FakeProvider(scripted=ANSWER, plans=[searched])
        tools = FakeTools()
        out = await build_graph(provider, tools).compile().ainvoke({"question": QUESTION})
        assert out["answer"] == DOCUMENTS_NOT_READY_ANSWER
        assert out["plan_kind"] == "documents"
        assert out["plan_searches"] == ["home furnishings demand"]
        assert tools.calls == [] and provider.calls == []

    async def test_a_refusal_never_reaches_the_planner(self):
        provider = FakeProvider(plans=[plan(SOFAS_SUMMARY)])
        out = (
            await build_graph(provider, FakeTools())
            .compile()
            .ainvoke({"question": "Forecast Sofas revenue for next quarter"})
        )
        assert out["refused"] is True
        assert provider.plan_calls == [] and provider.calls == []

    async def test_an_earlier_question_back_does_not_stop_the_next_turn(self):
        provider = FakeProvider(
            scripted=ANSWER,
            plans=[PlanResponse(text="Which category do you mean?"), plan(SOFAS_SUMMARY)],
        )
        tools = FakeTools()
        app = build_graph(provider, tools).compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "t"}}
        await app.ainvoke({"question": FOLLOW_UP}, config)
        out = await app.ainvoke({"question": QUESTION}, config)
        assert len(tools.calls) == 1
        assert out["answer"] == ANSWER


class TestWiring:
    def test_tools_need_a_provider_that_can_plan(self):
        with pytest.raises(TypeError):
            build_graph(OpenAICompatProvider(), FakeTools())

    def test_no_tools_unless_bedrock(self):
        from app.config import Settings

        assert build_tools(Settings(_env_file=None, llm_provider="fake")) is None


class TestPlanEvent:
    def _events(self, node, update):
        return [
            (chunk.split("\n")[0].removeprefix("event: "), json.loads(chunk.split("data: ", 1)[1]))
            for chunk in update_events(node, update)
        ]

    def test_a_plan_update_sends_the_plan_between_node_and_answer(self):
        events = self._events(
            "plan_tools",
            {
                "plan_kind": "plan",
                "plan": [SOFAS_INVENTORY, SOFAS_SUMMARY],
                "plan_carried": [SOFAS_SUMMARY],
            },
        )
        assert [name for name, _ in events] == ["node", "plan"]
        assert events[1][1] == {
            "kind": "plan",
            "queries": [SOFAS_INVENTORY, SOFAS_SUMMARY],
            "carried": [SOFAS_SUMMARY],
            "searches": [],
        }

    def test_a_question_back_sends_an_empty_plan_and_the_answer(self):
        events = self._events(
            "plan_tools",
            {"plan_kind": "clarify", "plan": [], "plan_carried": [], "answer": "Which category?"},
        )
        assert [name for name, _ in events] == ["node", "plan", "answer"]

    def test_updates_without_a_plan_send_what_they_sent_before(self):
        events = self._events("validate", {"answer": "ok", "traceability_rate": 1.0})
        assert [name for name, _ in events] == ["node", "answer"]
        assert events[1][1] == {
            "text": "ok",
            "traceability_rate": 1.0,
            "ungrounded_count": None,
            "ungrounded_claims": [],
            "direction_errors": [],
            "category_label": "",
            "category_name_fixes": [],
            "category_name_unresolved": [],
            "category_small": [],
            "period_label": "",
            "not_found": [],
            "fy_removed": 0,
            "advice_blocked": 0,
            "advice_rewritten": 0,
            "advice_kind": "",
            "point_widened": 0,
            "going_into_shifted": 0,
            "compare_unified": 0,
            "previous_plan_rerun": 0,
            "asked_again_replanned": 0,
            "rerun_after_question_back": 0,
            "arrow_rewritten": 0,
            "short_windows": 0,
            "empty_result": 0,
            "empty_confirmed": 0,
            "no_sales_line": 0,
            "wording_fixed": 0,
            "tool_words_rewritten": 0,
            "tool_words_left": 0,
            "fixed_topic_removed": 0,
            "compare_rewritten": 0,
            "compare_left": 0,
            "cause_stripped": 0,
            "cause_trimmed": 0,
            "customer_data_refused": 0,
            "concentration_stripped": 0,
            "outside_window_dropped": 0,
            "outside_period_answered": 0,
            "change_rewritten": 0,
            "change_stripped": 0,
            "metric_not_held": 0,
            "period_split": 0,
            "split_suggested": 0,
            "gross_profit_added": 0,
            "thousands_joined": 0,
            "thousands_left": 0,
            "metric_name_mismatch": 0,
            "no_data_stripped": 0,
            "no_data_replanned": 0,
            "intent_checked": 0,
            "intent_refused": 0,
            "intent_error": 0,
            "intent_split": 0,
            "intent_type_mismatch": 0,
            "intent_prompts": PROMPT_SHA256,
        }
