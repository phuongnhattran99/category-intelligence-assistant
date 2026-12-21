"""The planning step, pinned to the contract spike v6.3 measured (20/11).

The MEASURED_* values are what scripts/spike_planner_v6.py sent to Bedrock in
its passing run, and digests pin the script itself. If a contract test fails,
the provider no longer sends what was measured: restore it, or run the spike
again and update both together. Until 20/11 the contract was spike v5's
(17/11): the same prompt without the 10-K, GMROI and period notes, and no
document_searches. Offline: no AWS, no cost.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import spike_planner_v6 as v6  # noqa: E402

from app.agent import plan as p  # noqa: E402
from app.llm.provider import PlanResponse, ToolCall, Usage  # noqa: E402
from app.llm.providers.fake import FakeProvider  # noqa: E402

# What spike v6.3 sent to Bedrock on 20/11, cell "periods on" (week4-plan.md §7,
# 20/11), read from the spike script itself. The digests pin the
# script: an edit to its prompt or tool after the measurement fails here too.
MEASURED_QUERY_SCHEMA = v6.QUERY_SCHEMA
MEASURED_SUBMIT_PLAN = v6.SUBMIT_PLAN_TOOL["toolSpec"]
MEASURED_SYSTEM = v6.system_prompt("on")
MEASURED_SYSTEM_Q3 = v6.system_prompt("on", v6.PREVIOUS_PLAN["q3"])
MEASURED_DIGESTS = {
    "system": "80a7bc03b47ae767b615f1b104d5b1c161ae9491ebe90a6a3eaa097fead574a7",
    "tool": "7a31b14577871fd719cd1106dc1dbc34729ade51ede4c3ff07e4301773d780bd",
}


def digest(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


MEASURED_HISTORY_Q3 = [
    {
        "content": "How did Sofas net revenue in Q4 2025 compare with Q4 2024?",
        "role": "user",
    },
    {
        "content": "Sofas net revenue was $838,616.01 in Q4 2025, down 8.6% from $917,292.99 "
        "in Q4 2024; units fell from 904 to 804.",
        "role": "assistant",
    },
    {"content": "Was inventory a factor?", "role": "user"},
    {
        "content": "Yes. Among the top 10% of sofas by 2024 revenue, 30.1% of weekly "
        "snapshots in Q4 2025 were out of stock, up from 14.3% in Q4 2024; for "
        "the other sofas the rate moved from 15.3% to 17.1%.",
        "role": "assistant",
    },
    {"content": "How does that compare with Area Rugs?", "role": "user"},
]


SOFAS = {
    "analysis": "inventory_health",
    "categories": ["Sofas"],
    "period_start": "2025-10-01",
    "period_end": "2025-12-31",
    "compare_to": "same_period_last_year",
}
RUGS = {**SOFAS, "categories": ["Area Rugs"]}


def submit(*queries):
    return ToolCall("submit_plan", {"queries": list(queries)}, "t1")


def reply(*calls, text="", usage=None):
    return PlanResponse(list(calls), text, usage or Usage(600, 150, 0.000180), "tool_use")


class TestMeasuredContract:
    def test_query_schema_is_the_measured_one(self):
        assert p.query_schema() == MEASURED_QUERY_SCHEMA

    def test_submit_plan_is_the_measured_one(self):
        assert p.SUBMIT_PLAN.name == MEASURED_SUBMIT_PLAN["name"]
        assert p.SUBMIT_PLAN.description == MEASURED_SUBMIT_PLAN["description"]
        assert p.SUBMIT_PLAN.parameters == MEASURED_SUBMIT_PLAN["inputSchema"]["json"]

    def test_first_turn_prompt_is_the_measured_one(self):
        assert p.planner_system(None) == MEASURED_SYSTEM

    def test_follow_up_prompt_names_the_carried_queries_as_measured(self):
        last = [p.SalesQuery.model_validate(SOFAS)]
        assert p.planner_system(last) == MEASURED_SYSTEM_Q3

    def test_the_spike_script_still_holds_what_was_measured(self):
        assert digest(MEASURED_SYSTEM) == MEASURED_DIGESTS["system"]
        assert digest(MEASURED_SUBMIT_PLAN) == MEASURED_DIGESTS["tool"]

    def test_the_prompt_has_the_three_measured_notes(self):
        assert p.PLANNER_SYSTEM.endswith(v6.DOCUMENTS_NOTE + v6.GMROI_NOTE + v6.PERIODS_NOTE)

    @pytest.mark.parametrize(
        "searches",
        [
            ["a", "b", "c", "d"],
            ["a", " A ", "", "  ", "b"],
            ["a"],
            [],
            [7, "a", "b"],
            ["x", "X", "y", "y ", "z"],
        ],
    )
    def test_clamp_is_the_spikes(self, searches):
        assert p.clamp_searches(searches) == v6.clamp_searches(searches)


def plan_call(queries=(), searches=None):
    arguments = {"queries": list(queries)}
    if searches is not None:
        arguments["document_searches"] = list(searches)
    return ToolCall("submit_plan", arguments, "t1")


class TestPlanArgs:
    def test_gmroi_is_an_analysis(self):
        parsed = p.parse_plan([plan_call([{**SOFAS, "analysis": "gmroi"}])])
        assert parsed.errors == [] and parsed.queries[0].analysis == "gmroi"

    def test_a_10k_question_plans_searches_and_no_query(self):
        parsed = p.parse_plan([plan_call([], ["net revenue growth"])])
        assert (parsed.queries, parsed.searches, parsed.errors) == ([], ["net revenue growth"], [])

    def test_searches_left_out_mean_none(self):
        parsed = p.parse_plan([plan_call([SOFAS])])
        assert parsed.errors == [] and parsed.searches == []

    def test_more_than_two_searches_are_cut_not_rejected(self):
        parsed = p.parse_plan([plan_call([], ["tariffs", "Tariffs ", "trade policy", "risks"])])
        assert parsed.errors == []
        assert (parsed.searches, parsed.searches_cut) == (["tariffs", "trade policy"], 2)

    def test_two_calls_still_keep_two_searches(self):
        parsed = p.parse_plan([plan_call([], ["a", "b"]), plan_call([], ["c"])])
        assert (parsed.searches, parsed.searches_cut) == (["a", "b"], 1)

    @pytest.mark.parametrize(
        "searches",
        [["x" * (p.MAX_SEARCH_CHARS + 1)], [7], "tariffs"],
        ids=["long", "number", "str"],
    )
    def test_a_search_that_is_not_a_phrase_is_rejected(self, searches):
        parsed = p.parse_plan(
            [ToolCall("submit_plan", {"queries": [], "document_searches": searches})]
        )
        assert parsed.errors

    def test_an_empty_plan_is_rejected(self):
        parsed = p.parse_plan([plan_call([], [])])
        assert parsed.errors and not parsed.queries and not parsed.searches


class TestSalesQuery:
    def test_parses_dates_and_tidies_names(self):
        query = p.SalesQuery.model_validate({**SOFAS, "categories": ["  Area   Rugs "]})
        assert query.period_start.isoformat() == "2025-10-01"
        assert query.categories == ["Area Rugs"]

    @pytest.mark.parametrize(
        "change",
        [
            {"period_start": "2025-12-31", "period_end": "2025-10-01"},
            {"categories": []},
            {"categories": ["Sofas", " "]},
            {"categories": ["a", "b", "c", "d", "e", "f"]},
            {"analysis": "forecast"},
            {"compare_to": "two_years_ago"},
            {"period_start": "Q4 2025"},
        ],
    )
    def test_rejects_what_the_schema_rules_out(self, change):
        with pytest.raises(ValueError):
            p.SalesQuery.model_validate({**SOFAS, **change})

    def test_ignores_extra_keys(self):
        assert p.SalesQuery.model_validate({**SOFAS, "note": "x"}) == p.SalesQuery(**SOFAS)

    def test_key_ignores_category_order_and_case(self):
        a = p.SalesQuery.model_validate({**SOFAS, "categories": ["Sofas", "Area Rugs"]})
        b = p.SalesQuery.model_validate({**SOFAS, "categories": ["area rugs", "SOFAS"]})
        assert a.key() == b.key()


@pytest.mark.asyncio
class TestMakePlan:
    async def test_follow_up_carries_the_previous_queries(self):
        fake = FakeProvider(plans=[reply(submit(RUGS))])
        outcome = await p.make_plan(
            fake, MEASURED_HISTORY_Q3, last_plan=[p.SalesQuery.model_validate(SOFAS)]
        )
        assert outcome.kind == "plan"
        assert [q.categories for q in outcome.planned] == [["Area Rugs"]]
        assert [q.categories for q in outcome.carried] == [["Sofas"]]
        assert [q.categories for q in outcome.queries] == [["Area Rugs"], ["Sofas"]]
        sent = fake.plan_calls[0]
        assert sent["messages"][0] == {"role": "system", "content": MEASURED_SYSTEM_Q3}
        assert sent["messages"][1:] == MEASURED_HISTORY_Q3
        # A9 (3): ask_back is the one tool added to the measured contract.
        assert sent["tools"] == [p.SUBMIT_PLAN, p.ASK_BACK]
        assert fake.calls == []  # the answer step was not touched

    async def test_two_none_queries_reach_the_tool_as_one_comparison(self):
        """24/11: B05, E04 and others planned Q2 and Q3 as two `none` queries."""
        q3 = {
            **SOFAS,
            "period_start": "2025-07-01",
            "period_end": "2025-09-30",
            "compare_to": "none",
        }
        q2 = {**q3, "period_start": "2025-04-01", "period_end": "2025-06-30"}
        fake = FakeProvider(plans=[reply(submit(q3, q2))])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3)
        assert [(str(q.period_start), q.compare_to) for q in outcome.queries] == [
            ("2025-07-01", "previous_period")
        ]
        assert len(outcome.planned) == 2  # what the model asked for, carried as asked

    async def test_a_repeated_carried_query_runs_once(self):
        fake = FakeProvider(plans=[reply(submit(RUGS, {**SOFAS, "categories": ["sofas"]}))])
        outcome = await p.make_plan(
            fake, MEASURED_HISTORY_Q3, last_plan=[p.SalesQuery.model_validate(SOFAS)]
        )
        assert len(outcome.queries) == 2

    async def test_first_turn_has_no_carry_note(self):
        fake = FakeProvider(plans=[reply(submit(SOFAS))])
        await p.make_plan(fake, MEASURED_HISTORY_Q3[:1])
        assert fake.plan_calls[0]["messages"][0]["content"] == MEASURED_SYSTEM

    async def test_text_instead_of_a_plan_is_a_question_back(self):
        fake = FakeProvider(plans=[reply(text="Which category do you mean?")])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3[-1:])
        assert outcome.kind == "clarify"
        assert outcome.text == "Which category do you mean?"
        assert outcome.queries == []

    async def test_an_invalid_plan_gets_one_repair_round(self):
        broken = {k: v for k, v in SOFAS.items() if k != "compare_to"}
        fake = FakeProvider(plans=[reply(submit(broken)), reply(submit(SOFAS))])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3[:1])
        assert outcome.kind == "plan"
        assert outcome.calls == 2
        repair = fake.plan_calls[1]["messages"][0]["content"]
        assert repair.startswith(MEASURED_SYSTEM)
        assert "was rejected" in repair and "queries.0.compare_to" in repair

    async def test_two_invalid_plans_give_up(self):
        fake = FakeProvider(plans=[reply(submit({**SOFAS, "analysis": "forecast"}))])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3[:1])
        assert outcome.kind == "invalid"
        assert outcome.calls == 2
        assert outcome.errors

    async def test_another_tool_is_rejected(self):
        fake = FakeProvider(plans=[reply(ToolCall("query_sales", SOFAS))])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3[:1])
        assert outcome.kind == "invalid"
        assert "unknown tool 'query_sales'" in outcome.errors

    async def test_an_empty_reply_is_retried(self):
        fake = FakeProvider(plans=[reply(), reply(submit(SOFAS))])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3[:1])
        assert outcome.kind == "plan"
        assert outcome.calls == 2

    async def test_searches_are_returned_and_not_carried(self):
        fake = FakeProvider(plans=[reply(plan_call([RUGS], ["home furnishings demand", "x", "y"]))])
        outcome = await p.make_plan(
            fake, MEASURED_HISTORY_Q3, last_plan=[p.SalesQuery.model_validate(SOFAS)]
        )
        assert outcome.kind == "plan"
        assert (outcome.searches, outcome.searches_cut) == (["home furnishings demand", "x"], 1)
        assert [q.categories for q in outcome.carried] == [["Sofas"]]

    async def test_usage_adds_up_across_calls(self):
        fake = FakeProvider(plans=[reply(), reply(submit(SOFAS))])
        outcome = await p.make_plan(fake, MEASURED_HISTORY_Q3[:1])
        assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (1200, 300)


class TestRecentTurns:
    def test_keeps_the_last_six_starting_with_the_user(self):
        history = [{"role": ("user", "assistant")[i % 2], "content": str(i)} for i in range(9)]
        turns = p.recent_turns(history)
        assert [t["content"] for t in turns] == ["4", "5", "6", "7", "8"]
        assert turns[0]["role"] == "user"

    def test_drops_other_roles(self):
        history = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        assert p.recent_turns(history) == [{"role": "user", "content": "q"}]


class TestSafeClarification:
    # Verbatim from spike v5 (planner-v5.json): one offers example dates, one does not.
    WITH_DATES = (
        "I\u2019m not sure which time frame or metric you\u2019d like to compare with Area "
        "Rugs. Could you let me know the specific period (e.g., Q2\u202f2024,\u202fJan\u202f1"
        "\u202f\u2013\u202fMar\u202f31\u202f2024) and whether you\u2019d like a "
        "category\u2011summary comparison (net revenue, units, gross margin) or an "
        "inventory\u2011health comparison?"
    )
    CLEAN = (
        "I\u2019m not sure which category or time period you\u2019d like to compare to Area "
        "Rugs. Could you let me know the specific category (or categories) and the date "
        "range you\u2019d like the comparison for?"
    )
    QUESTION = "How does that compare with Area Rugs?"

    def test_example_dates_are_figures_without_a_source(self):
        assert p.safe_clarification(self.WITH_DATES, self.QUESTION) == p.FALLBACK_CLARIFICATION

    def test_a_question_without_figures_passes_unchanged(self):
        assert p.safe_clarification(self.CLEAN, self.QUESTION) == self.CLEAN

    def test_the_fallback_states_no_figures(self):
        assert p.safe_clarification(p.FALLBACK_CLARIFICATION, "") == p.FALLBACK_CLARIFICATION
