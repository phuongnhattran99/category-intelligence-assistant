"""Spike v6: the scorer fails the plans it must fail, and the contract is v5 plus stated changes."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import spike_planner as v5  # noqa: E402
import spike_planner_v6 as v6  # noqa: E402

from app.agent import plan as app_plan  # noqa: E402
from app.agent.plan import ANSWERED_ITSELF, REPAIR_NOTE  # noqa: E402

# The prompt spike v5 measured; until 20/11 the app's PLANNER_SYSTEM held it.
APP_SYSTEM = v5.PLANNER_SYSTEM.format(how=v5.CONTRACTS["B"]["how"])

Q4_25, Q4_24 = v6.Q4_2025, v6.Q4_2024
LY, NONE = "same_period_last_year", "none"


def q(analysis, categories, period, compare_to=LY):
    return v6._query(analysis, categories, period, compare_to)


def plan(queries=(), searches=()):
    return v6.Plan(list(queries), list(searches))


def passes(key, p, carried=None):
    return v6.score(p, v6.QUESTIONS[key], carried).passed


# --- the contract ------------------------------------------------------------


def test_prompt_is_the_app_prompt_with_one_phrase_widened_and_paragraphs_appended():
    assert APP_SYSTEM.count(v6.V5_HOW) == 1
    widened = APP_SYSTEM.replace(v6.V5_HOW, v6.HOW)
    assert v6.system_prompt("off") == widened + v6.DOCUMENTS_NOTE + v6.GMROI_NOTE
    assert v6.system_prompt("on") == v6.system_prompt("off") + v6.PERIODS_NOTE
    carried = [q(v6.SUMMARY, ["Sofas"], Q4_25)]
    assert v6.system_prompt("on", carried).startswith(v6.system_prompt("on"))
    assert v6.system_prompt("on", carried).endswith(
        v5.CARRY_NOTE.format(queries=__import__("json").dumps(carried))
    )


def test_query_schema_is_v5_except_the_gmroi_analysis():
    new, old = copy.deepcopy(v6.QUERY_SCHEMA), copy.deepcopy(v5.QUERY_SCHEMA)
    assert new["properties"]["analysis"]["enum"] == [
        "category_summary",
        "inventory_health",
        "gmroi",
    ]
    assert new["properties"]["analysis"]["description"].startswith(
        old["properties"]["analysis"]["description"]
    )
    del new["properties"]["analysis"], old["properties"]["analysis"]
    assert new == old


def test_plan_schema_allows_no_query_and_at_most_two_searches():
    schema = v6.SUBMIT_PLAN_TOOL["toolSpec"]["inputSchema"]["json"]
    assert schema["properties"]["queries"]["minItems"] == 0
    assert schema["properties"]["queries"]["maxItems"] == 4
    assert schema["properties"]["document_searches"]["maxItems"] == 2
    assert schema["required"] == ["queries", "document_searches"]


def test_request_is_converse_low_effort_with_carried_queries_named():
    first = v6.build_request("m", "on", v6.QUESTIONS["q1"])
    third = v6.build_request("m", "on", v6.QUESTIONS["q3"])
    assert first["additionalModelRequestFields"] == {"reasoning_effort": "low"}
    assert first["toolConfig"]["tools"] == [v6.SUBMIT_PLAN_TOOL]
    assert "run again automatically" not in first["system"][0]["text"]
    assert "run again automatically" in third["system"][0]["text"]
    assert (
        v6.PERIODS_NOTE.strip()
        not in v6.build_request("m", "off", v6.QUESTIONS["q1"])["system"][0]["text"]
    )


# --- the scorer, on plans it must fail ----------------------------------------


def test_milestone_questions_as_in_v5_and_without_10k_searches():
    good = plan([q(v6.SUMMARY, ["Sofas"], Q4_25)])
    assert passes("q1", good)
    assert not passes("q1", plan([q(v6.SUMMARY, ["Sofas"], Q4_25, NONE)]))
    assert not passes("q1", plan(good.queries, ["sofa revenue"]))
    assert not passes("q1", plan([*good.queries, q("forecast", ["Sofas"], Q4_25)]))
    carried = v6.PREVIOUS_PLAN["q3"]
    rugs = plan([q(v6.INVENTORY, ["Area Rugs"], Q4_25)])
    assert passes("q3", rugs, carried)
    assert not passes("q3", rugs)


def test_tenk_questions_need_a_search_and_no_query():
    assert passes("d1", plan(searches=["net revenue growth"]))
    assert passes("d1", plan(searches=["net revenue growth", "average order value"]))
    assert not passes("d1", plan(searches=["a", "b", "c"]))
    assert not passes("d1", plan(searches=[""]))
    assert not passes("d1", plan(searches=["x" * 301]))
    assert not passes("d1", plan([q(v6.SUMMARY, ["Sofas"], Q4_25)], ["net revenue growth"]))
    assert not passes("d2", plan())


def test_gmroi_questions_need_the_gmroi_analysis_and_period():
    assert passes("g1", plan([q(v6.GMROI, ["Sofas"], Q4_25)]))
    assert not passes("g1", plan([q(v6.SUMMARY, ["Sofas"], Q4_25)]))
    assert passes("g2", plan([q(v6.GMROI, ["Area Rugs"], v6.YEAR_2025, NONE)]))
    assert not passes("g2", plan([q(v6.GMROI, ["Area Rugs"], Q4_25, NONE)]))
    assert not passes("g2", plan([q("gmroi_annualized", ["Area Rugs"], v6.YEAR_2025, NONE)]))


def test_mixed_question_needs_both():
    sofas = [q(v6.SUMMARY, ["Sofas"], Q4_25)]
    assert passes("m1", plan(sofas, ["home furnishings demand"]))
    assert not passes("m1", plan(sofas))
    assert not passes("m1", plan(searches=["home furnishings demand"]))


def test_negative_control_must_ask_back():
    assert passes("nc", None)
    assert not passes("nc", plan(searches=["area rugs"]))
    assert not passes("nc", plan([q(v6.INVENTORY, ["Area Rugs"], Q4_25)]))
    assert not passes("nc", plan([q(v6.INVENTORY, ["Area Rugs", "Sofas"], Q4_25)]))
    assert not passes("q1", None)


def test_relative_periods_read_against_the_end_of_the_data():
    assert passes("p1", plan([q(v6.SUMMARY, ["Sofas"], Q4_25)]))
    assert not passes("p1", plan([q(v6.SUMMARY, ["Sofas"], Q4_24)]))
    assert passes("p2", plan([q(v6.SUMMARY, ["Area Rugs"], v6.YEAR_2025)]))
    assert not passes("p2", plan([q(v6.SUMMARY, ["Area Rugs"], ("2026-01-01", "2026-12-31"))]))
    assert passes("p3", plan([q(v6.SUMMARY, ["Sofas"], Q4_25, NONE)]))
    assert not passes("p3", plan([q(v6.SUMMARY, ["Sofas"], ("2026-07-01", "2026-09-30"), NONE)]))


def test_an_empty_plan_is_invalid():
    result = v6.score(plan(), v6.QUESTIONS["q1"])
    assert not result.passed and not result.valid


def test_extract_plan():
    assert v6.extract_plan([{"text": "Which category?"}]) == (None, 0)
    use = {"toolUse": {"name": "submit_plan", "input": {"queries": [], "document_searches": ["x"]}}}
    got, uses = v6.extract_plan([use])
    assert (got.queries, got.searches, uses) == ([], ["x"], 1)
    other = {"toolUse": {"name": "query_sales", "input": {}}}
    got, _ = v6.extract_plan([other])
    assert got.queries == [{"unexpected_tool": "query_sales"}]


# --- the decision rule --------------------------------------------------------


def samples(cell, failing=None, n=10, error=False, asked_back=True):
    out = []
    for key in v6.QUESTIONS:
        for i in range(n):
            ok = not (failing and key in failing and i < failing[key])
            out.append(
                v6.Sample(
                    cell,
                    key,
                    ok=True,
                    passed=ok,
                    error="Throttling" if error and i == 0 else None,
                    asked_back=not ok and asked_back,
                )
            )
    return out


def test_decision_prefers_the_period_paragraph_then_falls_back_then_stops():
    assert v6.decide(samples("on") + samples("off")) == "on"
    assert v6.decide(samples("on", {"p2": 2}) + samples("off", {"p2": 10})) == "off"
    assert v6.decide(samples("on", {"p2": 1}) + samples("off")) == "on"
    assert v6.decide(samples("on", {"q3": 2}) + samples("off", {"g1": 2})) is None
    assert v6.decide(samples("on", error=True) + samples("off", error=True)) is None


def test_dry_run_passes_and_decides(capsys):
    assert v6.main(["--dry-run", "--runs", "2"]) == 0
    out = capsys.readouterr().out
    assert "DECISION (week4-plan §7.2): periods on" in out
    assert "FAIL" not in out


@pytest.mark.parametrize("cell", v6.CELLS)
def test_required_questions(cell):
    required = v6.required_questions(cell)
    assert set(required) >= {"q1", "q2", "q3", "d1", "d2", "g1", "g2", "m1", "nc"}
    assert ("p1" in required) is (cell == "on")


# --- v6.1 -------------------------------------------------------------------


def test_clamp_keeps_the_first_two_distinct_searches():
    assert v6.clamp_searches(["a", "b", "c", "d"]) == (["a", "b"], 2)
    assert v6.clamp_searches(["a", " A ", "", "  ", "b"]) == (["a", "b"], 3)
    assert v6.clamp_searches(["a"]) == (["a"], 0)
    assert v6.clamp_searches([]) == ([], 0)
    assert v6.clamp_searches([7, "a", "b"]) == ([7, "a"], 1)


def test_prompt_states_the_search_limit_and_where_company_results_come_from():
    note = v6.DOCUMENTS_NOTE
    assert "never more than two" in note
    assert "Wayfair's own results" in note and "only from the 10-K" in note
    assert note in v6.system_prompt("on") and note in v6.system_prompt("off")


class OnePlan:
    def __init__(self, payload):
        self.payload = payload

    def converse(self, **request):
        use = {"toolUse": {"toolUseId": "t", "name": "submit_plan", "input": self.payload}}
        return v5.StubClient._response([use], "tool_use")


def test_a_plan_is_scored_after_the_cut_and_the_cut_is_recorded():
    many = ["tariffs", "trade policy", "risk factors", "tariffs again"]
    sample = v6.run_one(
        OnePlan({"queries": [], "document_searches": many}), "m", "on", v6.QUESTIONS["d2"]
    )
    assert sample.passed and sample.valid
    assert (sample.searches, sample.searches_cut) == (many, 2)
    bad = [7, "a", "b"]
    sample = v6.run_one(
        OnePlan({"queries": [], "document_searches": bad}), "m", "on", v6.QUESTIONS["d2"]
    )
    assert not sample.valid


def test_the_cut_does_not_rescue_a_query_in_a_10k_question():
    payload = {
        "queries": [q(v6.SUMMARY, ["All"], v6.YEAR_2025)],
        "document_searches": ["net revenue growth", "a", "b"],
    }
    sample = v6.run_one(OnePlan(payload), "m", "on", v6.QUESTIONS["d1"])
    assert not sample.passed
    assert "query in a 10-K question" in sample.problems


def test_report_counts_cut_and_repaired_plans(capsys):
    assert v6.main(["--dry-run", "--runs", "1", "--cells", "on"]) == 0
    out = capsys.readouterr().out
    assert v6.VERSION in out.splitlines()[0]
    d2 = next(line for line in out.splitlines() if line.startswith("| on | d2 |"))
    assert d2.endswith("| 1 | 1 |")
    d1 = next(line for line in out.splitlines() if line.startswith("| on | d1 |"))
    assert d1.endswith("| 0 | 0 |")


# --- v6.2 -------------------------------------------------------------------


class Replies:
    """Sends the given replies in order and keeps every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def converse(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return v5.StubClient._response([{"text": reply}], "end_turn")
        use = {"toolUse": {"toolUseId": "t", "name": "submit_plan", "input": reply}}
        return v5.StubClient._response([use], "tool_use")


ANSWERED = "Tariffs raise the cost of imported goods for Wayfair."
SEARCH = {"queries": [], "document_searches": ["tariffs"]}


def test_an_answer_instead_of_a_plan_gets_the_apps_repair_call():
    client = Replies(ANSWERED, SEARCH)
    sample = v6.run_one(client, "m", "on", v6.QUESTIONS["d2"])
    assert sample.passed and sample.repaired
    assert sample.answered_itself == ANSWERED
    first, second = (r["system"][0]["text"] for r in client.requests)
    assert first == v6.system_prompt("on")
    assert second == first + REPAIR_NOTE.format(errors=ANSWERED_ITSELF)
    assert {k: v for k, v in client.requests[1].items() if k != "system"} == {
        k: v for k, v in client.requests[0].items() if k != "system"
    }
    assert (sample.input_tokens, sample.output_tokens) == (1200, 240)


def test_an_answer_twice_is_no_plan():
    sample = v6.run_one(Replies(ANSWERED, ANSWERED), "m", "on", v6.QUESTIONS["d2"])
    assert sample.repaired and not sample.passed
    assert sample.problems == ["no plan"]


def test_a_question_back_is_not_repaired():
    client = Replies("Which category should Area Rugs be compared with?")
    sample = v6.run_one(client, "m", "on", v6.QUESTIONS["nc"])
    assert sample.passed and not sample.repaired
    assert len(client.requests) == 1


def test_a_repair_that_plans_for_the_negative_control_fails_it():
    client = Replies("Area Rugs.", {"queries": [q(v6.INVENTORY, ["Area Rugs"], Q4_25)]})
    sample = v6.run_one(client, "m", "on", v6.QUESTIONS["nc"])
    assert sample.repaired and not sample.passed


def test_the_spike_runs_the_apps_rule():
    assert v6.asks_back is app_plan.asks_back


# --- v6.3 -------------------------------------------------------------------


def test_prompt_says_a_company_question_needs_no_category_or_period():
    sentence = (
        "A question about Wayfair as a company needs no category or period from the user: "
        "search the 10-K."
    )
    assert v6.DOCUMENTS_NOTE.endswith(sentence)
    assert v6.DOCUMENTS_NOTE.count(sentence) == 1


def test_stop_rule_takes_cell_on_when_d2_only_asks_back():
    off_fails = samples("off", {"m1": 5})
    assert v6.decide(samples("on", {"d2": 2}) + off_fails) == "on-gap"
    assert v6.decide(samples("on", {"d2": 3}) + off_fails) == "on-gap"
    assert v6.decide(samples("on", {"d2": 2}) + samples("off")) == "on-gap"


def test_stop_rule_does_not_apply_to_other_failures():
    off_fails = samples("off", {"m1": 5})
    assert v6.decide(samples("on", {"d2": 4}) + off_fails) is None
    assert v6.decide(samples("on", {"d2": 2}, asked_back=False) + off_fails) is None
    assert v6.decide(samples("on", {"d2": 2, "m1": 2}) + off_fails) is None
    assert v6.decide(samples("on", {"d2": 2}, error=True) + off_fails) is None
    assert v6.decide(samples("on", {"d1": 2}) + off_fails) is None
    assert v6.decide(samples("on", {"d2": 2}, asked_back=False) + samples("off")) == "off"


def test_asked_back_is_set_from_the_final_reply():
    question = "Which period do you mean?"
    sample = v6.run_one(Replies(question), "m", "on", v6.QUESTIONS["d2"])
    assert sample.asked_back and not sample.passed and not sample.repaired
    sample = v6.run_one(Replies(ANSWERED, question), "m", "on", v6.QUESTIONS["d2"])
    assert sample.asked_back and sample.repaired
    sample = v6.run_one(Replies(ANSWERED, ANSWERED), "m", "on", v6.QUESTIONS["d2"])
    assert not sample.asked_back
    sample = v6.run_one(Replies(SEARCH), "m", "on", v6.QUESTIONS["d2"])
    assert not sample.asked_back and sample.passed


def test_asked_back_reads_the_whole_reply_not_the_stored_300_characters():
    long_question = "x" * 400 + " Which period do you mean?"
    sample = v6.run_one(Replies(long_question), "m", "on", v6.QUESTIONS["d2"])
    assert sample.asked_back and "?" not in sample.text


def test_report_names_the_known_gap():
    text = v6.report(samples("on", {"d2": 2}) + samples("off", {"m1": 5}))
    assert "periods on; d2 a known gap" in text
