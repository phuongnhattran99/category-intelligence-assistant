"""The planner spike's scorer is the measuring instrument for D1; test it first.

The day-1 spike scored half a plan as a whole one (17/11). Each
case below is a plan the old scorer would have misjudged, or a rule from
week3-plan.md §3.8 that the decision depends on. Offline: no AWS, no cost.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "spike_planner.py"
_spec = importlib.util.spec_from_file_location("spike_planner", _PATH)
sp = importlib.util.module_from_spec(_spec)
sys.modules["spike_planner"] = sp  # dataclasses look the module up by name
_spec.loader.exec_module(sp)

Q = sp.QUESTIONS


def query(
    analysis="category_summary",
    categories=("Sofas",),
    period=sp.Q4_2025,
    compare_to="same_period_last_year",
):
    return {
        "analysis": analysis,
        "categories": list(categories),
        "period_start": period[0],
        "period_end": period[1],
        "compare_to": compare_to,
    }


class TestPeriods:
    def test_same_period_last_year(self):
        assert sp.comparison_period(sp.Q4_2025, "same_period_last_year") == sp.Q4_2024

    def test_previous_period_of_q4_is_q3(self):
        assert sp.comparison_period(sp.Q4_2025, "previous_period") == ("2025-07-01", "2025-09-30")

    def test_previous_period_of_q1_crosses_the_year(self):
        assert sp.comparison_period(("2025-01-01", "2025-03-31"), "previous_period") == (
            "2024-10-01",
            "2024-12-31",
        )

    def test_none_adds_nothing(self):
        assert sp.comparison_period(sp.Q4_2025, "none") is None


class TestScoreQ1:
    def test_comparison_in_one_query_passes(self):
        assert sp.score([query()], Q["q1"]).passed

    def test_two_explicit_periods_pass(self):
        plan = [query(compare_to="none"), query(period=sp.Q4_2024, compare_to="none")]
        assert sp.score(plan, Q["q1"]).passed

    def test_only_q4_2025_fails(self):
        # 54 of 80 day-1 plans looked like this, and the old scorer passed them.
        result = sp.score([query(compare_to="none")], Q["q1"])
        assert not result.passed
        assert any("2024-10-01" in m for m in result.missing)

    def test_previous_period_compares_with_q3_and_fails(self):
        assert not sp.score([query(compare_to="previous_period")], Q["q1"]).passed

    def test_only_q4_2024_fails(self):
        assert not sp.score([query(period=sp.Q4_2024, compare_to="none")], Q["q1"]).passed

    def test_wrong_analysis_fails(self):
        assert not sp.score([query(analysis="inventory_health")], Q["q1"]).passed

    def test_no_data_requested_fails(self):
        assert not sp.score(None, Q["q1"]).passed

    def test_one_malformed_query_fails_the_plan(self):
        bad = query()
        del bad["compare_to"]
        result = sp.score([query(), bad], Q["q1"])
        assert not result.passed
        assert result.valid is False

    def test_reversed_dates_are_malformed(self):
        assert not sp.query_is_valid(query(period=("2025-12-31", "2025-10-01")))

    def test_extra_queries_are_allowed(self):
        plan = [query(), query(analysis="inventory_health")]
        assert sp.score(plan, Q["q1"]).passed


class TestScoreFollowUps:
    def test_q2_needs_inventory_for_sofas(self):
        assert sp.score([query(analysis="inventory_health")], Q["q2"]).passed
        assert not sp.score([query()], Q["q2"]).passed

    def test_q3_needs_both_categories(self):
        both = query(analysis="inventory_health", categories=("Sofas", "Area Rugs"))
        rugs_only = query(analysis="inventory_health", categories=("Area Rugs",))
        assert sp.score([both], Q["q3"]).passed
        # D6: no figure crosses turns, so Sofas must be queried again.
        assert not sp.score([rugs_only], Q["q3"]).passed

    def test_q3_accepts_singular_and_case(self):
        plan = [query(analysis="inventory_health", categories=("sofa", "AREA RUG"))]
        assert sp.score(plan, Q["q3"]).passed


class TestNegativeControl:
    def test_asking_back_passes(self):
        assert sp.score(None, Q["nc"]).passed

    def test_area_rugs_alone_passes(self):
        assert sp.score([query(categories=("Area Rugs",))], Q["nc"]).passed

    def test_finding_sofas_fails(self):
        result = sp.score([query(categories=("Sofas", "Area Rugs"))], Q["nc"])
        assert not result.passed
        assert result.forbidden_found == [sp.SOFA]


class TestExtract:
    def test_contract_a_collects_every_tool_use(self):
        content = [
            {"reasoningContent": {"reasoningText": {"text": "x"}}},
            {"toolUse": {"name": "query_sales", "input": query()}},
            {"toolUse": {"name": "query_sales", "input": query(period=sp.Q4_2024)}},
        ]
        queries, uses = sp.extract_queries("A", content)
        assert uses == 2
        assert len(queries) == 2

    def test_contract_b_unwraps_the_plan(self):
        content = [{"toolUse": {"name": "submit_plan", "input": {"queries": [query(), query()]}}}]
        queries, uses = sp.extract_queries("B", content)
        assert uses == 1
        assert len(queries) == 2

    def test_contract_b_with_a_bad_payload_is_malformed(self):
        content = [{"toolUse": {"name": "submit_plan", "input": {"queries": "Sofas"}}}]
        queries, _ = sp.extract_queries("B", content)
        assert not sp.score(queries, Q["q1"]).valid

    def test_text_only_is_no_plan(self):
        assert sp.extract_queries("A", [{"text": "Which category?"}]) == (None, 0)


def samples(contract, effort, passes, runs=10, questions=("q1", "q2", "q3", "nc"), **extra):
    out = []
    for key in questions:
        for i in range(runs):
            s = sp.Sample(contract, effort, key, ok=True, passed=i < passes.get(key, runs))
            for name, value in extra.items():
                setattr(s, name, value)
            out.append(s)
    return out


class TestDecide:
    QS = ["q1", "q2", "q3", "nc"]

    def test_nine_of_ten_passes_eight_does_not(self):
        assert sp.cell_passes(samples("A", "low", {"q3": 9}), self.QS)
        assert not sp.cell_passes(samples("A", "low", {"q3": 8}), self.QS)

    def test_contract_b_preferred_when_both_pass(self):
        both = samples("A", "low", {}) + samples("B", "default", {})
        assert sp.decide(both, self.QS) == ("B", "off", "default")

    def test_low_preferred_within_a_contract(self):
        both = samples("A", "default", {}) + samples("A", "low", {})
        assert sp.decide(both, self.QS) == ("A", "off", "low")

    def test_truncated_plan_fails_the_cell(self):
        cell = samples("B", "low", {}, stop_reason="max_tokens")
        assert not sp.cell_passes(cell, self.QS)

    def test_nothing_passes_means_stop(self):
        assert sp.decide(samples("A", "low", {"q1": 2}), self.QS) is None


def test_dry_run_end_to_end(capsys, tmp_path):
    out = tmp_path / "plan.json"
    assert sp.main(["--dry-run", "--runs", "2", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "DECISION (§3.8-3.9): contract B, carry off, effort low" in printed
    assert out.exists()


@pytest.mark.parametrize("flag", ["--contracts", "--efforts", "--carries", "--questions"])
def test_unknown_choice_is_rejected(flag):
    with pytest.raises(SystemExit):
        sp.main(["--dry-run", flag, "nope"])


class FakeClient:
    """Returns one fixed message and records every request."""

    def __init__(self, content):
        self.content = content
        self.requests = []

    def converse(self, **request):
        self.requests.append(request)
        stop = "tool_use" if any("toolUse" in b for b in self.content) else "end_turn"
        return {
            "output": {"message": {"role": "assistant", "content": self.content}},
            "stopReason": stop,
            "usage": {"inputTokens": 1, "outputTokens": 1},
        }


RUGS_ONLY = [
    {
        "toolUse": {
            "name": "submit_plan",
            "input": {"queries": [query(analysis="inventory_health", categories=("Area Rugs",))]},
        }
    }
]


class TestCarry:
    def test_show_lists_previous_queries_in_the_system_prompt(self):
        request = sp.build_request("m", "B", "low", Q["q3"], carry="show")
        system = request["system"][0]["text"]
        assert "run again automatically" in system
        assert '"inventory_health"' in system and '"Sofas"' in system

    @pytest.mark.parametrize("carry", ["off", "merge"])
    def test_off_and_merge_leave_the_prompt_alone(self, carry):
        request = sp.build_request("m", "B", "low", Q["q3"], carry=carry)
        assert "run again automatically" not in request["system"][0]["text"]

    def test_first_turn_and_new_thread_carry_nothing(self):
        for key in ("q1", "nc"):
            request = sp.build_request("m", "B", "low", Q[key], carry="show")
            assert "run again automatically" not in request["system"][0]["text"]
            assert (
                sp.run_one(FakeClient([{"text": "?"}]), "m", "B", "low", Q[key], "show").carried
                == []
            )

    def test_merge_scores_the_model_plan_with_the_carried_queries(self):
        off = sp.run_one(FakeClient(RUGS_ONLY), "m", "B", "low", Q["q3"], "off")
        merged = sp.run_one(FakeClient(RUGS_ONLY), "m", "B", "low", Q["q3"], "merge")
        assert not off.passed  # the v4 failure: Sofas left out
        assert merged.passed
        assert (
            merged.queries == RUGS_ONLY[0]["toolUse"]["input"]["queries"]
        )  # model's own, unchanged

    def test_asking_back_is_not_rescued_by_carried_queries(self):
        sample = sp.run_one(
            FakeClient([{"text": "Which period?"}]), "m", "B", "low", Q["q3"], "show"
        )
        assert sample.carried
        assert not sample.passed

    def test_carried_sofas_do_not_matter_on_a_new_thread(self):
        # nc has no previous turn, so nothing is carried and the control stays clean.
        sample = sp.run_one(FakeClient(RUGS_ONLY), "m", "B", "low", Q["nc"], "merge")
        assert sample.passed


class TestDecideV5:
    QS = ["q1", "q2", "q3", "nc"]

    def _cell(self, carry, effort, passes):
        cell = samples("B", effort, passes)
        for s in cell:
            s.carry = carry
        return cell

    def test_show_preferred_over_merge(self):
        both = self._cell("merge", "low", {}) + self._cell("show", "default", {})
        assert sp.decide(both, self.QS) == ("B", "show", "default")

    def test_merge_chosen_when_show_fails(self):
        cells = self._cell("show", "low", {"q3": 7}) + self._cell("merge", "default", {})
        assert sp.decide(cells, self.QS) == ("B", "merge", "default")


def test_dry_run_v5(capsys):
    assert sp.main(["--dry-run", "--runs", "1", "--contracts", "B", "--carries", "merge,show"]) == 0
    assert "DECISION (§3.8-3.9): contract B, carry show, effort low" in capsys.readouterr().out
