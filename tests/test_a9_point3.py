"""A stock result empty inside the data.

First time: planned once more, with a note. Still empty: a fixed line for each
empty window, written by code; never "no data", never a question back.
Revenue of 0 is a figure and is answered.
"""

import pytest

from app.agent.clarify import PERIOD_QUESTION
from app.agent.graph import EMPTY_REPLAN, build_graph, empty_line
from app.main import naming_record
from app.tools.query_sales import ToolOutcome
from tests.test_a8 import CATALOG, Drafts
from tests.test_a9_periods import EMPTY, FULL, planned, query

Q4 = ("2025-10-01", "2025-12-31")


class Stock:
    """Each run answers with the next current figures; summaries always sell 0."""

    def __init__(self, *currents):
        self.currents = list(currents)
        self.runs = []

    async def run(self, queries):
        self.runs.append(list(queries))
        current = self.currents.pop(0) if self.currents else self.currents_last
        self.currents_last = current
        out = []
        for x in queries:
            figures = (
                {"net_revenue": 0, "units": 0, "orders": 0}
                if x.analysis == "category_summary"
                else ({"gmroi": None, "gross_profit": 0} if x.analysis == "gmroi" else current)
            )
            out.append(
                ToolOutcome(
                    {
                        "tool": "query_sales",
                        "analysis": x.analysis,
                        "category": "Sofas",
                        "current": figures,
                    },
                    {
                        "tool": "query_sales",
                        "category": "Sofas",
                        "period": [str(x.period_start), str(x.period_end)],
                    },
                )
            )
        return out


async def ask(question, plans, tools, drafts=("Days of supply was 75.2 days.",)):
    provider = Drafts(list(drafts), plans=plans)
    out = (
        await build_graph(provider, tools, catalog=CATALOG)
        .compile()
        .ainvoke({"question": question})
    )
    return out, provider


def inventory(window=Q4, analysis="inventory_health"):
    return query(*window, analysis=analysis, compare_to="none")


@pytest.mark.asyncio
async def test_empty_once_is_planned_again_with_a_note_and_then_answered():
    tools = Stock(EMPTY, FULL)
    out, provider = await ask(
        "Sofas days of supply Q4 2025?", [planned(inventory()), planned(inventory())], tools
    )
    note = EMPTY_REPLAN.format(category="Sofas", period="Q4 2025")
    assert note in provider.plan_calls[1]["messages"][-1]["content"]
    assert len(tools.runs) == 2 and "75.2" in out["answer"]
    assert out["empty_result"] == 1 and out["empty_confirmed"] == 0


@pytest.mark.asyncio
async def test_still_empty_is_the_fixed_line_with_the_labels_and_no_question_back():
    tools = Stock(EMPTY, EMPTY)
    out, provider = await ask(
        "Sofas days of supply Q4 2025?", [planned(inventory()), planned(inventory())], tools
    )
    line = "No inventory snapshots recorded for Sofas in Q4 2025."
    assert out["answer"].startswith("Category: Sofas") and out["answer"].endswith(line)
    assert "Period:" in out["answer"] and PERIOD_QUESTION not in out["answer"]
    assert provider.calls == [] and len(provider.plan_calls) == 2
    assert out["empty_confirmed"] == 1 and naming_record(out)["empty_confirmed"] == 1


def test_the_gmroi_line():
    assert empty_line("gmroi", "Sofas", "2025") == (
        "No inventory recorded for Sofas in 2025, so GMROI can't be worked out."
    )


@pytest.mark.asyncio
async def test_partly_empty_the_writer_gets_the_rest_and_the_line_comes_first():
    both = planned(inventory(), query(*Q4, analysis="category_summary", compare_to="none"))
    tools = Stock(EMPTY, EMPTY)
    out, provider = await ask(
        "Sofas days of supply and units Q4 2025?",
        [both, both],
        tools,
        drafts=("Sofas sold 0 units.",),
    )
    written = provider.calls[0][1]["content"]
    assert "net_revenue" in written and "days_of_supply" not in written
    line = "No inventory snapshots recorded for Sofas in Q4 2025."
    assert out["answer"].index(line) < out["answer"].index("Sofas sold 0 units.")


@pytest.mark.asyncio
async def test_revenue_of_zero_is_answered_not_planned_again():
    tools = Stock(EMPTY)
    out, provider = await ask(
        "How many units did Sofas sell in Q4 2025?",
        [planned(query(*Q4, analysis="category_summary", compare_to="none"))],
        tools,
        drafts=("Sofas sold 0 units.",),
    )
    assert len(provider.plan_calls) == 1 and out["empty_result"] == 0
    assert "0 units" in out["answer"]
