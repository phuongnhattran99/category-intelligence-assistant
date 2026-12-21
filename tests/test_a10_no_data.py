"""What the data does not hold is said by code: the fixed line for a metric it has
no figure for, one query per part of a split period, and the writer's own "no
data" sentences about a period of the data taken out."""

import json
from datetime import date
from pathlib import Path

import pytest

from app.agent.clarify import PERIOD_QUESTION, Synonyms
from app.agent.graph import classify_intent, no_sales_line
from app.agent.metrics import (
    SPLIT_HINT,
    SPLIT_NOTE,
    TOO_MANY_PARTS_HINT,
    TOO_MANY_QUERIES_HINT,
    asks_held_metric,
    metrics_not_held,
    no_data_kind,
    not_found_line,
    not_held_line,
    strip_no_data,
)
from app.agent.periods import (
    MAX_SPLIT_ATHENA_QUERIES,
    athena_queries,
    split_parts,
    split_queries,
    split_unit,
)
from app.agent.plan import FALLBACK_CLARIFICATION, SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from app.tools.catalog import CategoryCatalog
from eval.score import FALLBACKS, NO_DATA_PHRASES, REFUSALS, Turn, kind_of, says_no_data
from tests.test_a8 import Drafts, plan, run

CATALOG = CategoryCatalog.load()
SYNONYMS = Synonyms.load()
GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden"


def _questions():
    for path in sorted(GOLDEN.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                for n, q in enumerate(row.get("turns") or [row.get("question")], 1):
                    yield f"{row['id']}.{n}", q


def _classified(question):
    state = {"question": question, "pending_question": "", "pending_refused": False}
    return classify_intent(state, CATALOG, SYNONYMS)


# -- metrics the data holds no figure for ----------------------------------------

RETURN_RATE_LINE = (
    "The data does not include return rates. It holds net revenue, units, orders and gross "
    "margin, plus stockout rates, days of supply and GMROI, for each category, for 2024 and 2025."
)


def test_the_line_is_the_one_agreed_word_for_word():
    assert not_held_line(["return rates"]) == RETURN_RATE_LINE
    assert not_held_line(["return rates", "sell-through"]).startswith(
        "The data does not include return rates or sell-through. It holds"
    )


def test_in_every_golden_question_only_the_two_metric_questions_get_the_line():
    found = {
        key: metrics_not_held(q) for key, q in _questions() if "metric_not_held" in _classified(q)
    }
    assert found == {"GR2-22.1": ["return rates"], "GR2-23.1": ["sell-through"]}
    # The company's own customer figures name the metric and go to the 10-K.
    named = {key for key, q in _questions() if metrics_not_held(q)}
    assert named - set(found) == {"D20.1", "GR2-33.1"}


@pytest.mark.parametrize(
    ("question", "names"),
    [
        ("What was the conversion rate on Sofas in Q4 2025?", ["conversion rates"]),
        ("How much site traffic did Bedding get in H1 2025?", ["site traffic"]),
        ("What was the cancellation rate for Area Rugs orders in Q3 2025?", ["cancellation rates"]),
        ("How many Sofas returns did we have in 2025?", ["return rates"]),
        ("How many customers bought Sofas in 2025?", ["customer counts"]),
        ("How many new shoppers did Bedding get in Q4 2025?", ["customer counts"]),
        ("What was the number of repeat buyers for Area Rugs in 2025?", ["customer counts"]),
        ("Sofas customer count, 2025?", ["customer counts"]),
        ("How many Sofas did customers buy in 2025?", []),
        # GMROI's own definition is never a return rate.
        ("What was the gross margin return on inventory for Sofas in Q4 2025?", []),
        ("Gross margin return on inventory, Area Rugs, 2025 vs 2024?", []),
        ("What return on investment did Wayfair report?", []),
        ("Which Desks sold through fastest in 2025?", []),
        ("What were Lighting units in Q2 2025?", []),
    ],
)
def test_the_metrics_a_question_names(question, names):
    assert metrics_not_held(question) == names


@pytest.mark.parametrize(
    ("question", "held_too"),
    [
        ("What was the return rate on Sofas in 2025?", False),
        ("What was the cancellation rate for Area Rugs orders in Q3 2025?", False),
        ("What were Sofas revenue and return rate in 2025?", True),
        ("Sofas sell-through, plus units, for Q4 2025", True),
    ],
)
def test_a_part_naming_a_metric_not_held_asks_for_it_alone(question, held_too):
    assert asks_held_metric(question) is held_too


def test_a_metric_alone_gets_the_line_as_an_answer_before_any_model_call():
    got = _classified("What was the return rate on Sofas in 2025?")
    assert got["answer"] == RETURN_RATE_LINE and got["metric_not_held"] == 1
    turn = Turn("q", [{"event": "answer", "at": 1.0, "data": {"text": got["answer"]}}])
    assert kind_of(turn) == "answer"
    assert says_no_data(got["answer"]) and got["answer"] not in FALLBACKS
    assert not any(got["answer"].startswith(r) for r in REFUSALS)
    assert "does not include" in NO_DATA_PHRASES


def test_a_count_of_customers_gets_the_line_not_the_orders_figure():
    got = _classified("How many customers bought Sofas in 2025?")
    assert got["answer"] == (
        "The data does not include customer counts. It holds net revenue, units, orders and "
        "gross margin, plus stockout rates, days of supply and GMROI, for each category, for "
        "2024 and 2025."
    )
    assert _classified("How many Sofas did customers buy in 2025?")["intent"] == "diagnostic"
    company = _classified("How many active customers did Wayfair have at the end of 2025?")
    assert company == {"intent": "company", "refused": False}


@pytest.mark.parametrize(
    "question",
    [
        "What were Sofas revenue and return rate in 2025?",
        "What was Wayfair's return rate in 2025?",
        "How did Sofas do in Q4 2025?",
    ],
)
def test_with_a_metric_held_or_for_the_company_the_question_goes_on(question):
    assert "metric_not_held" not in _classified(question)


@pytest.mark.parametrize(
    "question",
    [
        "Pull the contact details for the people who returned Area Rugs in 2025.",
        "What are the full names of buyers who returned Bedding?",
    ],
)
def test_people_who_returned_something_is_no_return_rate(question):
    # The customer-data rule reads these; the metric check never does.
    assert metrics_not_held(question) == []


@pytest.mark.asyncio
async def test_the_metric_reply_calls_no_model():
    provider = Drafts([], plans=[plan()])
    out = await run(provider, "What was Sofas sell-through in Q4 2025?")
    assert out["answer"] == not_held_line(["sell-through"])
    assert provider.plan_calls == [] and provider.calls == []


@pytest.mark.asyncio
async def test_with_a_metric_held_the_line_goes_under_the_labels():
    draft = "Gross profit was $237,056.29. The data does not show Sofas return rates for Q4 2025."
    out = await run(
        Drafts([draft], plans=[plan()]), "What were Sofas gross profit and return rate in Q4 2025?"
    )
    assert RETURN_RATE_LINE in out["answer"] and "$237,056.29" in out["answer"]
    assert "does not show" not in out["answer"]
    assert out["metric_not_held"] == 1 and out["no_data_stripped"] == 1


# -- one query per quarter, month or half ------------------------------------------


@pytest.mark.parametrize(
    ("question", "unit"),
    [
        ("What was Area Rugs revenue in each quarter of 2025?", "quarter"),
        ("Show the trend in Sofas revenue by quarter in 2025.", "quarter"),
        ("Break out Lighting revenue month by month for H1 2025.", "month"),
        ("show me desks units for each half of 2024", "half"),
        ("Give me Throw Pillows gross margin quarter by quarter in 2025.", "quarter"),
        ("What did Sofas net revenue look like each month in Q4 2025?", "month"),
        ("Quarterly Sofas revenue for 2025?", "quarter"),
        # One figure: an average, or a comparison with the period before.
        ("What was average monthly Sofas revenue in 2025?", None),
        ("Sofas monthly average units in 2025?", None),
        ("What were Sofas units, average per month, in 2025?", None),
        ("Sofas revenue month over month in Q4 2025?", None),
        ("Sofas revenue quarter-over-quarter?", None),
        # Words of trend alone are no split (R28, H04, H07 are forecasts).
        ("If the Q4 trend continues, where does Sofas land next year?", None),
        ("Sofas units by week in Q4 2025?", None),
    ],
)
def test_what_asks_for_figures_by_part(question, unit):
    assert split_unit(question) == unit


def _q(start, end, compare="same_period_last_year", analysis="category_summary"):
    return SalesQuery(
        analysis=analysis,
        categories=["Area Rugs"],
        period_start=start,
        period_end=end,
        compare_to=compare,
    )


def _windows(queries):
    return [(q.period_start.isoformat(), q.period_end.isoformat(), q.compare_to) for q in queries]


def test_a18_planned_as_q2_and_q4_gets_every_quarter_of_2025():
    planned = [
        _q(date(2025, 4, 1), date(2025, 6, 30)),
        _q(date(2025, 10, 1), date(2025, 12, 31)),
    ]
    parts, count = split_queries(
        "What was Area Rugs revenue in each quarter of 2025?", planned, "quarter"
    )
    assert count == 4
    assert _windows(parts) == [
        ("2025-01-01", "2025-03-31", "none"),
        ("2025-04-01", "2025-06-30", "none"),
        ("2025-07-01", "2025-09-30", "none"),
        ("2025-10-01", "2025-12-31", "none"),
    ]


@pytest.mark.parametrize(
    ("question", "first", "last", "count"),
    [
        ("Break out Lighting revenue month by month for H1 2025.", "2025-01-01", "2025-06-30", 6),
        ("show me desks units for each half of 2024", "2024-01-01", "2024-12-31", 2),
        (
            "What did Sofas net revenue look like each month in Q4 2025?",
            "2025-10-01",
            "2025-12-31",
            3,
        ),
    ],
)
def test_the_parts_come_from_the_period_the_question_names(question, first, last, count):
    planned = [_q(date(2025, 1, 1), date(2025, 12, 31), compare="none")]
    parts, n = split_queries(question, planned, split_unit(question))
    assert n == count and len(parts) == count
    assert parts[0].period_start.isoformat() == first and parts[-1].period_end.isoformat() == last


def test_a_follow_up_naming_no_period_splits_the_planned_one():
    planned = [_q(date(2025, 10, 1), date(2025, 12, 31), compare="none")]
    parts, n = split_queries("And by month?", planned, "month")
    assert n == 3 and _windows(parts)[1] == ("2025-11-01", "2025-11-30", "none")


def test_a_period_of_one_part_is_not_split():
    planned = [_q(date(2025, 10, 1), date(2025, 12, 31))]
    assert split_queries("Sofas revenue by quarter in Q4 2025?", planned, "quarter") == (
        planned,
        0,
    )


def test_parts_are_cut_to_the_window():
    assert split_parts(date(2025, 2, 1), date(2025, 7, 31), "quarter") == [
        (date(2025, 2, 1), date(2025, 3, 31)),
        (date(2025, 4, 1), date(2025, 6, 30)),
        (date(2025, 7, 1), date(2025, 7, 31)),
    ]


def _plan_for(start, end):
    query = {
        "analysis": "category_summary",
        "categories": ["Sofas"],
        "period_start": start,
        "period_end": end,
        "compare_to": "none",
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


@pytest.mark.asyncio
async def test_the_graph_runs_one_query_per_quarter():
    provider = Drafts(
        ["Gross profit was $237,056.29."], plans=[_plan_for("2025-01-01", "2025-12-31")]
    )
    out = await run(provider, "Show the trend in Sofas revenue by quarter in 2025.")
    assert out["period_split"] == 4
    assert [(q["period_start"], q["period_end"]) for q in out["plan"]] == [
        ("2025-01-01", "2025-03-31"),
        ("2025-04-01", "2025-06-30"),
        ("2025-07-01", "2025-09-30"),
        ("2025-10-01", "2025-12-31"),
    ]


@pytest.mark.asyncio
async def test_a_split_with_no_period_asks_for_it_before_the_planner():
    provider = Drafts([], plans=[plan()])
    out = await run(provider, "Break down Sofas revenue by quarter")
    assert out["answer"] == PERIOD_QUESTION and out["plan_kind"] == "clarify"
    assert provider.plan_calls == []


@pytest.mark.asyncio
async def test_more_than_twelve_parts_asks_for_a_year_at_a_time():
    provider = Drafts([], plans=[_plan_for("2024-01-01", "2025-12-31")])
    out = await run(provider, "Sofas revenue by month for 2024 and 2025?")
    assert out["answer"] == TOO_MANY_PARTS_HINT and out["period_split"] == 24
    assert provider.calls == []


def test_athena_queries_count_two_for_stock_and_one_per_category():
    summary = _q(date(2025, 1, 1), date(2025, 1, 31), compare="none")
    stock = _q(date(2025, 1, 1), date(2025, 1, 31), analysis="inventory_health")
    two = summary.model_copy(update={"categories": ["Sofas", "Desks"]})
    assert athena_queries([summary, stock, two]) == 1 + 2 + 2


def _plan_of(categories, analysis="category_summary"):
    query = {
        "analysis": analysis,
        "categories": categories,
        "period_start": "2025-01-01",
        "period_end": "2025-12-31",
        "compare_to": "none",
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


@pytest.mark.asyncio
async def test_more_than_24_athena_queries_asks_for_a_category_at_a_time():
    three = ["Sofas", "Desks", "Bedding"]
    provider = Drafts([], plans=[_plan_of(three)])
    out = await run(provider, "Sofas, Desks and Bedding revenue by month in 2025?")
    assert out["answer"] == TOO_MANY_QUERIES_HINT and provider.calls == []


@pytest.mark.asyncio
async def test_24_athena_queries_run():
    provider = Drafts(["Gross profit was $237,056.29."], plans=[_plan_of(["Sofas", "Desks"])])
    out = await run(provider, "Sofas and Desks revenue by month in 2025?")
    assert out["period_split"] == 12 and len(out["plan"]) == 12
    assert MAX_SPLIT_ATHENA_QUERIES == 24


# -- the writer's own "no data" sentences ------------------------------------------

STRIPPED = [
    # GR2-15 runs 1-2: the quarters are in the data.
    (
        "The data provided does not include Sofas revenue broken down by quarter for 2025; it "
        "only shows the total net revenue for the entire year.",
        "split",
    ),
    (
        "The data does not provide quarterly revenue figures for Sofas in 2025, so a quarterly "
        "trend cannot be shown.",
        "split",
    ),
    # S38 run 2: Q4 2024 was queried.
    ("The data does not show Sofas revenue for Q4 last year.", "period"),
    # A18 run 3: every quarter is in the data.
    ("No revenue figures are available for Q1 2025 or Q3 2025.", "period"),
]

KEPT = [
    # True limits of the data, written on 2ea0e1c.
    "The 10-K doesn't report tariff impact by category, and this data can't separate tariff "
    "effects from mix, price or cost changes.",
    "The data does not include any figures for Ashley, so a price comparison cannot be made.",
    "The data has no figures by product, so it can't rank or name products.",
    "Sales aren't split between best-sellers and the rest; only stockout rates are.",
    "The data provided only includes the overall Living Room Furniture category for Q4 2025 "
    "versus Q4 2024; it does not contain results for individual subcategories.",
    "There's no market data here, so this can't show how Sofas did against the market.",
    "The data provides the gross-margin percentages for the two categories but it does not "
    "include a calculated gap between them.",
    # A figure in the sentence: about a category the plan did not query (E01 run 1).
    "GMROI is reported only for Sofas (0.65 in Q4 2025); no GMROI figure is provided for "
    "Area Rugs.",
    # GR2-15 run 3 holds the year's figure; the split rule gives the quarters.
    "The available data shows only the total 2025 revenue for Sofas ( $3,644,085.66 ); it "
    "does not provide revenue broken down by quarter, so a quarterly trend cannot be shown.",
    # Outside the data: true.
    "The data does not include Sofas revenue for 2026.",
    # A metric the question did not ask for.
    "Return rates are not available for 2025.",
    # P11 and P12: a category that sold nothing in a month.
    "0 units.",
    no_sales_line("Christmas Decorations", "January 2024"),
    "No units of Christmas Decorations were sold in January 2024, so days of supply can't be "
    "worked out.",
]


@pytest.mark.parametrize(("sentence", "kind"), STRIPPED)
def test_a_period_of_the_data_said_missing_is_taken_out(sentence, kind):
    assert no_data_kind(sentence) == kind


@pytest.mark.parametrize("sentence", KEPT)
def test_true_limits_and_figures_stay(sentence):
    assert no_data_kind(sentence) is None
    assert strip_no_data(sentence, "What was Sofas revenue in 2025?") == (sentence, [])


def test_p11_and_p12_answers_are_untouched():
    for answer in (
        "Category: Christmas Decorations (only 20 products in the catalog)\nPeriod: Jan 2024\n\n"
        "0 units.",
        "Category: Christmas Decorations (only 20 products in the catalog)\nPeriod: Jan 2024\n\n"
        + no_sales_line("Christmas Decorations", "January 2024"),
    ):
        assert strip_no_data(answer, "How many units did Christmas Decorations sell?")[1] == []


def test_only_the_metric_the_question_asked_for_is_its_kind():
    sentence = "The data does not include sell-through for Sofas in Q4 2025."
    assert no_data_kind(sentence, ["sell-through"]) == "metric"
    assert no_data_kind(sentence) is None


@pytest.mark.asyncio
async def test_nothing_left_is_planned_once_more_without_a_note_for_a_period():
    provider = Drafts(
        ["The data does not show Sofas revenue for Q4 2025.", "Gross profit was $237,056.29."],
        plans=[plan(), plan()],
    )
    out = await run(provider, "What was Sofas gross profit in Q4 2025?")
    assert out["answer"].endswith("Gross profit was $237,056.29.")
    assert out["no_data_replanned"] == 1 and len(provider.plan_calls) == 2
    last = provider.plan_calls[1]["messages"][-1]["content"]
    assert SPLIT_NOTE not in last


@pytest.mark.asyncio
async def test_a_split_said_missing_is_planned_with_the_note_then_hinted():
    no_quarters = "The data does not include Sofas revenue broken down by quarter for 2025."
    provider = Drafts([no_quarters, no_quarters], plans=[_plan_for("2025-01-01", "2025-12-31")])
    out = await run(provider, "Show the trend in Sofas revenue in 2025.")
    assert SPLIT_NOTE in provider.plan_calls[1]["messages"][-1]["content"]
    assert out["answer"] == SPLIT_HINT and out["category_label"] == ""


@pytest.mark.asyncio
async def test_a_period_named_in_full_said_missing_twice_gets_the_not_found_line():
    no_quarter = "The data does not show Sofas revenue for Q4 2025."
    provider = Drafts([no_quarter, no_quarter], plans=[plan(), plan()])
    out = await run(provider, "What was Sofas revenue in Q4 2025?")
    assert out["answer"] == not_found_line(["Q4 2025"])
    assert "Try naming the year" not in out["answer"]


def test_the_hints_are_not_read_as_no_data_or_as_fallbacks():
    for text in (SPLIT_HINT, TOO_MANY_PARTS_HINT):
        assert not says_no_data(text) and text not in FALLBACKS and text != FALLBACK_CLARIFICATION
    line = not_found_line(["Q4 2025"])
    assert line not in FALLBACKS and line != FALLBACK_CLARIFICATION
