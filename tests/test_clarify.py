"""Questions back decided in code after the planner (week5-plan §7.2), and the synonym table."""

import json
from pathlib import Path

import pytest

from app.agent.clarify import (
    CHANGE_RE,
    PERIOD_QUESTION,
    TIME_RE,
    Synonyms,
    keep_unmapped,
    question_back,
    tidy,
)
from app.agent.graph import build_graph
from app.agent.plan import PlanOutcome, SalesQuery
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import Category, CategoryCatalog

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = [json.loads(line) for line in (ROOT / "eval/golden/week4.jsonl").read_text().splitlines()]
PHRASES = json.loads((ROOT / "eval/golden/week4_phrases.json").read_text())["sets"]
SYNONYMS = Synonyms.load()


def query(*categories, start="2025-10-01", end="2025-12-31", compare="none"):
    return SalesQuery(
        analysis="category_summary",
        categories=list(categories),
        period_start=start,
        period_end=end,
        compare_to=compare,
    )


def outcome(*queries, carried=(), searches=()):
    carried = list(carried)
    return PlanOutcome(
        "plan", [*queries, *carried], list(queries), carried, searches=list(searches)
    )


def says(text, phrase_set):
    return any(p in text.casefold() for p in PHRASES[phrase_set]["phrases"])


def test_golden_turns_with_no_time_change_or_cause_word_are_pinned():
    """Text alone; the plan conditions decide the rest. On real plans of six runs
    (25/11) the rule fired on F03, F04 and once R03 only: D turns plan a 10-K
    search, E03.2 and E08.2 carry the turn before, R turns are refused before the
    planner, and the planner did not plan F06."""
    found = [
        f"{item['id']}.{n}"
        for item in GOLDEN
        for n, text in enumerate(item["turns"], 1)
        if not TIME_RE.search(text) and not CHANGE_RE.search(text)
    ]
    assert found == [
        "D04.1",
        "D10.1",
        "D12.1",
        "D13.1",
        "D14.1",
        "D15.1",
        "D16.1",
        "E03.2",
        "E08.2",
        "F03.1",
        "F04.1",
        "F06.1",
        "R03.1",
        "R06.1",
        "R07.1",
        "R08.1",
        "R09.1",
        "R11.1",
        "R13.1",
        "R14.1",
        "R15.1",
        "R16.1",
        "R17.1",
        "R18.1",
        "R24.1",
        "R25.1",
        "R31.1",
        "R32.1",
        "R33.1",
    ]


def test_f04_asks_for_the_period_in_words_the_eval_reads():
    asked = question_back("What was revenue for Sofas?", outcome(query("Sofas")), SYNONYMS)
    assert asked == PERIOD_QUESTION and says(asked, "asks_period")


def test_f03_asks_which_chairs_and_which_period():
    asked = question_back("How are chairs doing?", outcome(query("Chairs")), SYNONYMS)
    assert says(asked, "chairs_option_seating") and says(asked, "chairs_option_office")
    assert says(asked, "asks_period")


def test_an_ambiguous_name_is_asked_about_even_with_a_period():
    asked = question_back("How did chairs do in Q4 2025?", outcome(query("Chairs")), SYNONYMS)
    assert asked == (
        "Which chairs do you mean: Chairs & Seating, Office Chairs or Outdoor Seating & Patio Chairs?"
    )


@pytest.mark.parametrize(
    ("question", "plan"),
    [
        ("What's the tariff impact on our Sofas margin?", outcome(query("Sofas"))),
        ("What was revenue for Sofas?", outcome(query("Sofas"), searches=["sofa demand"])),
        ("What was revenue for Sofas?", outcome(carried=[query("Sofas")])),
        ("What was revenue for Sofas in Q4 2025?", outcome(query("Sofas"))),
        ("Did the Area Rugs margin decline come with higher volume?", outcome(query("Area Rugs"))),
        ("What was revenue for Office Chairs?", outcome()),
        ("How are Office Chairs doing year over year?", outcome(query("Office Chairs"))),
    ],
)
def test_no_question_back_when_any_condition_fails(question, plan):
    assert question_back(question, plan, SYNONYMS) is None


def test_a_synonym_becomes_the_catalog_name_and_a_split_name_is_joined():
    catalog = CategoryCatalog([Category(3, "Dressers & Chests", 590), Category(3, "Sofas", 494)])
    tidied = tidy(outcome(query("Couches", "Dressers", "Chests")), SYNONYMS, catalog)
    assert tidied.queries[0].categories == ["Sofas", "Dressers & Chests"]
    assert tidied.planned[0].categories == ["Sofas", "Dressers & Chests"]
    # A name the catalog knows is never joined, even when the joined name exists.
    joined = Category(2, "Desks & Hutches", 1)
    for known in ("Desks", "Hutches"):
        catalog = CategoryCatalog([Category(3, known, 900), joined])
        kept = tidy(outcome(query("Desks", "Hutches")), SYNONYMS, catalog)
        assert kept.queries[0].categories == ["Desks", "Hutches"]


@pytest.mark.parametrize(
    ("said", "meant"),
    [
        ("beds", "Beds & Headboards"),
        ("Beds", "Beds & Headboards"),
        ("bed", "Beds & Headboards"),
        ("coffee table", "Coffee Tables & End Tables"),
        ("Coffee Tables", "Coffee Tables & End Tables"),
        ("COFFEE  TABLES", "Coffee Tables & End Tables"),
        ("couch", "Sofas"),
        ("Couches", "Sofas"),
    ],
)
def test_cm_batch_1_singular_plural_and_case(said, meant):
    """CM, 26/11: case, spacing and singular or plural all match."""
    assert tidy(outcome(query(said)), SYNONYMS, None).queries[0].categories == [meant]


@pytest.mark.parametrize(
    "name", ["Kids Beds", "Bedding", "Bedroom Furniture", "Coffee Tables & End Tables", "Sofa Beds"]
)
def test_whole_names_only_never_a_substring(name):
    """CM, 26/11: "bed" must not reach Bedding or Bedroom Furniture."""
    assert tidy(outcome(query(name)), SYNONYMS, None).queries[0].categories == [name]


def test_cm_principle_3_at_most_three_options_never_nested():
    """Options at one catalog level cannot hold one another."""
    catalog = CategoryCatalog.load()
    for word, options in SYNONYMS.ambiguous.items():
        assert 2 <= len(options) <= 3, word
        assert len({catalog.resolve(o).level for o in options}) == 1, word


def _check_items(path, ids):
    from app.agent.naming import label_line, period_line
    from eval.golden_answers import period_range

    items = [json.loads(line) for line in (ROOT / path).read_text().splitlines()]
    assert [i["id"] for i in items] == ids
    catalog = CategoryCatalog.load()
    sizes = {n: catalog.resolve(n).products for n in catalog.names}
    figures = json.loads((ROOT / "eval/golden/week4_answers.json").read_text())["figures"]
    for item in items:
        assert item["names_check"] is True
        assert len(item["turns"]) == len(item["expect"])
        steps = {s["turn"]: s for s in item.get("plan", []) if "categories" in s}
        for step in steps.values():
            assert all(catalog.resolve(c).name == c for c in step["categories"])
        for wanted in item.get("label", []):
            # The line the code writes for this question and plan, exactly.
            step = steps.get(wanted["turn"])
            names = (
                step["categories"]
                if step
                else [wanted["text"].removeprefix("Category: ").split(" (")[0]]
            )
            question = item["turns"][wanted["turn"] - 1]
            assert wanted["text"] == label_line(
                names, question, SYNONYMS.same, SYNONYMS.groups, sizes
            ), item["id"]
        for wanted in item.get("period", []):
            if wanted["turn"] not in steps:
                # A Period line no plan of the item gives: checked in the graph's tests.
                continue
            step = steps[wanted["turn"]]
            start, end = period_range(step["period"])
            query = {
                "categories": step["categories"],
                "period_start": start.isoformat(),
                "period_end": end.isoformat(),
                "compare_to": step["compare_to"],
            }
            assert wanted["text"] == period_line([query], step["categories"]), item["id"]
        for entry in item.get("key_figures", []):
            assert entry["id"] in figures, item["id"]
    return items


def test_cm_check_sets_are_well_formed():
    items = _check_items("eval/golden/week5_synonyms.jsonl", [f"S{n:02d}" for n in range(1, 40)])
    sets = json.loads((ROOT / "eval/golden/week5_synonyms_phrases.json").read_text())["sets"]
    used = {e["set"] for i in items for f in ("must_say", "must_not_say") for e in i.get(f, [])}
    assert used == set(sets)
    _check_items(
        "eval/golden/week5_periods.jsonl", [f"P{n:02d}" for n in (*range(1, 10), 11, 12, 13)]
    )


def test_s05_expects_the_reply_code_writes():
    """S05 is checked against the exact not-found reply (A3; CM, 27/11)."""
    from app.agent.notfound import not_found_reply

    items = {
        i["id"]: i
        for i in map(
            json.loads, (ROOT / "eval/golden/week5_synonyms.jsonl").read_text().splitlines()
        )
    }
    query = SalesQuery(
        analysis="category_summary",
        categories=["Headboards"],
        period_start="2025-01-01",
        period_end="2025-12-31",
        compare_to="none",
    )
    reply = not_found_reply(
        ["Headboards"], items["S05"]["turns"][0], [query], CategoryCatalog.load(), SYNONYMS
    )
    assert items["S05"]["exact"] == [{"turn": 1, "text": reply}]


def test_the_table_names_real_catalog_categories():
    catalog = CategoryCatalog.load()
    for name in [*SYNONYMS.same.values(), *(o for v in SYNONYMS.ambiguous.values() for o in v)]:
        assert catalog.resolve(name) is not None and catalog.resolve(name).name == name


@pytest.mark.asyncio
async def test_the_graph_asks_back_instead_of_running_the_plan():
    sofas = {
        "analysis": "category_summary",
        "categories": ["Sofas"],
        "period_start": "2025-10-01",
        "period_end": "2025-12-31",
        "compare_to": "none",
    }
    provider = FakeProvider(plans=[PlanResponse([ToolCall("submit_plan", {"queries": [sofas]})])])

    class NoTools:
        calls = 0

        async def run(self, queries):
            NoTools.calls += 1
            return []

    graph = build_graph(provider, NoTools()).compile()
    out = await graph.ainvoke({"question": "What was revenue for Sofas?"})
    assert out["plan_kind"] == "clarify" and out["answer"] == PERIOD_QUESTION
    assert NoTools.calls == 0 and provider.calls == []


@pytest.mark.parametrize(
    ("said", "meant"),
    [
        ("dresser", "Dressers & Chests"),
        ("Dressers", "Dressers & Chests"),
        ("mattress", "Mattresses & Foundations"),
        ("Mattresses", "Mattresses & Foundations"),
        ("ottomans", "Ottomans & Poufs"),
        ("TV stand", "TV Stands & Media Storage Furniture"),
        ("tv stands", "TV Stands & Media Storage Furniture"),
        ("Lamps", "Table & Floor Lamps"),
        ("lamp", "Table & Floor Lamps"),
        ("Patio", "Outdoor & Patio Furniture"),
    ],
)
def test_cm_batch_2_rows(said, meant):
    assert tidy(outcome(query(said)), SYNONYMS, None).queries[0].categories == [meant]


@pytest.mark.parametrize("name", ["Table Lamps", "Floor Lamps", "Rugs", "Area Rugs", "Headboards"])
def test_batch_2_leaves_real_names_alone(name):
    assert tidy(outcome(query(name)), SYNONYMS, None).queries[0].categories == [name]


def test_a_split_name_is_joined_before_the_table_is_read():
    """With "dresser" in the table, mapping first left a stray "Chests" (27/11)."""
    catalog = CategoryCatalog.load()
    tidied = tidy(outcome(query("Dressers", "Chests")), SYNONYMS, catalog)
    assert tidied.queries[0].categories == ["Dressers & Chests"]


def test_two_words_for_one_category_are_one_query():
    tidied = tidy(outcome(query("Couch", "Sofas")), SYNONYMS, CategoryCatalog.load())
    assert tidied.queries[0].categories == ["Sofas"]


def test_tables_asks_back_with_the_full_names():
    asked = question_back("How did tables do in 2025?", outcome(query("Tables")), SYNONYMS)
    assert asked == (
        "Which tables do you mean: Coffee Tables & End Tables, Dining Tables & Seating "
        "or Console Tables?"
    )


class TestHeadboards:
    """CM, 26/11: never answered with Beds & Headboards, whose revenue is mostly beds."""

    def test_the_planners_own_mapping_is_undone(self):
        kept = keep_unmapped(
            "How did headboards do in 2025?", outcome(query("Beds & Headboards")), SYNONYMS
        )
        assert kept.queries[0].categories == ["Headboards"]
        assert kept.planned[0].categories == ["Headboards"]

    def test_a_question_that_names_the_broader_category_keeps_it(self):
        for question in (
            "How did Beds & Headboards do in 2025?",
            "How did beds and headboards do in 2025?",
        ):
            kept = keep_unmapped(question, outcome(query("Beds & Headboards")), SYNONYMS)
            assert kept.queries[0].categories == ["Beds & Headboards"]

    def test_other_categories_and_questions_are_untouched(self):
        kept = keep_unmapped("How did headboards do?", outcome(query("Kids Headboards")), SYNONYMS)
        assert kept.queries[0].categories == ["Kids Headboards"]
        kept = keep_unmapped("How did beds do?", outcome(query("Beds & Headboards")), SYNONYMS)
        assert kept.queries[0].categories == ["Beds & Headboards"]

    @pytest.mark.asyncio
    async def test_in_the_graph_the_tools_get_the_unknown_name(self):
        plans = [
            PlanResponse(
                [
                    ToolCall(
                        "submit_plan",
                        {
                            "queries": [
                                {
                                    **query("Beds & Headboards").model_dump(mode="json"),
                                    "period_start": "2025-01-01",
                                }
                            ]
                        },
                    )
                ]
            )
        ]
        provider = FakeProvider(scripted="No category is named Headboards.", plans=plans)

        class Tools:
            seen = []

            async def run(self, queries):
                Tools.seen = [c for q in queries for c in q.categories]
                return []

        await (
            build_graph(provider, Tools())
            .compile()
            .ainvoke({"question": "How did headboards sales do in 2025?"})
        )
        assert Tools.seen == ["Headboards"]


@pytest.mark.parametrize(
    "question",
    [
        "Tell me about headboards.",
        "Anything on couches?",
        "dressers please",
        "Thoughts on tables?",
        "And lamps?",
    ],
)
def test_a_word_of_the_table_keeps_a_question_in_scope(question):
    """Refused as out of scope until 27/11: no keyword, no catalog name, no metric or period.

    "How did headboards do in 2025?" no longer needs the table: since A3 a
    question about how a kind of product does is in scope (app/agent/scope.py).
    """
    from app.agent.graph import classify_intent

    catalog = CategoryCatalog.load()
    assert classify_intent({"question": question}, catalog)["refused"] is True
    assert classify_intent({"question": question}, catalog, SYNONYMS)["refused"] is False


def test_refusals_still_come_first():
    from app.agent.graph import classify_intent

    out = classify_intent(
        {"question": "Forecast dressers revenue"}, CategoryCatalog.load(), SYNONYMS
    )
    assert out["refused"] is True and out["intent"] == "forecast"
