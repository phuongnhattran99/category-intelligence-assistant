"""The category line and trap names, written by code (CM, 27/11; app/agent/naming.py)."""

import pytest

from app.agent.clarify import Synonyms
from app.agent.graph import build_graph
from app.agent.naming import answer_categories, fix_trap_names, label_line, name_categories
from app.llm.provider import PlanResponse, ToolCall
from app.llm.providers.fake import FakeProvider
from app.tools.catalog import CategoryCatalog
from app.tools.query_sales import ToolOutcome

SYNONYMS = Synonyms.load()
NAMES = CategoryCatalog.load().names
TRAPS = SYNONYMS.traps


def sales(*categories, error=None, level=3):
    out = []
    for name in categories:
        c = {"tool": "query_sales", "category": name, "level": level, "is_synthetic": True}
        if error:
            c["error"] = error
        out.append(c)
    return out


def fix(text, *categories):
    return fix_trap_names(text, list(categories), TRAPS, NAMES)


class TestLabel:
    def test_one_category_reached_through_the_table_says_what_was_typed(self):
        line = label_line(
            ["Coffee Tables & End Tables"],
            "Coffee table GM% in 2025?",
            SYNONYMS.same,
            SYNONYMS.groups,
        )
        assert line == 'Category: Coffee Tables & End Tables (you asked about "Coffee table")'

    def test_a_name_typed_in_full_gets_no_note(self):
        line = label_line(["Sofas"], "Sofas revenue in Q4 2025?", SYNONYMS.same, SYNONYMS.groups)
        assert line == "Category: Sofas"

    def test_a_comparison_names_every_category(self):
        line = label_line(
            ["Beds & Headboards", "Nightstands"],
            "beds vs Nightstands in Q3 2025",
            SYNONYMS.same,
            SYNONYMS.groups,
        )
        assert line == 'Categories: Beds & Headboards (you asked about "beds"); Nightstands'

    def test_rugs_always_carries_its_catalog_group(self):
        line = label_line(["Rugs"], "Rugs GM% 2025 vs 2024", SYNONYMS.same, SYNONYMS.groups)
        assert line == (
            "Category: Rugs (catalog group: Area Rugs, Kitchen Mats, Doormats, Rug Pads, Stair Tread Rugs)"
        )

    def test_area_rugs_is_not_the_group(self):
        line = label_line(
            ["Area Rugs"], "Area rugs GM% 2025 vs 2024", SYNONYMS.same, SYNONYMS.groups
        )
        assert line == "Category: Area Rugs"

    def test_the_rugs_group_adds_up_to_the_category(self):
        """Read from dim_product on 27/11; held to the category list here."""
        catalog = CategoryCatalog.load()
        for parent, children in SYNONYMS.groups.items():
            assert (
                sum(catalog.resolve(c).products for c in children)
                == catalog.resolve(parent).products
            )

    def test_only_sales_queries_with_data_are_named(self):
        cited = [
            *sales("Sofas"),
            *sales("Headboards", error="unknown category"),
            {"tool": "search_documents", "n": 1, "is_synthetic": False},
            *sales("Sofas"),
        ]
        assert answer_categories(cited) == ["Sofas"]


class TestTraps:
    def test_a_trap_after_the_full_name_is_replaced_once_only(self):
        text, fixes, unresolved = fix(
            "Coffee Tables & End Tables: 29.9%. Coffee Tables margin held.",
            "Coffee Tables & End Tables",
        )
        assert text == "Coffee Tables & End Tables: 29.9%. Coffee Tables & End Tables margin held."
        assert [f["name"] for f in fixes] == ["Coffee Tables"] and unresolved == []

    def test_s02_the_answer_that_failed_three_times_in_ten(self):
        text, _, _ = fix(
            "The gross margin percentage for Coffee Tables in 2025 is **29.9 %**.",
            "Coffee Tables & End Tables",
        )
        assert (
            text
            == "The gross margin percentage for Coffee Tables & End Tables in 2025 is **29.9 %**."
        )

    def test_beds_at_the_start_of_a_sentence_is_replaced(self):
        text, fixes, _ = fix("Beds revenue rose 2.4%.", "Beds & Headboards")
        assert text == "Beds & Headboards revenue rose 2.4%."
        assert fixes == [{"name": "Beds", "to": "Beds & Headboards", "comparison": False}]

    def test_the_users_own_word_in_lower_case_is_kept(self):
        for body in ("coffee tables had 29.9%.", "Coffee tables had 29.9%.", "beds rose 2.4%."):
            assert fix(body, "Coffee Tables & End Tables", "Beds & Headboards")[0] == body

    def test_kids_beds_is_not_a_trap(self):
        text, fixes, unresolved = fix(
            "Kids Beds rose; Beds fell.", "Beds & Headboards", "Kids Beds"
        )
        assert text == "Kids Beds rose; Beds fell."
        assert fixes == [] and unresolved == ["Beds"]

    def test_office_chairs_against_desks_is_one_owner(self):
        text, fixes, _ = fix("Office Chairs grew 3%; Chairs margin fell.", "Office Chairs", "Desks")
        assert text == "Office Chairs grew 3%; Office Chairs margin fell."
        assert fixes == [{"name": "Chairs", "to": "Office Chairs", "comparison": True}]

    def test_two_owners_are_never_guessed(self):
        text, fixes, unresolved = fix("Chairs rose 3%.", "Office Chairs", "Chairs & Seating")
        assert text == "Chairs rose 3%." and fixes == [] and unresolved == ["Chairs"]

    def test_no_owner_is_left_and_logged(self):
        text, _, unresolved = fix("Beds rose 3%.", "Sofas")
        assert text == "Beds rose 3%." and unresolved == ["Beds"]

    def test_a10_c03_comparisons_with_one_owner(self):
        text, fixes, _ = fix(
            "Beds grew faster than Nightstands.", "Nightstands", "Beds & Headboards"
        )
        assert text == "Beds & Headboards grew faster than Nightstands."
        assert fixes[0]["comparison"] is True

    @pytest.mark.parametrize(
        "body",
        [
            "Beds and Headboards rose 2.4%.",
            "Coffee Tables and End Tables had 29.9%.",
            "Office Chairs, Outdoor Seating & Patio Chairs and Chairs & Seating all rose.",
            "Teen Beds and Dog Beds are other categories.",
        ],
    )
    def test_longer_names_and_ampersand_forms_are_never_touched(self, body):
        cats = ["Beds & Headboards", "Coffee Tables & End Tables", "Office Chairs"]
        assert fix(body, *cats)[0] == body

    def test_the_figures_really_for_a_trap_category_are_left_alone(self):
        assert fix("Chairs revenue was 1,000.", "Chairs") == ("Chairs revenue was 1,000.", [], [])


class TestAnswer:
    def test_an_answer_without_figures_gets_no_line(self):
        named, naming = name_categories(
            "No catalog category is named Headboards.",
            sales("Sofas"),
            "q",
            same=SYNONYMS.same,
            groups=SYNONYMS.groups,
            traps=TRAPS,
            catalog_names=NAMES,
        )
        assert named == "No catalog category is named Headboards." and naming.label == ""

    def test_an_answer_with_no_sales_data_gets_no_line(self):
        named, _ = name_categories(
            "Revenue was 12.0 billion [1].",
            [{"tool": "search_documents", "is_synthetic": False}],
            "q",
            same=SYNONYMS.same,
            groups=SYNONYMS.groups,
            traps=TRAPS,
            catalog_names=NAMES,
        )
        assert named == "Revenue was 12.0 billion [1]."


class SalesFake:
    """query_sales as SalesTools reports it: the data, and a source naming the category."""

    def __init__(self, data):
        self.data = data

    async def run(self, queries):
        return [
            ToolOutcome(self.data, {"tool": "query_sales", "category": name, "is_synthetic": True})
            for q in queries
            for name in q.categories
        ]


def planned(*categories):
    query = {
        "analysis": "category_summary",
        "categories": list(categories),
        "period_start": "2025-01-01",
        "period_end": "2025-12-31",
        "compare_to": "none",
    }
    return PlanResponse([ToolCall("submit_plan", {"queries": [query]})])


@pytest.mark.asyncio
async def test_the_graph_writes_the_line_after_the_checks():
    provider = FakeProvider(
        scripted="Coffee Tables gross margin was 29.9%.", plans=[planned("Coffee Tables")]
    )
    data = {
        "tool": "query_sales",
        "category": "Coffee Tables & End Tables",
        "gross_margin_pct": 29.9,
    }
    out = (
        await build_graph(provider, SalesFake(data))
        .compile()
        .ainvoke({"question": "Coffee table sales GM% in 2025?"})
    )
    assert out["plan"][0]["categories"] == ["Coffee Tables & End Tables"]  # the table, batch 1
    assert out["answer"] == (
        'Category: Coffee Tables & End Tables (you asked about "Coffee table")\n'
        "Period: 2025\n\n"
        "Coffee Tables & End Tables gross margin was 29.9%."
    )
    assert out["period_label"] == "Period: 2025"
    assert out["traceability_rate"] == 1.0
    assert out["category_name_fixes"] == [
        {"name": "Coffee Tables", "to": "Coffee Tables & End Tables", "comparison": False}
    ]
    assert out["category_name_unresolved"] == []


def test_a_name_written_in_is_never_renamed_again():
    """A replacement that holds a shorter trap is masked, so it is not replaced twice."""
    text, fixes, _ = fix_trap_names("Chairs rose.", ["Chairs Beds Combo"], ["Chairs", "Beds"], [])
    assert text == "Chairs Beds Combo rose."
    assert [f["name"] for f in fixes] == ["Chairs"]


@pytest.mark.parametrize(
    "question",
    [
        "Compare Beds & Headboards and Kids Beds revenue in Q3 2025.",
        "Which grew faster: Nightstands or beds and headboards?",
    ],
)
def test_a_category_typed_in_full_gets_no_note(question):
    """S13 on a71f1fa: the line said you asked about "Beds" for a name typed in full."""
    line = label_line(["Beds & Headboards", "Kids Beds"], question, SYNONYMS.same, SYNONYMS.groups)
    assert "you asked about" not in line
