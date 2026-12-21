"""query_sales against a recording runner: no AWS, no cost.

The properties pinned here are the ones a wrong answer would hide behind:
parameters bound in the order each template expects, model text never in the
SQL, the catalog choosing the level, the tool computing the changes, and the
model seeing only figures worth stating.
"""

from datetime import date

import pytest

from app.agent.plan import SalesQuery
from app.tools.athena import AthenaQueryError, AthenaResult, strip_comments
from app.tools.catalog import Category, CategoryCatalog
from app.tools.query_sales import (
    ROW_LIMIT,
    TEMPLATES,
    SalesTools,
    comparison_period,
    partition_bounds,
    period_label,
    sql_date,
    sql_int,
    sql_string,
)

Q4_2025 = (date(2025, 10, 1), date(2025, 12, 31))
Q4_2024 = (date(2024, 10, 1), date(2024, 12, 31))
SOFAS = Category(3, "Sofas", 494)
RUGS = Category(2, "Area Rugs", 1331)
CATALOG = CategoryCatalog(
    [
        Category(1, "Furniture", 9000),
        Category(1, "Rugs", 2500),
        SOFAS,
        RUGS,
        Category(3, "Area Rugs", 12),  # the same name lower down, covering little
        Category(2, "Living Room Furniture", 3000),
        Category(3, "Unspecified", 800),
    ]
)

SUMMARY_COLUMNS = ["period", "net_revenue", "units", "orders", "gross_profit"]
SUMMARY_ROWS = [
    ["current", "838616.01", "804", "790", "252903.21"],
    ["comparison", "917292.99", "904", "870", "277040.00"],
]
HEALTH_COLUMNS = ["period", "product_group", "snapshots", "out_of_stock"]
HEALTH_ROWS = [
    ["current", "top_tenth", "1000", "301"],
    ["current", "rest", "9000", "1537"],
    ["comparison", "top_tenth", "1000", "143"],
    ["comparison", "rest", "9000", "1377"],
]
SUPPLY_COLUMNS = ["period", "last_snapshot", "units_on_hand", "units_sold"]
SUPPLY_ROWS = [
    ["current", "2025-12-28", "4600", "920"],
    ["comparison", "2024-12-29", "4140", "920"],
]
GMROI_COLUMNS = ["period", "snapshots", "average_inventory_at_cost", "gross_profit"]
GMROI_ROWS = [
    ["current", "13", "391220.5", "252903.21"],
    ["comparison", "13", "500100.25", "277040.00"],
]


def which(sql):
    for name, text in TEMPLATES.items():
        if strip_comments(text).strip() == sql:
            return name
    return "other"


class RecordingRunner:
    def __init__(self, results=None, fail=None):
        self.calls = []
        self._results = results or {
            "category_summary": (SUMMARY_COLUMNS, SUMMARY_ROWS),
            "inventory_health": (HEALTH_COLUMNS, HEALTH_ROWS),
            "days_of_supply": (SUPPLY_COLUMNS, SUPPLY_ROWS),
            "gmroi": (GMROI_COLUMNS, GMROI_ROWS),
        }
        self._fail = fail

    async def run(self, sql, params):
        sql = strip_comments(sql).strip()
        assert sql.count("?") == len(params), "placeholders and parameters differ"
        name = which(sql)
        self.calls.append((name, params))
        if self._fail:
            raise self._fail
        columns, rows = self._results[name]
        return AthenaResult(f"qid-{len(self.calls)}", columns, rows, 2_300_000, False, 900, 1.2)


def query(analysis="category_summary", categories=("Sofas",), compare_to="same_period_last_year"):
    return SalesQuery(
        analysis=analysis,
        categories=list(categories),
        period_start=Q4_2025[0],
        period_end=Q4_2025[1],
        compare_to=compare_to,
    )


def tools(runner=None, row_limit=200):
    return SalesTools(runner or RecordingRunner(), CATALOG, row_limit=row_limit)


class TestLiterals:
    def test_a_quote_is_doubled_so_the_value_stays_one_string(self):
        assert sql_string("Sofas' OR '1'='1") == "'Sofas'' OR ''1''=''1'"

    def test_dates_and_integers(self):
        assert sql_date(date(2025, 10, 1)) == "CAST('2025-10-01' AS DATE)"
        assert sql_int(3) == "3"


class TestPeriods:
    def test_comparisons(self):
        assert comparison_period(*Q4_2025, "same_period_last_year") == Q4_2024
        assert comparison_period(*Q4_2025, "previous_period") == (
            date(2025, 7, 1),
            date(2025, 9, 30),
        )
        assert comparison_period(*Q4_2025, "none") is None

    @pytest.mark.parametrize(
        "period,label",
        [
            (Q4_2025, "Q4 2025"),
            ((date(2025, 1, 1), date(2025, 12, 31)), "2025"),
            ((date(2025, 11, 1), date(2025, 11, 30)), "November 2025"),
            ((date(2025, 11, 5), date(2025, 11, 20)), "2025-11-05 to 2025-11-20"),
        ],
    )
    def test_labels_are_what_people_say(self, period, label):
        assert period_label(*period) == label

    def test_partitions_cover_both_periods(self):
        assert partition_bounds(Q4_2025, Q4_2024) == (2024, 2025, 10, 12)
        assert partition_bounds(Q4_2025, (date(2025, 7, 1), date(2025, 9, 30))) == (
            2025,
            2025,
            7,
            12,
        )

    def test_a_period_across_new_year_opens_every_month(self):
        winter = (date(2024, 12, 1), date(2025, 1, 31))
        assert partition_bounds(winter, winter) == (2024, 2025, 1, 12)


class TestParameters:
    @pytest.mark.parametrize("template", sorted(TEMPLATES))
    @pytest.mark.parametrize("comparison", [Q4_2024, None])
    def test_one_parameter_per_placeholder(self, template, comparison):
        params = tools().parameters(template, SOFAS, Q4_2025, comparison)
        assert strip_comments(TEMPLATES[template]).count("?") == len(params)

    def test_category_summary_order(self):
        params = tools().parameters("category_summary", SOFAS, Q4_2025, Q4_2024)
        assert params[:4] == [
            "CAST('2025-10-01' AS DATE)",
            "CAST('2025-12-31' AS DATE)",
            "3",
            "'Sofas'",
        ]
        assert params[4:8] == ["2024", "2025", "10", "12"]

    @pytest.mark.parametrize("template", sorted(TEMPLATES))
    def test_every_template_fetches_one_row_past_the_limit(self, template):
        # D7: one row more than ROW_LIMIT tells "too many" from "exactly enough".
        assert strip_comments(TEMPLATES[template]).rstrip().endswith(f"LIMIT {ROW_LIMIT + 1}")

    def test_best_sellers_are_ranked_on_the_year_before(self):
        params = tools().parameters("inventory_health", SOFAS, Q4_2025, Q4_2024)
        assert params[:3] == ["3", "'Sofas'", "2024"]

    def test_ranking_never_uses_a_year_without_data(self):
        params = tools().parameters("inventory_health", SOFAS, Q4_2024, None)
        assert params[2] == "2024"

    def test_gmroi_order_ends_with_the_years_of_the_cost_factors(self):
        params = tools().parameters("gmroi", SOFAS, Q4_2025, Q4_2024)
        assert params[:2] == ["3", "'Sofas'"]
        assert params[2:4] == ["CAST('2025-10-01' AS DATE)", "CAST('2025-12-31' AS DATE)"]
        assert params[4:8] == ["2024", "2025", "10", "12"]
        assert params[-2:] == ["2024", "2025"]
        assert params[2:12] == params[12:22]  # sales rows and snapshot rows, the same ranges

    def test_gmroi_values_inventory_at_the_cost_of_its_year(self):
        body = strip_comments(TEMPLATES["gmroi"])
        assert "JOIN cost_factor f ON f.year = w.year" in body
        assert "* f.factor" in body

    def test_no_comparison_repeats_the_current_period(self):
        params = tools().parameters("category_summary", SOFAS, Q4_2025, None)
        assert params[8:12] == ["CAST('2025-10-01' AS DATE)", "CAST('2025-12-31' AS DATE)"] * 2

    def test_templates_hold_no_category_names(self):
        for text in TEMPLATES.values():
            body = strip_comments(text)
            assert "Sofas" not in body and "Rugs" not in body


@pytest.mark.asyncio
class TestRun:
    async def test_summary_carries_the_change(self):
        (outcome,) = await tools().run([query()])
        assert outcome.data == {
            "tool": "query_sales",
            "analysis": "category_summary",
            "category": "Sofas",
            "period": "Q4 2025",
            "comparison_period": "Q4 2024",
            "current": {
                "net_revenue": 838616.01,
                "units": 804,
                "orders": 790,
                "gross_margin_pct": 30.2,
            },
            "comparison": {
                "net_revenue": 917292.99,
                "units": 904,
                "orders": 870,
                "gross_margin_pct": 30.2,
            },
            "change": {
                "net_revenue": -78676.98,
                "net_revenue_pct": -8.6,
                "units": -100,
                "units_pct": -11.1,
                "orders": -80,
                "gross_margin_pts": 0.0,
            },
            "simulated": True,
        }

    async def test_ids_levels_and_dates_stay_out_of_what_the_model_sees(self):
        (outcome,) = await tools().run([query()])
        text = repr(outcome.data)
        assert "qid-" not in text and "level" not in text and "2025-10-01" not in text
        assert outcome.source["level"] == 3
        assert outcome.source["query_ids"] == ["qid-1"]
        assert outcome.source["templates"] == ["category_summary.sql"]
        assert outcome.source["period"] == ["2025-10-01", "2025-12-31"]
        assert outcome.source["is_synthetic"] is True

    async def test_without_a_comparison_there_is_no_change(self):
        (outcome,) = await tools().run([query(compare_to="none")])
        assert outcome.data["comparison"] is None and outcome.data["change"] is None
        assert outcome.data["comparison_period"] is None

    async def test_inventory_health(self):
        runner = RecordingRunner()
        (outcome,) = await tools(runner).run([query("inventory_health")])
        assert [name for name, _ in runner.calls] == ["inventory_health", "days_of_supply"]
        data = outcome.data
        assert data["current"]["best_sellers_out_of_stock_pct"] == 30.1
        assert data["current"]["other_products_out_of_stock_pct"] == 17.1
        assert data["comparison"]["best_sellers_out_of_stock_pct"] == 14.3
        assert data["comparison"]["other_products_out_of_stock_pct"] == 15.3
        assert data["change"]["best_sellers_out_of_stock_pts"] == 15.8
        # 4,600 on hand / (920 sold / 92 days) = 460 days; 4,140 / 10 = 414
        assert data["current"]["days_of_supply"] == 460.0
        assert data["comparison"]["days_of_supply"] == 414.0
        assert "2024 revenue" in data["best_sellers"]

    async def test_gmroi(self):
        runner = RecordingRunner()
        (outcome,) = await tools(runner).run([query("gmroi")])
        assert [name for name, _ in runner.calls] == ["gmroi"]
        data = outcome.data
        # 252,903.21 / 391,220.50 = 0.6464...; 277,040.00 / 500,100.25 = 0.5539...
        assert data["current"] == {
            "gmroi": 0.65,
            "gross_profit": 252903.21,
            "average_inventory_at_cost": 391220.5,
        }
        assert data["comparison"]["gmroi"] == 0.55
        # From the unrounded ratios: 0.64644... / 0.55397... - 1 = +16.7%, not 0.65 / 0.55.
        assert data["change"] == {"gmroi": 0.09, "gmroi_pct": 16.7}
        assert "not annualized" in data["definition"]
        assert not any(ch.isdigit() for ch in data["definition"])
        assert outcome.source["templates"] == ["gmroi.sql"]

    async def test_gmroi_without_stock_is_unknown_not_infinite(self):
        rows = [["current", "0", "0", "100.00"]]
        runner = RecordingRunner({"gmroi": (GMROI_COLUMNS, rows)})
        (outcome,) = await tools(runner).run([query("gmroi", compare_to="none")])
        assert outcome.data["current"]["gmroi"] is None

    async def test_the_catalog_decides_the_level(self):
        runner = RecordingRunner()
        await tools(runner).run([query(categories=["area rug"])])
        _, params = runner.calls[0]
        assert params[2:4] == ["2", "'Area Rugs'"]  # level 2, not the small level-3 list

    async def test_two_categories_run_side_by_side(self):
        runner = RecordingRunner()
        outcomes = await tools(runner).run([query("inventory_health", ["Sofas", "Area Rugs"])])
        assert [o.data["category"] for o in outcomes] == ["Sofas", "Area Rugs"]
        assert len(runner.calls) == 4

    async def test_an_unknown_category_is_named_and_others_still_run(self):
        runner = RecordingRunner()
        outcomes = await tools(runner).run([query(categories=["Sofa Beds X", "Sofas"])])
        assert outcomes[0].data["error"] == "unknown category"
        assert "did_you_mean" in outcomes[0].data
        assert outcomes[1].data["current"]["units"] == 804
        assert len(runner.calls) == 1

    async def test_a_failed_query_is_reported_not_raised(self):
        runner = RecordingRunner(fail=AthenaQueryError("q1", "FAILED", "TYPE_MISMATCH"))
        (outcome,) = await tools(runner).run([query()])
        assert outcome.data["error"] == "the query failed"
        assert "TYPE_MISMATCH" in outcome.source["error"]

    async def test_too_many_rows_asks_to_narrow(self):
        many = [["current", "1", "1", "1", "1"]] * 3
        runner = RecordingRunner(results={"category_summary": (SUMMARY_COLUMNS, many)})
        (outcome,) = await tools(runner, row_limit=2).run([query()])
        assert outcome.data["requires_confirmation"] is True

    async def test_a_period_with_no_sales_reads_as_zero(self):
        runner = RecordingRunner(results={"category_summary": (SUMMARY_COLUMNS, SUMMARY_ROWS[:1])})
        (outcome,) = await tools(runner).run([query()])
        assert outcome.data["comparison"]["net_revenue"] == 0.0
        assert outcome.data["change"]["net_revenue_pct"] is None  # no base to divide by

    async def test_a_quote_in_a_catalog_name_stays_inside_one_value(self):
        catalog = CategoryCatalog([Category(3, "Kids' Sofas", 5)])
        runner = RecordingRunner()
        await SalesTools(runner, catalog).run([query(categories=["Kids' Sofas"])])
        _, params = runner.calls[0]
        assert params[3] == "'Kids'' Sofas'"


class TestCatalog:
    def test_case_space_and_plural_do_not_matter(self):
        assert CATALOG.resolve("  sofa ") == SOFAS
        assert CATALOG.resolve("AREA RUGS") == RUGS

    def test_a_name_at_two_levels_means_the_larger(self):
        assert CATALOG.resolve("Area Rugs").level == 2

    def test_placeholders_are_not_categories(self):
        assert CATALOG.resolve("Unspecified") is None

    def test_suggestions(self):
        assert CATALOG.suggest("Sofass") == ["Sofas"]

    def test_load_names_the_command_when_the_list_is_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="ingest.category_list"):
            CategoryCatalog.load(tmp_path / "none.json")

    def test_load(self, tmp_path):
        path = tmp_path / "c.json"
        path.write_text('{"categories": [{"level": 3, "name": "Sofas", "products": 494}]}')
        assert CategoryCatalog.load(path).resolve("Sofas") == SOFAS
