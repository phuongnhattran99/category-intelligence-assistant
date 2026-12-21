-- Week-4 golden set, answer key: out-of-stock shares of the best sellers and of the rest
--
-- Written apart from app/tools/sql on purpose (as milestone_week3.sql): a key
-- that reused the tool's templates would agree with itself. Constants only, no
-- parameters; one row per (category, period) the golden set needs, with the
-- level the category catalog resolves the name to. The rows are checked against
-- eval/golden/week4.jsonl by tests/test_golden_week4.py, and the values are
-- collected by `uv run --group ingest python -m eval.golden_answers`.
--
-- Output: category, period, measure, value - in the units of the golden
-- figures (percent of Sunday snapshots with units_on_hand = 0).
WITH cases (category, level, period, start_date, end_date) AS (
  VALUES
    ('Area Rugs', 2, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Area Rugs', 2, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Coffee Tables & End Tables', 3, '2025-11', DATE '2025-11-01', DATE '2025-11-30'),
    ('Desks', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Dining Tables & Seating', 3, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Dining Tables & Seating', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Office Chairs', 3, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Office Chairs', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Sofas', 3, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Sofas', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31')
),
categories AS (
  SELECT DISTINCT category, level FROM cases
),
ranked_products AS (
  SELECT k.category, p.product_id
  FROM categories k
  JOIN dim_product p
    ON (k.level = 1 AND p.category_l1 = k.category)
    OR (k.level = 2 AND p.category_l2 = k.category)
    OR (k.level = 3 AND p.category_l3 = k.category)
),
-- Best sellers are the top tenth of a category by 2024 revenue: the year
-- before the period, never earlier than the first year of data, which for
-- any period in 2024-2025 is 2024. Only products sold in 2024 are ranked, and
-- the same products are followed in every period.
revenue_2024 AS (
  SELECT r.category, r.product_id, SUM(s.revenue) AS revenue
  FROM ranked_products r
  JOIN fact_sales s ON s.product_id = r.product_id
  WHERE s.year = 2024
  GROUP BY 1, 2
),
cohort AS (
  SELECT category, product_id,
         NTILE(10) OVER (PARTITION BY category ORDER BY revenue DESC, product_id) AS decile
  FROM revenue_2024
)
SELECT c.category, c.period,
       CASE WHEN h.decile = 1 THEN 'best_sellers_oos_pct' ELSE 'other_oos_pct' END AS measure,
       100 * AVG(CASE WHEN i.units_on_hand = 0 THEN 1.0 ELSE 0.0 END) AS value
FROM cases c
JOIN cohort h ON h.category = c.category
JOIN fact_inventory i ON i.product_id = h.product_id
WHERE i.year IN (2024, 2025)
  AND i.snapshot_date BETWEEN c.start_date AND c.end_date
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3
