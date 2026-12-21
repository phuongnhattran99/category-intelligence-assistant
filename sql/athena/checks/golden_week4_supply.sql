-- Week-4 golden set, answer key: days of supply: units on hand at the last snapshot of the period over average units sold per day in it
--
-- Written apart from app/tools/sql on purpose (as milestone_week3.sql): a key
-- that reused the tool's templates would agree with itself. Constants only, no
-- parameters; one row per (category, period) the golden set needs, with the
-- level the category catalog resolves the name to. The rows are checked against
-- eval/golden/week4.jsonl by tests/test_golden_week4.py, and the values are
-- collected by `uv run --group ingest python -m eval.golden_answers`.
--
-- Output: category, period, measure, value - in the units of the golden
-- figures (days).
WITH cases (category, level, period, start_date, end_date) AS (
  VALUES
    ('Area Rugs', 2, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Beds & Headboards', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Dressers & Chests', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Outdoor & Patio Furniture', 2, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Outdoor & Patio Furniture', 2, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Sofas', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31')
),
products AS (
  SELECT c.category, c.period, p.product_id
  FROM cases c
  JOIN dim_product p
    ON (c.level = 1 AND p.category_l1 = c.category)
    OR (c.level = 2 AND p.category_l2 = c.category)
    OR (c.level = 3 AND p.category_l3 = c.category)
),
snapshots AS (
  SELECT pr.category, pr.period, i.snapshot_date, SUM(i.units_on_hand) AS on_hand,
         ROW_NUMBER() OVER (
           PARTITION BY pr.category, pr.period ORDER BY i.snapshot_date DESC
         ) AS newest_first
  FROM products pr
  JOIN cases c ON c.category = pr.category AND c.period = pr.period
  JOIN fact_inventory i ON i.product_id = pr.product_id
  WHERE i.year IN (2024, 2025)
    AND i.snapshot_date BETWEEN c.start_date AND c.end_date
  GROUP BY 1, 2, 3
),
sold AS (
  SELECT c.category, c.period, SUM(s.units) AS units,
         MAX(date_diff('day', c.start_date, c.end_date) + 1) AS days
  FROM cases c
  JOIN products pr ON pr.category = c.category AND pr.period = c.period
  JOIN fact_sales s ON s.product_id = pr.product_id
  WHERE s.year IN (2024, 2025)
    AND s.order_date BETWEEN c.start_date AND c.end_date
  GROUP BY 1, 2
)
SELECT n.category, n.period, 'days_of_supply' AS measure,
       CAST(n.on_hand AS double) / (CAST(q.units AS double) / q.days) AS value
FROM snapshots n
JOIN sold q ON q.category = n.category AND q.period = n.period
WHERE n.newest_first = 1
ORDER BY 1, 2, 3
