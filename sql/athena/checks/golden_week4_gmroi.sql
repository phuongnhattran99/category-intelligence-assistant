-- Week-4 golden set, answer key: GMROI of the period (D7): gross profit over the average inventory at cost across the period's Sunday snapshots, not annualized
--
-- Written apart from app/tools/sql on purpose (as milestone_week3.sql): a key
-- that reused the tool's templates would agree with itself. Constants only, no
-- parameters; one row per (category, period) the golden set needs, with the
-- level the category catalog resolves the name to. The rows are checked against
-- eval/golden/week4.jsonl by tests/test_golden_week4.py, and the values are
-- collected by `uv run --group ingest python -m eval.golden_answers`.
--
-- Output: category, period, measure, value - in the units of the golden
-- figures (a ratio; plus one cost_factor row per year).
WITH cases (category, level, period, start_date, end_date) AS (
  VALUES
    ('Area Rugs', 2, '2024', DATE '2024-01-01', DATE '2024-12-31'),
    ('Area Rugs', 2, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Bedding', 2, '2025H2', DATE '2025-07-01', DATE '2025-12-31'),
    ('Beds & Headboards', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Coffee Tables & End Tables', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Dining Tables & Seating', 3, '2024', DATE '2024-01-01', DATE '2024-12-31'),
    ('Dining Tables & Seating', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Dressers & Chests', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Office Chairs', 3, '2025Q1', DATE '2025-01-01', DATE '2025-03-31'),
    ('Office Chairs', 3, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Sofas', 3, '2024', DATE '2024-01-01', DATE '2024-12-31'),
    ('Sofas', 3, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Sofas', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Sofas', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('TV Stands & Media Storage Furniture', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31')
),
-- Inventory at cost uses the unit cost of the snapshot's year. dim_product
-- holds the 2025 unit cost and the generator scales costs by one factor per
-- year, so the factor is read back from fact_sales: cost / (units x 2025 unit
-- cost). 2025 should come out at 1.0; eval.golden_answers prints both years.
factors AS (
  SELECT s.year,
         CAST(SUM(s.cost) AS double) / CAST(SUM(s.units * p.unit_cost) AS double) AS factor
  FROM fact_sales s
  JOIN dim_product p ON p.product_id = s.product_id
  WHERE s.year IN (2024, 2025)
  GROUP BY 1
),
products AS (
  SELECT c.category, c.period, p.product_id, p.unit_cost
  FROM cases c
  JOIN dim_product p
    ON (c.level = 1 AND p.category_l1 = c.category)
    OR (c.level = 2 AND p.category_l2 = c.category)
    OR (c.level = 3 AND p.category_l3 = c.category)
),
profit AS (
  SELECT c.category, c.period, SUM(s.revenue - s.cost) AS gross_profit
  FROM cases c
  JOIN products pr ON pr.category = c.category AND pr.period = c.period
  JOIN fact_sales s ON s.product_id = pr.product_id
  WHERE s.year IN (2024, 2025)
    AND s.order_date BETWEEN c.start_date AND c.end_date
  GROUP BY 1, 2
),
stock_at_cost AS (
  SELECT c.category, c.period, i.snapshot_date,
         SUM(i.units_on_hand * CAST(pr.unit_cost AS double) * f.factor) AS at_cost
  FROM cases c
  JOIN products pr ON pr.category = c.category AND pr.period = c.period
  JOIN fact_inventory i ON i.product_id = pr.product_id
  JOIN factors f ON f.year = i.year
  WHERE i.year IN (2024, 2025)
    AND i.snapshot_date BETWEEN c.start_date AND c.end_date
  GROUP BY 1, 2, 3
),
average_stock AS (
  SELECT category, period, AVG(at_cost) AS average_at_cost
  FROM stock_at_cost
  GROUP BY 1, 2
)
SELECT g.category, g.period, 'gmroi' AS measure,
       CAST(g.gross_profit AS double) / a.average_at_cost AS value
FROM profit g
JOIN average_stock a ON a.category = g.category AND a.period = g.period
UNION ALL
SELECT 'all', CAST(year AS varchar), 'cost_factor', factor FROM factors
ORDER BY 1, 2, 3
