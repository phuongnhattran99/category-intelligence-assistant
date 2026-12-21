-- Week-4 golden set, answer key: net revenue, units, orders and gross margin by category and period
--
-- Written apart from app/tools/sql on purpose (as milestone_week3.sql): a key
-- that reused the tool's templates would agree with itself. Constants only, no
-- parameters; one row per (category, period) the golden set needs, with the
-- level the category catalog resolves the name to. The rows are checked against
-- eval/golden/week4.jsonl by tests/test_golden_week4.py, and the values are
-- collected by `uv run --group ingest python -m eval.golden_answers`.
--
-- Output: category, period, measure, value - in the units of the golden
-- figures (dollars, units, orders, gross margin in percent).
WITH cases (category, level, period, start_date, end_date) AS (
  VALUES
    ('Area Rugs', 2, '2024', DATE '2024-01-01', DATE '2024-12-31'),
    ('Area Rugs', 2, '2024H1', DATE '2024-01-01', DATE '2024-06-30'),
    ('Area Rugs', 2, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Area Rugs', 2, '2025H1', DATE '2025-01-01', DATE '2025-06-30'),
    ('Area Rugs', 2, '2025Q1', DATE '2025-01-01', DATE '2025-03-31'),
    ('Area Rugs', 2, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Area Rugs', 2, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Area Rugs', 2, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Bar Furniture', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Bedding', 2, '2024-12', DATE '2024-12-01', DATE '2024-12-31'),
    ('Bedding', 2, '2025-12', DATE '2025-12-01', DATE '2025-12-31'),
    ('Beds & Headboards', 3, '2024Q3', DATE '2024-07-01', DATE '2024-09-30'),
    ('Beds & Headboards', 3, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Beds & Headboards', 3, '2025Q1', DATE '2025-01-01', DATE '2025-03-31'),
    ('Beds & Headboards', 3, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Beds & Headboards', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Coffee Tables & End Tables', 3, '2024H1', DATE '2024-01-01', DATE '2024-06-30'),
    ('Coffee Tables & End Tables', 3, '2025H1', DATE '2025-01-01', DATE '2025-06-30'),
    ('Curtains & Drapes', 3, '2024Q1', DATE '2024-01-01', DATE '2024-03-31'),
    ('Curtains & Drapes', 3, '2025Q1', DATE '2025-01-01', DATE '2025-03-31'),
    ('Desks', 3, '2024-11', DATE '2024-11-01', DATE '2024-11-30'),
    ('Desks', 3, '2024Q3', DATE '2024-07-01', DATE '2024-09-30'),
    ('Desks', 3, '2025-11', DATE '2025-11-01', DATE '2025-11-30'),
    ('Desks', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Dining Tables & Seating', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Dining Tables & Seating', 3, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Dressers & Chests', 3, '2024Q1', DATE '2024-01-01', DATE '2024-03-31'),
    ('Dressers & Chests', 3, '2025Q1', DATE '2025-01-01', DATE '2025-03-31'),
    ('Mattresses & Foundations', 2, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Nightstands', 3, '2024Q3', DATE '2024-07-01', DATE '2024-09-30'),
    ('Nightstands', 3, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Nightstands', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Office Chairs', 3, '2024', DATE '2024-01-01', DATE '2024-12-31'),
    ('Office Chairs', 3, '2024Q3', DATE '2024-07-01', DATE '2024-09-30'),
    ('Office Chairs', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Office Chairs', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('Outdoor & Patio Furniture', 2, '2024Q2', DATE '2024-04-01', DATE '2024-06-30'),
    ('Outdoor & Patio Furniture', 2, '2025Q2', DATE '2025-04-01', DATE '2025-06-30'),
    ('Sectionals', 3, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Sectionals', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Sofas', 3, '2024', DATE '2024-01-01', DATE '2024-12-31'),
    ('Sofas', 3, '2024Q4', DATE '2024-10-01', DATE '2024-12-31'),
    ('Sofas', 3, '2025', DATE '2025-01-01', DATE '2025-12-31'),
    ('Sofas', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('TV Stands & Media Storage Furniture', 3, '2025Q3', DATE '2025-07-01', DATE '2025-09-30'),
    ('TV Stands & Media Storage Furniture', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31'),
    ('Table Lamps', 3, '2025Q4', DATE '2025-10-01', DATE '2025-12-31')
),
products AS (
  SELECT c.category, c.period, p.product_id
  FROM cases c
  JOIN dim_product p
    ON (c.level = 1 AND p.category_l1 = c.category)
    OR (c.level = 2 AND p.category_l2 = c.category)
    OR (c.level = 3 AND p.category_l3 = c.category)
),
sales AS (
  SELECT c.category, c.period,
         SUM(s.revenue) AS revenue,
         SUM(s.units) AS units,
         COUNT(DISTINCT s.order_id) AS orders,
         SUM(s.revenue - s.cost) AS gross_profit
  FROM cases c
  JOIN products pr ON pr.category = c.category AND pr.period = c.period
  JOIN fact_sales s ON s.product_id = pr.product_id
  WHERE s.year IN (2024, 2025)
    AND s.order_date BETWEEN c.start_date AND c.end_date
  GROUP BY 1, 2
)
SELECT category, period, 'net_revenue' AS measure, CAST(revenue AS double) AS value FROM sales
UNION ALL
SELECT category, period, 'units', CAST(units AS double) FROM sales
UNION ALL
SELECT category, period, 'orders', CAST(orders AS double) FROM sales
UNION ALL
SELECT category, period, 'gross_margin_pct', 100 * CAST(gross_profit AS double) / CAST(revenue AS double) FROM sales
ORDER BY 1, 2, 3
