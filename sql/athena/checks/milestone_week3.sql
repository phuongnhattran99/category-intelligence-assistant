-- Week 3 milestone, answer key (week3-plan.md section 2).
--
-- Written apart from app/tools/sql on purpose: a check that reused the tool's
-- templates would agree with itself. Constants only - no parameters, no level
-- lookup - and a different shape: both categories in one pass, windows
-- partitioned by category, partitions instead of date ranges. The definitions
-- are the agreed ones: best sellers are the top tenth of a category by 2024
-- revenue, followed into both Q4s; out of stock is a Sunday snapshot with
-- units_on_hand = 0; days of supply is units on hand at the last snapshot of
-- the quarter over average units sold per day in it (92 days in Q4).
-- Sofas is a level-3 category; Area Rugs a level-2 one.
--
-- Every figure the model is shown for the milestone has a row here: net
-- revenue, units, orders and gross margin for Sofas (turn 1), out-of-stock
-- shares and days of supply for both categories (turns 2 and 3). Shares are
-- returned as fractions; scripts/check_query_sales.py compares.
--
--   uv run --group ingest python -m ingest.athena run sql/athena/checks/milestone_week3.sql
WITH products AS (
  SELECT product_id,
         CASE WHEN category_l3 = 'Sofas' THEN 'Sofas' ELSE 'Area Rugs' END AS category
  FROM dim_product
  WHERE category_l3 = 'Sofas' OR category_l2 = 'Area Rugs'
),
q4_sales AS (
  SELECT p.category, s.year,
         SUM(s.revenue) AS revenue,
         SUM(s.units) AS units,
         COUNT(DISTINCT s.order_id) AS orders,
         SUM(s.revenue - s.cost) AS gross_profit
  FROM fact_sales s
  JOIN products p ON p.product_id = s.product_id
  WHERE s.year IN (2024, 2025)
    AND s.month BETWEEN 10 AND 12
  GROUP BY 1, 2
),
cohort_revenue AS (
  SELECT p.category, s.product_id, SUM(s.revenue) AS revenue
  FROM fact_sales s
  JOIN products p ON p.product_id = s.product_id
  WHERE s.year = 2024
  GROUP BY 1, 2
),
cohort AS (
  SELECT category, product_id,
         NTILE(10) OVER (PARTITION BY category ORDER BY revenue DESC, product_id) AS decile
  FROM cohort_revenue
),
stock AS (
  SELECT c.category,
         CASE WHEN c.decile = 1 THEN 'top_tenth' ELSE 'rest' END AS product_group,
         i.year,
         AVG(CASE WHEN i.units_on_hand = 0 THEN 1.0 ELSE 0.0 END) AS share
  FROM fact_inventory i
  JOIN cohort c ON c.product_id = i.product_id
  WHERE i.year IN (2024, 2025)
    AND i.month BETWEEN 10 AND 12
  GROUP BY 1, 2, 3
),
snapshots AS (
  SELECT p.category, i.year, i.snapshot_date,
         SUM(i.units_on_hand) AS on_hand,
         ROW_NUMBER() OVER (
           PARTITION BY p.category, i.year ORDER BY i.snapshot_date DESC
         ) AS newest_first
  FROM fact_inventory i
  JOIN products p ON p.product_id = i.product_id
  WHERE i.year IN (2024, 2025)
    AND i.month BETWEEN 10 AND 12
  GROUP BY 1, 2, 3
)
SELECT 'net_revenue' AS measure, category, 'all' AS product_group, year,
       CAST(revenue AS double) AS value
FROM q4_sales WHERE category = 'Sofas'
UNION ALL
SELECT 'units', category, 'all', year, CAST(units AS double)
FROM q4_sales WHERE category = 'Sofas'
UNION ALL
SELECT 'orders', category, 'all', year, CAST(orders AS double)
FROM q4_sales WHERE category = 'Sofas'
UNION ALL
SELECT 'gross_margin_share', category, 'all', year,
       CAST(gross_profit AS double) / CAST(revenue AS double)
FROM q4_sales WHERE category = 'Sofas'
UNION ALL
SELECT 'out_of_stock_share', category, product_group, year, share FROM stock
UNION ALL
SELECT 'days_of_supply', n.category, 'all', n.year,
       CAST(n.on_hand AS double) / (CAST(q.units AS double) / 92)
FROM snapshots n
JOIN q4_sales q ON q.category = n.category AND q.year = n.year
WHERE n.newest_first = 1
ORDER BY 1, 2, 3, 4
