-- query_sales, analysis inventory_health, second query: days of supply for the
-- whole category. Days of supply = units on hand at the last snapshot of the
-- period / average units sold per day over the period; the division happens in
-- app/tools/query_sales.py, from the two sums returned here.
--
-- Parameters, in order:
--   level, category name
--   current start, current end                     labels sales rows
--   first year, last year, first month, last month
--   current start, current end, comparison start, comparison end
--   current start, current end                     labels snapshot rows
--   first year, last year, first month, last month
--   current start, current end, comparison start, comparison end
WITH products AS (
  SELECT p.product_id
  FROM dim_product p
  WHERE CASE ? WHEN 1 THEN p.category_l1 WHEN 2 THEN p.category_l2 ELSE p.category_l3 END = ?
),
sold AS (
  SELECT
    CASE WHEN s.order_date BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS period,
    SUM(s.units) AS units_sold
  FROM fact_sales s
  JOIN products p ON p.product_id = s.product_id
  WHERE s.year BETWEEN ? AND ?
    AND s.month BETWEEN ? AND ?
    AND (s.order_date BETWEEN ? AND ? OR s.order_date BETWEEN ? AND ?)
  GROUP BY 1
),
stock AS (
  SELECT
    CASE WHEN i.snapshot_date BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS period,
    i.snapshot_date,
    SUM(i.units_on_hand) AS units_on_hand
  FROM fact_inventory i
  JOIN products p ON p.product_id = i.product_id
  WHERE i.year BETWEEN ? AND ?
    AND i.month BETWEEN ? AND ?
    AND (i.snapshot_date BETWEEN ? AND ? OR i.snapshot_date BETWEEN ? AND ?)
  GROUP BY 1, 2
),
closing AS (
  SELECT period, MAX(snapshot_date) AS last_snapshot, MAX_BY(units_on_hand, snapshot_date) AS units_on_hand
  FROM stock
  GROUP BY period
)
SELECT c.period, CAST(c.last_snapshot AS varchar) AS last_snapshot, c.units_on_hand,
       COALESCE(s.units_sold, 0) AS units_sold
FROM closing c
LEFT JOIN sold s ON s.period = c.period
ORDER BY 1 DESC
LIMIT 201
