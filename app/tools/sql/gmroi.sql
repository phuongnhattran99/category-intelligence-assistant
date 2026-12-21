-- query_sales, analysis gmroi: gross profit and the average inventory at cost
-- for one category in the current period and the comparison period. GMROI =
-- gross profit / average inventory at cost, for the period, not annualized;
-- the division happens in app/tools/query_sales.py, from the two figures here.
--
-- Inventory at cost uses the unit cost of the snapshot's year (D7, measured
-- 20/11): dim_product.unit_cost is the 2025 cost, and fact_sales.cost is units
-- x the cost of the sale's year, so each year's factor is read back from
-- fact_sales as cost / (units x 2025 unit cost) - 0.9657 for 2024, 1.0 for
-- 2025. Valued at the 2025 cost, 2024 inventory would be 3.6% too high.
--
-- Parameters, in order:
--   level, category name
--   current start, current end                     labels sales rows
--   first year, last year, first month, last month
--   current start, current end, comparison start, comparison end
--   current start, current end                     labels snapshot rows
--   first year, last year, first month, last month
--   current start, current end, comparison start, comparison end
--   first year, last year                          years of the cost factors
WITH products AS (
  SELECT p.product_id, p.unit_cost
  FROM dim_product p
  WHERE CASE ? WHEN 1 THEN p.category_l1 WHEN 2 THEN p.category_l2 ELSE p.category_l3 END = ?
),
profit AS (
  SELECT
    CASE WHEN s.order_date BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS period,
    SUM(s.revenue - s.cost) AS gross_profit
  FROM fact_sales s
  JOIN products p ON p.product_id = s.product_id
  WHERE s.year BETWEEN ? AND ?
    AND s.month BETWEEN ? AND ?
    AND (s.order_date BETWEEN ? AND ? OR s.order_date BETWEEN ? AND ?)
  GROUP BY 1
),
weekly AS (
  SELECT
    CASE WHEN i.snapshot_date BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS period,
    i.year,
    i.snapshot_date,
    SUM(i.units_on_hand * p.unit_cost) AS at_2025_cost
  FROM fact_inventory i
  JOIN products p ON p.product_id = i.product_id
  WHERE i.year BETWEEN ? AND ?
    AND i.month BETWEEN ? AND ?
    AND (i.snapshot_date BETWEEN ? AND ? OR i.snapshot_date BETWEEN ? AND ?)
  GROUP BY 1, 2, 3
),
cost_factor AS (
  SELECT s.year,
         CAST(SUM(s.cost) AS double) / CAST(SUM(s.units * d.unit_cost) AS double) AS factor
  FROM fact_sales s
  JOIN dim_product d ON d.product_id = s.product_id
  WHERE s.year BETWEEN ? AND ?
  GROUP BY 1
)
SELECT
  w.period,
  COUNT(*) AS snapshots,
  AVG(CAST(w.at_2025_cost AS double) * f.factor) AS average_inventory_at_cost,
  MAX(g.gross_profit) AS gross_profit
FROM weekly w
JOIN cost_factor f ON f.year = w.year
LEFT JOIN profit g ON g.period = w.period
GROUP BY 1
ORDER BY 1 DESC
LIMIT 201
