-- query_sales, analysis category_summary: net revenue, units, orders and gross
-- profit for one category in the current period and the comparison period.
--
-- Every value is an execution parameter bound in app/tools/query_sales.py, so
-- this text never changes with the question (ADR 0010). The category name
-- comes from the catalog allow-list, never from model output (D8). The year
-- and month bounds only prune partitions; the date ranges decide what counts.
--
-- LIMIT is a constant, not a parameter: Athena's guide does not say a `?` may
-- stand there, and 201 is ROW_LIMIT + 1 in query_sales.py (D7), pinned by a test.
--
-- Parameters, in order:
--   current start, current end                     labels each row
--   level (1, 2 or 3), category name
--   first year, last year, first month, last month
--   current start, current end, comparison start, comparison end
SELECT
  CASE WHEN s.order_date BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS period,
  SUM(s.revenue) AS net_revenue,
  SUM(s.units) AS units,
  COUNT(DISTINCT s.order_id) AS orders,
  SUM(s.revenue - s.cost) AS gross_profit
FROM fact_sales s
JOIN dim_product p ON p.product_id = s.product_id
WHERE CASE ? WHEN 1 THEN p.category_l1 WHEN 2 THEN p.category_l2 ELSE p.category_l3 END = ?
  AND s.year BETWEEN ? AND ?
  AND s.month BETWEEN ? AND ?
  AND (s.order_date BETWEEN ? AND ? OR s.order_date BETWEEN ? AND ?)
GROUP BY 1
ORDER BY 1 DESC
LIMIT 201
