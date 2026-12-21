-- query_sales, analysis inventory_health: how often the category's best sellers
-- were out of stock, against the rest of the category.
--
-- Best sellers are the top tenth of the category's products by revenue in the
-- ranking year: the year before the current period starts, never earlier than
-- the first year of data. The same products are followed in both periods, so a
-- change is about the same products, not a different list. A snapshot is a
-- Sunday in fact_inventory; out of stock means units_on_hand = 0. For Sofas in
-- Q4 2025 against Q4 2024 this is the definition in
-- sql/athena/checks/s1_visibility.sql.
--
-- Parameters, in order:
--   level, category name
--   ranking year
--   current start, current end                     labels each row
--   first year, last year, first month, last month
--   current start, current end, comparison start, comparison end
WITH category_revenue AS (
  SELECT s.product_id, SUM(s.revenue) AS revenue
  FROM fact_sales s
  JOIN dim_product p ON p.product_id = s.product_id
  WHERE CASE ? WHEN 1 THEN p.category_l1 WHEN 2 THEN p.category_l2 ELSE p.category_l3 END = ?
    AND s.year = ?
  GROUP BY s.product_id
),
ranked AS (
  SELECT product_id, NTILE(10) OVER (ORDER BY revenue DESC, product_id) AS decile
  FROM category_revenue
)
SELECT
  CASE WHEN i.snapshot_date BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS period,
  CASE WHEN r.decile = 1 THEN 'top_tenth' ELSE 'rest' END AS product_group,
  COUNT(*) AS snapshots,
  SUM(CASE WHEN i.units_on_hand = 0 THEN 1 ELSE 0 END) AS out_of_stock
FROM fact_inventory i
JOIN ranked r ON r.product_id = i.product_id
WHERE i.year BETWEEN ? AND ?
  AND i.month BETWEEN ? AND ?
  AND (i.snapshot_date BETWEEN ? AND ? OR i.snapshot_date BETWEEN ? AND ?)
GROUP BY 1, 2
ORDER BY 1 DESC, 2 DESC
LIMIT 201
