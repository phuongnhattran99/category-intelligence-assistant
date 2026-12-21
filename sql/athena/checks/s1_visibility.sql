-- Week 3, day 1: is planted scenario S1 visible in what the agent can read?
--
-- The generator counts a stockout on any day when demand for one of the top
-- 10% of sofas (ranked by demand weight) exceeded stock, and reports 7.5% of
-- Q4 product-days in 2024 against 31.0% in 2025. The agent has neither daily
-- stock nor demand weights. It has Sunday snapshots in fact_inventory, and
-- "best-selling sofas" can only mean the top tenth by revenue. If the share of
-- empty snapshots does not rise clearly from Q4 2024 to Q4 2025, the second
-- milestone question has no evidence to find, and the data needs fixing before
-- the templates are written.
--
--   uv run --group ingest python -m ingest.athena run sql/athena/checks/s1_visibility.sql
WITH sofa_revenue AS (
  SELECT s.product_id, SUM(s.revenue) AS revenue
  FROM fact_sales s
  JOIN dim_product p ON p.product_id = s.product_id
  WHERE p.category_l3 = 'Sofas'
    AND s.year = 2024
  GROUP BY s.product_id
),
ranked AS (
  SELECT product_id, NTILE(10) OVER (ORDER BY revenue DESC, product_id) AS decile
  FROM sofa_revenue
)
SELECT i.year,
       CASE WHEN r.decile = 1 THEN 'top tenth' ELSE 'other sofas' END AS sofas,
       COUNT(*) AS snapshots,
       SUM(CASE WHEN i.units_on_hand = 0 THEN 1 ELSE 0 END) AS empty,
       ROUND(AVG(CASE WHEN i.units_on_hand = 0 THEN 1.0 ELSE 0.0 END), 4) AS empty_share
FROM fact_inventory i
JOIN ranked r ON r.product_id = i.product_id
WHERE i.year IN (2024, 2025)
  AND i.month BETWEEN 10 AND 12
GROUP BY 1, 2
ORDER BY 2 DESC, 1
