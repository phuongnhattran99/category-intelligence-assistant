-- The three 10-K benchmarks, per fiscal year, read back from Athena.
-- `python -m ingest.athena check` runs this and compares the result with
-- the targets in ingest.assumptions and with the generator's manifest.
SELECT
  year,
  COUNT(*) AS lines,
  COUNT(DISTINCT order_id) AS orders,
  CAST(SUM(revenue) AS double) AS revenue,
  CAST(SUM(cost) AS double) AS cost,
  1 - CAST(SUM(cost) AS double) / CAST(SUM(revenue) AS double) AS gross_margin,
  CAST(SUM(revenue) AS double) / COUNT(DISTINCT order_id) AS aov,
  CAST(SUM(CASE WHEN month >= 10 THEN revenue ELSE 0 END) AS double)
    / CAST(SUM(revenue) AS double) AS q4_share
FROM fact_sales
GROUP BY year
ORDER BY year
