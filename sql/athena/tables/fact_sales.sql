-- Order lines, simulated on the real catalog. One row per product in an order.
-- Average order value is SUM(revenue) / COUNT(DISTINCT order_id).
-- Partition projection: Athena computes the year/month partitions from the
-- ranges below, so no MSCK REPAIR or Glue partition is ever needed. Widen
-- the year range when the generator covers more years.
CREATE EXTERNAL TABLE IF NOT EXISTS fact_sales (
  order_id   bigint        COMMENT 'SIMULATED order id, unique across years',
  order_date date          COMMENT 'SIMULATED',
  product_id string        COMMENT 'joins dim_product.product_id',
  store_id   string        COMMENT 'SIMULATED: online, or store_01 to store_12',
  units      int           COMMENT 'SIMULATED',
  revenue    decimal(12,2) COMMENT 'SIMULATED: units x selling price after any discount',
  cost       decimal(12,2) COMMENT 'SIMULATED: units x the unit cost of that year',
  promo_flag boolean       COMMENT 'SIMULATED: the product was discounted that day'
)
COMMENT 'SIMULATED transactions, 1:100 of Wayfair FY2024-FY2025, calibrated to the 10-K'
PARTITIONED BY (`year` int, `month` int)
STORED AS PARQUET
LOCATION 's3://{{bucket}}/curated/fact_sales/'
TBLPROPERTIES (
  'projection.enabled' = 'true',
  'projection.year.type' = 'integer',
  'projection.year.range' = '2024,2025',
  'projection.month.type' = 'integer',
  'projection.month.range' = '1,12',
  'projection.month.digits' = '2',
  'storage.location.template' = 's3://{{bucket}}/curated/fact_sales/year=${year}/month=${month}/',
  'is_synthetic' = 'true'
)
