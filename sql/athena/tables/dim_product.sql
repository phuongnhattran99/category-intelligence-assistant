-- Product dimension: the real WANDS catalog with simulated prices and costs.
-- Written by ingest.synth; created by `python -m ingest.athena create`.
-- {{bucket}} is filled in by the runner; nothing else is templated.
CREATE EXTERNAL TABLE IF NOT EXISTS dim_product (
  product_id     string        COMMENT 'real: WANDS product_id',
  product_name   string        COMMENT 'real: WANDS',
  product_class  string        COMMENT 'real: WANDS; several classes are joined by |',
  category_path  string        COMMENT 'real: WANDS category hierarchy as written',
  category_l1    string        COMMENT 'real; Uncategorized when WANDS has no hierarchy',
  category_l2    string        COMMENT 'real; Unspecified when the path is shorter',
  category_l3    string        COMMENT 'real; Unspecified when the path is shorter. Sofas sit here',
  list_price     decimal(10,2) COMMENT 'SIMULATED: WANDS has no prices. 2025 list price',
  unit_cost      decimal(10,2) COMMENT 'SIMULATED: 2025 unit cost, calibrated to the 10-K gross margin',
  average_rating double        COMMENT 'real: WANDS',
  review_count   int           COMMENT 'real: WANDS'
)
COMMENT 'Real WANDS catalog (MIT); list_price and unit_cost are simulated'
STORED AS PARQUET
LOCATION 's3://{{bucket}}/curated/dim_product/'
TBLPROPERTIES ('is_synthetic' = 'prices and costs only')
