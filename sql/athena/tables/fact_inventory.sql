-- Weekly stock snapshot per product, taken at the end of each Sunday.
-- Days of supply = units_on_hand / average daily units sold over a trailing
-- window from fact_sales. Value it at dim_product.unit_cost for GMROI.
CREATE EXTERNAL TABLE IF NOT EXISTS fact_inventory (
  product_id     string COMMENT 'joins dim_product.product_id',
  snapshot_date  date   COMMENT 'SIMULATED: a Sunday',
  units_on_hand  int    COMMENT 'SIMULATED',
  units_on_order int    COMMENT 'SIMULATED: ordered from the supplier, not yet received'
)
COMMENT 'SIMULATED weekly inventory, consistent with fact_sales: a sale needs stock'
PARTITIONED BY (`year` int, `month` int)
STORED AS PARQUET
LOCATION 's3://{{bucket}}/curated/fact_inventory/'
TBLPROPERTIES (
  'projection.enabled' = 'true',
  'projection.year.type' = 'integer',
  'projection.year.range' = '2024,2025',
  'projection.month.type' = 'integer',
  'projection.month.range' = '1,12',
  'projection.month.digits' = '2',
  'storage.location.template' = 's3://{{bucket}}/curated/fact_inventory/year=${year}/month=${month}/',
  'is_synthetic' = 'true'
)
