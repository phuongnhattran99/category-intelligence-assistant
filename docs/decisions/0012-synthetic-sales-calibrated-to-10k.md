# 0012. Simulated transactions on the real catalog, calibrated to the 10-K

- Status: Accepted. Verified on Athena 2026-11-15; read by `query_sales`
  since 2026-11-17; the inventory cost basis for GMROI measured on 2026-11-20
- Date: 2026-11-15

## Context

Category questions ("why did sofas fall this quarter?") need transactions. No
retailer publishes transactions against its catalog, and Wayfair's 10-K gives
only company totals (ADR 0007). The options were:

- real transactions from another retailer, which would not match the catalog;
- several sources stitched together;
- simulation, said plainly.

## Decision

`ingest/synth.py` simulates fiscal 2024 and 2025 on the 42,994 real WANDS
products, at 1:100 of Wayfair's scale:

- **Popularity comes from WANDS review counts.** That is a real heavy tail: the
  top 1% of products hold 38% of all reviews.
- **The simulation runs day by day, vectorised over products.** Daily demand
  is Poisson around popularity, multiplied by:
  - the Census seasonal index (furniture stores, series MRTSSM442USN, 2016-2025
    without 2020);
  - a weekday factor;
  - promotion effects: lift through an elasticity, cannibalisation within a
    level-3 category, and a post-promotion dip.
- **Inventory is simulated with sales.** A sale needs stock. Weekly
  replenishment has lead times and occasional supplier delays, so items run
  out: the fill rate is 96.4%.
- **Promotions:**
  - Way Day on its real dates;
  - US holiday events;
  - monthly category promotions.
- **Calibration:** the simulation runs three times. Each (year, month) is
  rescaled toward its revenue target; costs are then scaled once per year to
  hit the margin; each day's order lines are grouped into orders so that
  revenue / orders lands on the year's AOV.
- **Grain:** `fact_sales` holds one row per order line, with an `order_id`;
  `fact_inventory` is a weekly snapshot.
- **Every assumption is labelled.** `ingest/assumptions.py` marks each value
  SOURCED or ASSUMED, and column comments in Athena name the simulated columns.
- **Two planted scenarios give the evaluation known answers:**
  - S1: the best-selling sofas run out of stock in Q4 2025.
  - S2: area rugs are promoted harder in 2025.
- **GMROI values inventory at the cost of the snapshot's year** (decided
  2026-11-20, after measuring). Gross margin of the period ÷ average inventory
  at cost over the period's Sunday snapshots, not annualised. The
  `gmroi.sql` template prices each snapshot at `dim_product.unit_cost` times
  that year's cost factor, read back from `fact_sales` (Evidence).

## Evidence

Read back from Athena with `python -m ingest.athena check`:

| | 2024 | 2025 | 10-K, at 1:100 |
|---|---|---|---|
| Gross margin | 30.16% | 30.22% | 30.16% / 30.22% |
| Average order value | $299.26 | $311.64 | $300 / $312 |
| Q4 share of revenue | 26.4% | 26.5% | ~26.5% |
| Orders | 395,066 | 400,718 | ~395,000 / ~399,000 |

The scenarios as planted:

- **S1:** sofa revenue in Q4 2025 is 8.6% below Q4 2024 (+6.5% without S1),
  and the top sofas are out of stock on 31% of Q4 days, against 7.5% a year
  earlier.
- **S2:** area-rug margin falls from 37.9% to 34.7% while units rise only 8.3%.

Every line, order and cent that Athena reads matches the generator's
manifest. The same seed and input files produce the same output, to the cent,
on macOS arm64 and on Linux x86.

**S1 as the agent can see it.** The generator counts stock-outs per day, on
the sofas with the highest demand weight. The agent has only the Sunday
snapshots and no demand weights, so its "best sellers" are the top 10% of
products by prior-year revenue (`sql/athena/checks/s1_visibility.sql`,
2026-11-16):

| Q4 | Top 10% of sofas: snapshots out of stock | Other sofas |
|---|---|---|
| 2024 | 14.3% | 15.3% |
| 2025 | 30.1% | 17.1% |

The top group doubles while the rest barely moves. The level differs from the
generator's (14.3% against 7.5%) because the two measure different things.
That is why the milestone's answer key is computed on Athena and not taken
from the generator's report. `query_sales` matched that key (ADR 0010).

**The cost basis of inventory** (2026-11-20). The generator scales costs once
per year to hit the margin, so `dim_product.unit_cost` is one year's cost.
Read back from `fact_sales`, the factor is 1.0000 for 2025 and 0.9657 for
2024: `unit_cost` is the 2025 cost, and 2024's was 3.43% lower. Valuing 2024
inventory at `unit_cost` would inflate it by 3.55% and lower GMROI 2024 by
about 3.4%, so every GMROI comparison of 2025 with 2024 would show a false
rise of about 3.5%. With the factor, the template matched 15 of 15 GMROI
answers of the golden set, computed by SQL that shares no line with it.

## Alternatives considered

- **Another retailer's public transactions:** they do not join to WANDS
  products.
- **Independent random sales:** they get the distribution right and the
  business wrong. A furniture retailer at a 40% margin with an electronics-style
  Q4 is spotted in seconds.
- **Daily rows per product and store:** these cannot give AOV, because orders
  that hold several products would be counted more than once.

## Consequences

- Category answers are about simulated data. Provenance and the interface must
  say so.
- Category margins, prices and the category mix are judgement. One was
  corrected by hand: review counts alone put appliances at 14% of revenue,
  which was damped to about 5%.
- AOV cannot fall below the average line value, because an order holds at
  least one line. The generator names this when a target is missed.
- Anyone can rebuild the data from the repository and two public files.
- **The furniture mix is not calibrated to a public retailer** (decided
  2026-11-17). Ethan Allen's 10-K for fiscal 2026 (Note 4) splits its sales by
  product line. Mapping level-3 categories onto those lines is itself an
  assumption:

  | | Upholstery / (upholstery + case goods) |
  |---|---|
  | Ethan Allen, fiscal 2024-2026 | 62.0%-64.3% |
  | Simulated Furniture, 2025 | 26%-30%, by where office chairs and daybeds go |

  The difference is recorded, not corrected, for four reasons:
  - Ethan Allen is a premium brand that makes most of what it sells, much of
    it custom upholstery.
  - The generator's demand comes from WANDS review counts, so from Wayfair's
    own customers.
  - No public source gives Wayfair's mix.
  - Margins already follow the rule of not borrowing another company's
    figures.

  Rejected: weighting by product line, then regenerating and re-checking. That
  is about half a day of work, and it would change the milestone's answers.

## Revisit when

A public source for Wayfair's category mix appears, or the generator changes
how it scales costs (the GMROI factors are read back, but the golden answers
assume the current scaling). The evaluation has used S1 and S2 as answers
since week 4: nine golden-set items (ADR 0015).
