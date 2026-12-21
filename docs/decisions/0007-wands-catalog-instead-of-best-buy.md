# 0007. Use the WANDS (Wayfair) catalog; drop the Best Buy API

- Status: Accepted
- Date: 2026-11-11

## Context

The first design used the Best Buy Products API for the catalog and its
prices. Its terms forbid caching data for more than 72 hours and forbid
derivative works. This project must do both: snapshot the catalog to S3,
embed it, and build simulated sales on top of it.

A second rule from 2026-10-17 still stands for any outside source: a public
demo never proxies a third-party API. The demo reads snapshots that an ingest
job created.

## Decision

The catalog is **WANDS**, the Wayfair ANnotation DataSet (MIT licence):

- 42,994 products with name, class, category hierarchy, description and
  features;
- 480 search queries;
- 233,448 human relevance labels.

The domain becomes home furnishings, and the company filing becomes Wayfair's
10-K.

## Consequences

- **The catalog and the retrieval benchmark are the same dataset.** NDCG on
  WANDS measures this system, not a retrieval engine in general.
- **Everything Best Buy satisfied implicitly had to be checked again on
  Wayfair:**
  - Margins: electronics run at 5-15%; Wayfair's gross margin is 30.2%.
  - Seasonality: furniture has no electronics-style Q4 peak. Q4 is about 26.5%
    of the year.
  - Revenue by category: Wayfair's 10-K has none, only U.S. and
    International.

  Category questions are therefore answered from simulated data (ADR 0012),
  and company questions from the 10-K.
- WANDS has no prices. Prices and costs are simulated and labelled as such.
- What the real file holds:
  - Hierarchy levels are separated by " / " (a bare "/" also appears inside level names).
  - 1,556 products have no hierarchy at all.
  - "Sofas" sit at level 3, not level 2.
- No external API is called at request time.

## Revisit when

A catalog with real prices, a licence that allows snapshots and derivative
work, and relevance labels becomes available.
