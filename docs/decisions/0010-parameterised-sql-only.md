# 0010. The agent never writes SQL; it fills the parameters of reviewed templates

- Status: Accepted. `query_sales` built 2026-11-17, and it matched a separate
  answer key on Athena
- Date: 2026-10-17. Restated 2026-11-15 with the Athena tables in place, and
  2026-11-18 with the tool built and measured

## Context

Category questions are answered from Athena: `fact_sales`, `fact_inventory` and
`dim_product` (ADR 0012). Letting the model write SQL is tempting and
dangerous for three reasons:

- it opens an injection surface;
- it produces queries that look right and are wrong, such as a missing filter
  or a fanned-out join;
- an unbounded scan is a billing event, because Athena charges by bytes scanned.

## Decision

- **Tools take typed parameters, validated by Pydantic** (`SalesQuery` in
  `app/agent/plan.py`):
  - an analysis from a fixed list. `category_summary` gives net revenue,
    units, orders and gross margin. `inventory_health` gives the share of
    weekly snapshots out of stock, for the top 10% of products by prior-year
    revenue and for the rest, plus days of supply;
  - one to five category names, as the user says them;
  - a date range;
  - a comparison: none, the previous period, or the same period last year.
- **The model names a category; the catalog decides its level.**
  - An allow-list built from `dim_product` maps each name to its level and
    canonical name (`app/tools/data/categories.json`, built by
    `python -m ingest.category_list`).
  - Only canonical names from that list reach SQL, so model text never
    reaches a query, escaped or not.
  - An unknown name returns `unknown category` with up to three close matches,
    and no query runs.
- **Each analysis maps to a reviewed SQL template** (`app/tools/sql/`).
  Values are passed as Athena execution parameters **and** rendered as
  literals. Strings are quoted with their quotes doubled, dates are written as
  `CAST('…' AS DATE)`, and integers go through `int()`. The reason is in the
  evidence: Athena parses a parameter as an expression.
- **The tool computes changes**, absolute and in percent, and returns them
  with the figures.
  - The answer quotes a figure instead of deriving one, and the gate
    (ADR 0005) grounds it directly.
  - Query ids, levels and ISO dates go to the provenance, not into what the
    model reads, because their stray digits would join the grounding set.
- **Each result carries its provenance**: the SQL that ran and the Athena
  query id.
- **Result reuse for 60 minutes.** Athena keys it on the parameter values.
- **A ceiling on rows returned, not on rows scanned.**
  - Templates fetch `LIMIT 201`, a constant: Athena's guide does not say that
    a `?` may stand in `LIMIT`.
  - Above 200 rows the tool returns `requires_confirmation` and asks for a
    narrower question, instead of filling the prompt.
- **Defence in depth, already in Terraform:**
  - the workgroup enforces a scan ceiling of 1 GiB per query;
  - the application role may query only its own workgroup and read the
    catalogue.

## Evidence

- **Injection, 2026-11-16** (`scripts/spike_athena.py`).
  - Passed as an execution parameter without escaping, the value
    `'Sofas' OR '1'='1'` failed with `TYPE_MISMATCH: Logical expression term
    must evaluate to a boolean (actual: varchar(5))`.
  - Escaped, a value containing quotes ran and matched no row.
  - The error shows Athena placing the parameter at the `?` as an expression.
    The `OR` stayed inside the operand of `=` and could not become a top-level
    condition. That stops this attack, but a parameter is still code: a valid
    expression, such as a subquery, might be accepted. That was not tried.
  - Hence escaping **and** the allow-list. This is one test, not an AWS
    guarantee.
- **Reuse follows the values** (same day). With the same parameters, the
  result was reused and 0 MB was scanned. With another category (Sectionals)
  or another quarter, the query ran again, scanning 2.3-2.4 MB, and returned
  different results.
- **The answer key** (2026-11-17). `scripts/check_query_sales.py` compares the
  tool with `sql/athena/checks/milestone_week3.sql`, which uses constants and a
  different structure, so the templates are not checked against themselves.
  - It matched 6 of 6 milestone figures, then 10 of 10 once orders, gross
    margin and days of supply were added.
  - The second run reused all five queries: 0 MB scanned, and 3.01 s down to
    1.14 s.
- **Two details had only been read in the documentation until then.** Athena
  accepted 22 `?` in one query, and dates as `CAST('…' AS DATE)`.
- **Under the application role.** The milestone ran on Lambda under it on
  2026-11-18 (ADR 0003).

## Alternatives considered

- **Free-form text-to-SQL with a read-only role:** read-only stops writes. It
  does not stop wrong answers or expensive scans.
- **A semantic-layer product:** more infrastructure than the question set needs.
- **A ceiling on estimated rows scanned.** The first version of this record
  asked for confirmation above an estimated 100,000 rows. At 1:100 scale a
  month holds about 39,000 rows, and a quarter-on-quarter comparison scans
  about 230,000, so every milestone question would have asked for
  confirmation. The real cost here is prompt tokens; the workgroup already
  bounds scans.
- **One query for several categories, with `VALUES (?, ?), …`.** It is
  untested whether Athena takes parameters there, and it loses reuse per
  category.
- **A category level that the model fills in.** The milestone mixes levels:
  Sofas is level 3 in WANDS, Area Rugs level 2. The first draft of the schema
  used level 2 for Sofas, which would have matched nothing.

## Consequences

- A question that no template covers is refused, or it needs a new template.
  Coverage grows through review, not at runtime.
- **There are only two analyses.** Adding one changes the planner's schema,
  which is a measured contract (ADR 0013). GMROI, planned alongside
  `inventory_health`, was not built.
- **The allow-list is a file built from the data and committed with the
  code.** A `.gitignore` rule for `data/` once kept it out of a commit with no
  warning. A test now loads the shipped list and expects Sofas at level 3 and
  Area Rugs at level 2.
- **One query per category and analysis, all in parallel.** Queries carried
  over from the previous turn hit the reuse cache.
- **A reused result can be up to an hour old.** The simulated tables never
  change, so that is safe now. It stops being safe once data is loaded during
  the day.

## Revisit when

- Evaluation shows many legitimate questions falling outside the templates.
- A new analysis or tool joins the plan.
- Tables start changing during the day (result reuse).
