# iowa — fresh Phase 0 audit

A row is a state wholesale invoice line. Buyer=store number; product=item number. Order=store-day proxy, since native invoice granularity changes. Quantity=bottles; paid price=sales dollars/bottles. Recorded state retail is retained when present; not filled from paid prices. Case pack is bottles/case. Exact overlap copies across parts are set aside, with within-part multiplicity retained.

Claim level: CONSISTENT-WITH for record semantics; no causal or consumption claims.

## Provenance

Only user-supplied raw files were used. SHA-256 checks and exact per-member counts are in [raw inventory](../../../results/p0/restart/raw_inventory.csv). File modification times are not authenticated download dates. Original download dates: UNCONFIRMED.

See [sources and institutional rules](../../phase0_sources.md) for source sections, licence status and unconfirmed facts.

## Field dictionary

| Field | Type as read | Meaning |
|---|---|---|
| invoice_id | VARCHAR | Native invoice identifier; granularity and format must be checked over 2025; not assumed to identify a whole order. |
| ordered_on | VARCHAR | Recorded order date; not assumed to be a delivery timestamp. |
| store_no | VARCHAR | State store identifier; buyer key, retained as text. |
| store_name | VARCHAR | Recorded store business name. |
| store_address | VARCHAR | Recorded store street address. |
| store_city | VARCHAR | Recorded store city. |
| store_zip_code | VARCHAR | Store ZIP code; identifier, not a continuous number. |
| county_fips_code | VARCHAR | Recorded county FIPS geographic code. |
| county_name | VARCHAR | Recorded county name. |
| category_code | VARCHAR | State product category code. |
| category_name | VARCHAR | State product category label. |
| vendor_number | VARCHAR | Supplier identifier in state system. |
| vendor_name | VARCHAR | Supplier business name. |
| item_no | VARCHAR | State product item identifier; not brand-family identifier. |
| im_desc | VARCHAR | Recorded item description. |
| pack | VARCHAR | Number of bottles per case; not cases purchased. |
| bottle_volume_ml | VARCHAR | Volume per bottle in millilitres. |
| state_bottle_cost | VARCHAR | Recorded state's acquisition cost per bottle; preserve missingness. |
| state_bottle_retail | VARCHAR | Recorded state selling price per bottle to retailer; not consumer shelf price. |
| sales_bottles | VARCHAR | Signed bottles on the invoice line; negative transactions are separated. |
| sales_dollars | VARCHAR | Signed recorded line sales amount in USD; division by bottles gives a paid-price diagnostic. |
| sales_liters | VARCHAR | Signed recorded line volume in litres; test against bottles times bottle volume. |
| sales_gallons | VARCHAR | Signed recorded line volume in US gallons; not a quantity count. |

## Cleaning waterfall

| Step | Set aside | Remaining | Reason |
|---|---:|---:|---|
| raw | 0 | 14421134 | Faithful rows |
| duplicate_artifact | 1512705 | 12908429 | Exact cross-part or cross-sheet copy; within-source multiplicity preserved. |
| return_or_cancellation | 10165 | 12898264 | Negative transaction or explicit cancellation prefix; retained separately. |
| nonmerchandise_or_adjustment | 0 | 12898264 | Nonstandard merchandise code or bad-debt prefix; retained for review. |
| invalid_or_nonpositive | 0 | 12898264 | Unparseable required date/value or nonpositive purchase value; retained for review. |
| order_identity_conflict | 0 | 12898264 | Recorded order spans multiple buyers or dates; quarantine the complete order. |

## Evidence and limits

All columns have missingness, parse-failure counts, zero/negative counts, ranges, top values and monthly profiles in `results/p0/restart/iowa*`. Auxiliary tables have separate profiles. `*_coverage.csv` reports date coverage.

Lineage fields identify the immutable source and one-based raw row. Every raw transaction is in exactly one of verified.parquet or set_aside.parquet. Problems are preserved as flags or named dispositions. Never interpret the table name “verified” as verification of posted prices, inventory, product identity or a structural model.

Read `plan_facts.csv` methods before comparing old numbers: earlier sample definitions were unspecified. Boundary years, short spells and survival selection can change descriptive slopes. No confidence intervals or causal claims are made at this gate.
