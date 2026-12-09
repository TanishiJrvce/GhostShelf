# austin — fresh Phase 0 audit

A row is a purchase-order commodity line. Order=purchase_order; buyer=four-digit department-code proxy (UNCONFIRMED). Product=commodity group, not a unique SKU. Amount-only purchases remain usable for order totals; unit price and quantity stay null when missing. Units can differ across lines. Vendor=vendor_code. Contract delivery orders are a chosen channel, not a control group.

Claim level: CONSISTENT-WITH for record semantics; no causal or consumption claims.

## Provenance

Only user-supplied raw files were used. SHA-256 checks and exact per-member counts are in [raw inventory](../../../results/p0/restart/raw_inventory.csv). File modification times are not authenticated download dates. Original download dates: UNCONFIRMED.

See [sources and institutional rules](../../phase0_sources.md) for source sections, licence status and unconfirmed facts.

## Field dictionary

| Field | Type as read | Meaning |
|---|---|---|
| commodity | VARCHAR | NIGP commodity classification; not a unique product SKU. |
| commodity_description | VARCHAR | Commodity classification label. |
| extended_description | VARCHAR | Free-text description of the ordered goods/services. |
| quantity | VARCHAR | Recorded quantity in unit_of_measure; often missing for amount-only lines. |
| unit_of_measure | VARCHAR | Recorded quantity unit code. |
| unit_of_meas_desc | VARCHAR | Recorded unit description. |
| unit_price | VARCHAR | Recorded price per specified unit in USD; may be absent. |
| itm_tot_am | VARCHAR | Recorded line total in USD; use for order-value aggregation. |
| master_agreement | VARCHAR | Related master agreement identifier, when recorded. |
| contract_name | VARCHAR | Recorded contract description/name. |
| purchase_order | VARCHAR | Native order identifier; prefix is candidate purchasing channel, following four digits candidate department code. |
| award_date | VARCHAR | Recorded order award date, not consumption or delivery date. |
| vendor_code | VARCHAR | Vendor identifier. |
| lgl_nm | VARCHAR | Vendor legal name. |
| ad_ln_1 | VARCHAR | Vendor address line one. |
| ad_ln_2 | VARCHAR | Vendor address line two. |
| city | VARCHAR | Vendor city. |
| st | VARCHAR | Vendor state/region. |
| zip | VARCHAR | Vendor postal code. |
| ctry | VARCHAR | Vendor country code. |
| data_build_date | VARCHAR | Publisher data-build timestamp; not authenticated local download date. |

## Cleaning waterfall

| Step | Set aside | Remaining | Reason |
|---|---:|---:|---|
| raw | 0 | 68546 | Faithful rows |
| duplicate_artifact | 0 | 68546 | Exact cross-part or cross-sheet copy; within-source multiplicity preserved. |
| return_or_cancellation | 0 | 68546 | Negative transaction or explicit cancellation prefix; retained separately. |
| nonmerchandise_or_adjustment | 0 | 68546 | Nonstandard merchandise code or bad-debt prefix; retained for review. |
| invalid_or_nonpositive | 0 | 68546 | Unparseable required date/value or nonpositive purchase value; retained for review. |
| order_identity_conflict | 0 | 68546 | Recorded order spans multiple buyers or dates; quarantine the complete order. |

## Evidence and limits

All columns have missingness, parse-failure counts, zero/negative counts, ranges, top values and monthly profiles in `results/p0/restart/austin*`. Auxiliary tables have separate profiles. `*_coverage.csv` reports date coverage.

Lineage fields identify the immutable source and one-based raw row. Every raw transaction is in exactly one of verified.parquet or set_aside.parquet. Problems are preserved as flags or named dispositions. Never interpret the table name “verified” as verification of posted prices, inventory, product identity or a structural model.

Read `plan_facts.csv` methods before comparing old numbers: earlier sample definitions were unspecified. Boundary years, short spells and survival selection can change descriptive slopes. No confidence intervals or causal claims are made at this gate.
