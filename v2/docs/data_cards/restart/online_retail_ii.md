# online_retail_ii — fresh Phase 0 audit

A row is an invoice product line. Order=recorded invoice; buyer=recorded customer when available. Missing IDs are unidentified customers, not verified guests or a verified price list. Quantity=items, price=recorded paid unit price. Posted quantity schedules are unobserved. Within-sheet exact repeats remain flagged as candidates; only cross-sheet copies, if sheet provenance exists, are set aside. Nonstandard stock codes are retained separately for review, not conclusively declared non-products.

Claim level: CONSISTENT-WITH for record semantics; no causal or consumption claims.

## Provenance

Only user-supplied raw files were used. SHA-256 checks and exact per-member counts are in [raw inventory](../../../results/p0/restart/raw_inventory.csv). File modification times are not authenticated download dates. Original download dates: UNCONFIRMED.

See [sources and institutional rules](../../phase0_sources.md) for source sections, licence status and unconfirmed facts.

## Field dictionary

| Field | Type as read | Meaning |
|---|---|---|
| Invoice | VARCHAR | Recorded invoice identifier; C prefix indicates cancellation per UCI documentation; A prefix reviewed as adjustment. |
| StockCode | VARCHAR | Recorded stock identifier; service/adjustment codes can coexist with merchandise. |
| Description | VARCHAR | Recorded stock description; may vary for the same code. |
| Quantity | BIGINT | Signed quantity of items in the invoice line. |
| InvoiceDate | TIMESTAMP | Recorded invoice timestamp; retains source precision in faithful copies. |
| Price | DOUBLE | Recorded unit price in GBP; transaction price, not directly an observed posted menu. |
| Customer ID | DOUBLE | Customer identifier; missing does not establish guest status or price-list access. |
| Country | VARCHAR | Recorded customer country. |
| Sheet | VARCHAR | Source yearly worksheet provenance supplied in local Parquet; used to identify exact cross-sheet copies. |

## Cleaning waterfall

| Step | Set aside | Remaining | Reason |
|---|---:|---:|---|
| raw | 0 | 1067371 | Faithful rows |
| duplicate_artifact | 22523 | 1044848 | Exact cross-part or cross-sheet copy; within-source multiplicity preserved. |
| return_or_cancellation | 22558 | 1022290 | Negative transaction or explicit cancellation prefix; retained separately. |
| nonmerchandise_or_adjustment | 4539 | 1017751 | Nonstandard merchandise code or bad-debt prefix; retained for review. |
| invalid_or_nonpositive | 2603 | 1015148 | Unparseable required date/value or nonpositive purchase value; retained for review. |
| order_identity_conflict | 0 | 1015148 | Recorded order spans multiple buyers or dates; quarantine the complete order. |

## Evidence and limits

All columns have missingness, parse-failure counts, zero/negative counts, ranges, top values and monthly profiles in `results/p0/restart/online_retail_ii*`. Auxiliary tables have separate profiles. `*_coverage.csv` reports date coverage.

Lineage fields identify the immutable source and one-based raw row. Every raw transaction is in exactly one of verified.parquet or set_aside.parquet. Problems are preserved as flags or named dispositions. Never interpret the table name “verified” as verification of posted prices, inventory, product identity or a structural model.

Read `plan_facts.csv` methods before comparing old numbers: earlier sample definitions were unspecified. Boundary years, short spells and survival selection can change descriptive slopes. No confidence intervals or causal claims are made at this gate.
