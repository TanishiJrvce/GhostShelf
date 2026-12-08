# amazon — fresh Phase 0 audit

A row is a reported purchase line, not an order. No order identifier exists; no date-based order is invented. Buyer=survey response ID; product=ASIN/ISBN. Quantity=listing units, paid price=price per listing unit. Physical units and pack size require audited title parsing. Exact repeats are retained because no order ID proves duplication. Survey is auxiliary household data; fields.csv supplies survey question wording. Purchases elsewhere are unobserved.

Claim level: CONSISTENT-WITH for record semantics; no causal or consumption claims.

## Provenance

Only user-supplied raw files were used. SHA-256 checks and exact per-member counts are in [raw inventory](../../../results/p0/restart/raw_inventory.csv). File modification times are not authenticated download dates. Original download dates: UNCONFIRMED.

See [sources and institutional rules](../../phase0_sources.md) for source sections, licence status and unconfirmed facts.

## Field dictionary

| Field | Type as read | Meaning |
|---|---|---|
| Order Date | VARCHAR | Reported purchase date; does not identify an order. |
| Purchase Price Per Unit | VARCHAR | Recorded USD price per listing unit; physical-unit count is not given. |
| Quantity | VARCHAR | Number of purchased listing units, which may each contain a pack. |
| Shipping Address State | VARCHAR | Reported shipping destination state. |
| Title | VARCHAR | Recorded product title; used for conservative, reviewable pack-family candidates. |
| ASIN/ISBN (Product Code) | VARCHAR | Product listing identifier; not a pack family. |
| Category | VARCHAR | Recorded product category. |
| Survey ResponseID | VARCHAR | Survey response to: Response ID; categorical text, no numeric imputation. |
| column0 | VARCHAR | Survey variable code in auxiliary fields.csv; blank raw header is named column0 by the CSV reader. |
| fields | VARCHAR | Full survey question wording in auxiliary fields.csv. |
| Q-demos-age | VARCHAR | Survey response to: What is your age group?; categorical text, no numeric imputation. |
| Q-demos-hispanic | VARCHAR | Survey response to: Are you of Spanish, Hispanic, or Latino origin?; categorical text, no numeric imputation. |
| Q-demos-race | VARCHAR | Survey response to: Choose one or more races that you consider yourself to be; categorical text, no numeric imputation. |
| Q-demos-education | VARCHAR | Survey response to: What is the highest level of education you have completed?; categorical text, no numeric imputation. |
| Q-demos-income | VARCHAR | Survey response to: What was your total household income before taxes during the past 12 months?; categorical text, no numeric imputation. |
| Q-demos-gender | VARCHAR | Survey response to: How do you describe yourself?; categorical text, no numeric imputation. |
| Q-sexual-orientation | VARCHAR | Survey response to: Which best describes your sexual orientation?; categorical text, no numeric imputation. |
| Q-demos-state | VARCHAR | Survey response to: 50 States, D.C. and Puerto Rico; categorical text, no numeric imputation. |
| Q-amazon-use-howmany | VARCHAR | Survey response to: How many people do you share your Amazon account with? i.e. how many people log in and make orders using your account?; categorical text, no numeric imputation. |
| Q-amazon-use-hh-size | VARCHAR | Survey response to: How many people are in your "household"?; categorical text, no numeric imputation. |
| Q-amazon-use-how-oft | VARCHAR | Survey response to: How often do you (+ anyone you share your account with) order deliveries from Amazon?; categorical text, no numeric imputation. |
| Q-substance-use-cigarettes | VARCHAR | Survey response to: Are any of the following the case for: You or someone in your household or someone you share your Amazon account with? - Smoke cigarettes regularly?; categorical text, no numeric imputation. |
| Q-substance-use-marijuana | VARCHAR | Survey response to: Are any of the following the case for: You or someone in your household or someone you share your Amazon account with? - Smoke marijuana regularly?; categorical text, no numeric imputation. |
| Q-substance-use-alcohol | VARCHAR | Survey response to: Are any of the following the case for: You or someone in your household or someone you share your Amazon account with? - Drink alcohol regularly?; categorical text, no numeric imputation. |
| Q-personal-diabetes | VARCHAR | Survey response to: Are any of the following the case for: You or someone in your household or someone you share your Amazon account with? - Have diabetes?; categorical text, no numeric imputation. |
| Q-personal-wheelchair | VARCHAR | Survey response to: Are any of the following the case for: You or someone in your household or someone you share your Amazon account with? - Use a wheelchair?; categorical text, no numeric imputation. |
| Q-life-changes | VARCHAR | Survey response to: In 2021 did you, or someone you share your Amazon account with, experience any of the following life changes? Please mark all that apply.; categorical text, no numeric imputation. |
| Q-sell-YOUR-data | VARCHAR | Survey response to: Do you think Amazon should be able to sell YOUR purchase data to other companies?; categorical text, no numeric imputation. |
| Q-sell-consumer-data | VARCHAR | Survey response to: Do you think companies should be able to sell consumer purchase data to other companies?; categorical text, no numeric imputation. |
| Q-small-biz-use | VARCHAR | Survey response to: Big companies currently collect and sell consumer purchase data. Do you think that small businesses should be able to access this data for free in order to help them compete with the big companies?; categorical text, no numeric imputation. |
| Q-census-use | VARCHAR | Survey response to: Do you think the U.S. Census Bureau should use purchase data to supplement their existing surveys?; categorical text, no numeric imputation. |
| Q-research-society | VARCHAR | Survey response to: Do you think researchers should be able to use purchase data to understand societal changes (e.g. due to COVID-19)?; categorical text, no numeric imputation. |

## Cleaning waterfall

| Step | Set aside | Remaining | Reason |
|---|---:|---:|---|
| raw | 0 | 1850717 | Faithful rows |
| duplicate_artifact | 0 | 1850717 | Exact cross-part or cross-sheet copy; within-source multiplicity preserved. |
| return_or_cancellation | 0 | 1850717 | Negative transaction or explicit cancellation prefix; retained separately. |
| nonmerchandise_or_adjustment | 0 | 1850717 | Nonstandard merchandise code or bad-debt prefix; retained for review. |
| invalid_or_nonpositive | 973 | 1849744 | Unparseable required date/value or nonpositive purchase value; retained for review. |
| order_identity_conflict | 0 | 1849744 | Recorded order spans multiple buyers or dates; quarantine the complete order. |

## Evidence and limits

All columns have missingness, parse-failure counts, zero/negative counts, ranges, top values and monthly profiles in `results/p0/restart/amazon*`. Auxiliary tables have separate profiles. `*_coverage.csv` reports date coverage.

Lineage fields identify the immutable source and one-based raw row. Every raw transaction is in exactly one of verified.parquet or set_aside.parquet. Problems are preserved as flags or named dispositions. Never interpret the table name “verified” as verification of posted prices, inventory, product identity or a structural model.

Read `plan_facts.csv` methods before comparing old numbers: earlier sample definitions were unspecified. Boundary years, short spells and survival selection can change descriptive slopes. No confidence intervals or causal claims are made at this gate.

## Pack matching

See amazon_pack_coverage.csv and amazon_pack_audit.csv. Proposed matches are candidates only. Human/title-level review status is recorded explicitly; a blank review never counts as correct. No pack-family elasticity may be estimated until the audit is adjudicated.
