# Phase 0, Task 2: field profiles and problems found

Every number below was produced by `scripts/p0_t2_iowa_profile_a.py`, `_b.py`, `_c.py` and `scripts/p0_t2_other_markets.py`.
The detailed tables are in `results/p0/<market>_*.csv` and `<market>_findings*.json`.
"Lead" means a finding from the brief's first look; each is marked CONFIRMED, CORRECTED or REFUTED.

## What one row is (from the data)

| Market | One row is | Order | Buyer | Product | Price field | Quantity field |
|---|---|---|---|---|---|---|
| Iowa | one item on one store's invoice (`sales_dollars` = state shelf price x bottles) | before Sep 2025 an invoice id is essentially one *line* (1.08 lines per id); the order is the store-day (about 35 ids and 37 lines per store-day). From Sep 2025 one invoice id is one order (33.5 lines, 1.55 invoices per store-day) | `store_no` | `item_no` (pack, bottle ml) | paid per bottle = `sales_dollars / sales_bottles` (one posted state price per item-month); `state_bottle_cost/retail` exist only from 2025-07-01 | bottles (`pack` bottles per case) |
| Online Retail II | one product on one invoice | Invoice (one customer, one country; 83 invoices have more than one timestamp) | Customer ID (22.8% of lines are guests) | StockCode | `Price` = GBP per unit, from a trade or a guest list (median 1.95 registered vs 3.29 guest) | units |
| Austin | one line of a purchase order | `purchase_order` (single date, single vendor in all 37,655) | department, decoded from the PO number (42 codes) | commodity / master-agreement item | `unit_price`, only meaningful when the unit of measure is non-empty | `quantity`, zero on amount-only lines |
| Amazon | one purchase (no order id) | none; the nearest is household + day (824,911) | `Survey ResponseID` (5,027, all linked to the survey) | ASIN + title | price per unit paid | units (94.4% equal 1) |

## Leads re-verified

| Lead from the brief | Result | Evidence |
|---|---|---|
| Iowa about 14.42M raw rows | CONFIRMED: 14,421,134 | `raw_inventory.csv` |
| About 15% of 2021/2022 and 18% of 2025 rows repeat; last part repeats the tail of the part before | CONFIRMED and sharpened. Part 5 is a complete copy of the last 526,119 / 432,517 / 554,069 rows of part 4 (16.7%, 14.4%, 18.2% of the year's rows). A contiguous block from part 5 row 1 to the end matches. 2023 and 2024 have none. | `iowa_repeats_by_year.csv`, `iowa_repeat_blocks.csv` |
| (new) Same-part repeats | 7 rows in 2025 parts 3-4 are identical to another row in the same part. They cannot be overlap artifacts. Decision for Task 3: keep them and flag them. | `iowa_findings.json` |
| Returns: RINV and negative bottles | CONFIRMED with 22 exceptions each way. 11,043 RINV rows, 11,043 negative-bottle rows, 11,021 in both. The exceptions are reversal pairs on the same store, day and item, where the sign is on one side only (e.g. RINV +12 next to INV -12). No RINV number equals an INV number, so a return cannot be linked to its sale by id. | `iowa_return_mismatch_rows.csv` |
| Posted cost/retail empty until Jul 2025 | CONFIRMED: first non-empty on 2025-07-01, and non-empty on every later row | `iowa_findings_c.json` |
| Invoice format changes Sep 2025 | CONFIRMED: `INV-` plus 11 digits through Aug 2025, then `INV-` plus up to 7 digits | `iowa_invoice_formats.csv` |
| Nov-Dec 2025 money and volume rounded to whole numbers | CONFIRMED and wider than stated. In Nov and Dec 2025, 100% of `sales_dollars`, `sales_liters`, `sales_gallons`, `state_bottle_cost` and `state_bottle_retail` are whole numbers (about 30-36% in other months), and the paid price matches the posted retail on only 35% of lines (97-99% in Aug-Oct 2025). | `iowa_rounding_by_month.csv`, `iowa_paid_vs_posted_by_month.csv` |
| Paid price = one posted price in about 99.5% of item-months, 2021-24 | CONFIRMED: 99.5-99.8% per year (strict equality to 4 decimals). 2025: 87.4%, because of rounding. Many apparent multi-price cases are cent-rounding of `dollars/bottles` (41.2333 vs 41.24), not quantity pricing. Task 5 repeats the test with a rounding tolerance. | `iowa_one_price_by_year.csv`, `iowa_multi_price_sample.csv` |
| Orders are delivered on weekdays | REFUTED as stated. 358,827 de-duplicated rows (2.8%) are dated Saturday or Sunday, across 225 weekend dates and 1,036 stores. They cluster on particular dates (e.g. 2023-09-09: 12,232 rows) and reach 9-11% of rows in some months of 2023-24. Cause not yet known. Checked in Task 5. | `iowa_weekend_by_month.csv` |
| Store numbers stable across the 2025 change | CONFIRMED: 95.7% of the stores active Sep-Dec 2025 were active Jun-Aug 2025 | `iowa_findings.json` |
| ORII sheets overlap 1-9 Dec 2010 | CONFIRMED exactly: 22,523 rows in each sheet, all 22,523 match | `online_retail_ii_findings.json` |
| ORII "C" invoices are cancellations; 3 "A" rows are bad debt | CORRECTED: 6 "A" rows, all "Adjust bad debt" (5 with negative price). 19,494 "C" rows, 19,493 with negative quantity. 3,457 rows on ordinary invoices also have negative quantity (price 0; probably stock write-offs, not yet confirmed). | `online_retail_ii_adjustment_rows.csv`, `online_retail_ii_nonC_negative.csv` |
| ORII non-product stock codes | CONFIRMED: 6,094 rows (POST 2,122, DOT 1,446, M 1,421, BANK CHARGES 102, AMAZONFEE 43, gift vouchers, TEST001...) | `online_retail_ii_nonproduct_codes.csv` |
| ORII about 23% guest lines | CONFIRMED: 22.77% (243,007 lines) | `online_retail_ii_findings.json` |
| ORII about 12,000 exact duplicate rows within a sheet | CONFIRMED: 12,133 (6,865 + 5,268). Ignoring the sheet it is 34,335, because the 22,523-row sheet overlap adds copies. | `online_retail_ii_findings.json` |
| Austin PO prefix encodes channel, department and date | CONFIRMED and refined. Prefixes are DO, DOM, PO, CT, CTM and DOK. The rest of the number is department (4 digits), year (2), month-day (4) and a sequence. 87.7% of numbers decode this way (the others use `MAX` and `AW` forms), and where they decode the date matches `award_date` in 88.8%. | `austin_findings.json` |
| About 55% of Austin lines carry an amount but no quantity or unit price | CORRECTED: 54.6% of lines have an empty unit of measure, with quantity coded **0** (not missing); the unit price is not equal to the amount on any of them (value not yet checked). This is a real zero for amount-only lines, so a mean price over these lines would be wrong. On every other line, quantity x price equals the amount exactly. | checked on `austin_po_2021plus_raw.parquet` |
| Department purchase orders never exceed $5,000 | CONFIRMED: PO maximum order total is exactly 5,000.00; CT 18.99M; DO 49.93M; DOM 10.0M | `austin_order_totals_by_prefix.csv` |
| Austin has no department-name field; 45 departments | CORRECTED: the department is only in the PO number, giving 42 codes in this data (the "45" figure is not reproduced) | `austin_findings.json` |
| Amazon: survey tab-separated, 5,027 households, all linked | CONFIRMED | `amazon_findings.json` |
| Amazon 2018-2022 plus 39,923 purchases in 2023 and 1 in 2024 | CONFIRMED: 1,810,793 rows in 2018-2022, 39,923 in 2023 (2,173 households), 1 in 2024 (2024-08-15) | `amazon_by_year.csv` |

## New problems found (each needs a cleaning or design response)

1. **Iowa weekend order dates** (above). The weekly-cycle claim (53% of gaps exactly 7 days) depends on what `ordered_on` means; Task 5 must explain the weekend clusters first.
2. **Iowa invoice id is not an order id before Sep 2025.** The order must be rebuilt as store x date. After Sep 2025 an invoice id is an order, so the two regimes give different "order" counts for the same behaviour.
3. **Iowa returns cannot be linked to the original sale** (no shared id), so returns go to a separate table and are not netted against sales.
4. **Iowa 2025 test year:** the posted fields start in Jul 2025, and Nov-Dec 2025 is rounded. Anything that needs cents in Nov-Dec 2025 is unusable.
5. **ORII:** the sheet overlap is a perfect copy and is removable with confidence; but the 12,133 within-sheet exact duplicates cannot be proved to be artifacts, since two identical lines on one invoice can be genuine. 1,224 of 5,242 product codes have more than one description (names change), so product identity must use the code, not the text.
6. **ORII:** 6,202 zero-price rows, 71% with no description and 1% with a customer: these are stock adjustments, not sales.
7. **Austin:** quantity 0 on 54.6% of lines (see above); `lgl_nm` has 2,215 distinct names for 2,133 vendor codes.
8. **Amazon:** no order id; 4.8% of rows have no title (and no category); 11,624 exact duplicate rows (could be genuine repeat purchases the same day); `ASIN` count 939,083 against 1.85M rows.

## Still to do under Task 2

The `Austin` thresholds, `Iowa` institutional rules and the Amazon pack audit belong to Tasks 4-6. The data cards (Task 9) will turn this table into one page per market.
