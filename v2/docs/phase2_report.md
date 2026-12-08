# Phase 2 — schedules, entities and order cycles

Build status: **PASS**. CPU build; raw files and completed Phase 0/1 outputs unchanged.

Orders, buyers, products, product lines and line-to-entity links are stored in `data/processed/phase2`. Unknown identities are scoped to their recorded order. Amazon orders are explicitly purchase-day proxies. Iowa store locations retain their observed date ranges; purchase value is a recorded-size proxy, not floor space.

| Market | Menus | Lines | Explained at 1% plus money resolution | Identified step menus | Unresolved menus |
|---|---:|---:|---:|---:|---:|
| amazon | 1,528 | 2,763 | 84.69% | 0 | 87 |
| iowa | 179,677 | 12,898,264 | 99.51% | 0 | 929 |
| online_retail_ii | 106,060 | 1,015,148 | 79.90% | 8,620 | 18,161 |

Iowa's observed posted-field comparison matches 813,048 of 834,503 clean-window lines. Posted fields were held out of fitting. Freeze gate: **passed**.

All-unit and incremental discounts are fitted separately with robust likelihood, shared group candidates and smooth step sharpening. Sparse or unresolved menus remain identified in the output. Amazon alternatives are observed audited pack listings; no continuous pack quantity is invented. Retail customer-ID status is an observed grouping, not verified access to a posted price list.

The Austin detector searches log-amount distributions at three scales without legal values as inputs. `detected_discontinuities.csv` records the search; `threshold_comparison.csv` subsequently compares the candidates with legal leads and placebos. Scores are descriptive search scores, not corrected significance tests. An order total need not be the legal contract running variable.

| Market | Orders / day proxies | Buyer-product purchase-day spells |
|---|---:|---:|
| iowa | 375,291 | 12,807,407 |
| online_retail_ii | 39,516 | 985,538 |
| amazon | 824,420 | 1,833,109 |
| austin | 37,655 | 60,944 |

Cycle records include next gaps in days and distinct buyer purchase days, prior-calendar-year purchases, missing quantities and observation-boundary censoring. Multiple same-day source invoices remain counted; their within-day ordering is not invented. Prior purchases are not consumption.

Unresolved menus contribute zero explained lines to the gate. Their candidate fits remain in the schedule table for diagnosis, and the cost API rejects them. No transaction is erased or silently assigned the dominant price.

[Gallery](../results/p2/index.html) · [Methods](phase2_methods.md) · [Run manifest](../results/p2/run_manifest.json) · [Menu gate](../results/p2/menu_gate.json)
