# Phase 3 — model-free estimates

Build status: **PASS**. All estimator outputs are built. The placebo gate is **passed** on the identified tests; see the unavailable tests and identification limits below.

## Corrected retail quantity test

The original raw shuffled-menu mass was not a valid zero-effect placebo when real breaks survived the month shuffle. Its old null interpretation is withdrawn; the original result is retained in `revisions/v1` and the overlap diagnostic in `retail_validation_v3/legacy_shuffle_overlap.csv`. The original and intermediate results are retained in revisions/v1 and revisions/v2. The current design additionally requires replicated training-price evidence locally on both sides of the focal quantity, because a global flat fit can overlook rare bulk discounts.

Menus are learned from separate buyers in two folds. Actual comparisons hold buyer, product, observed description and exact quantity fixed across adjacent months, with common training quantity support and a genuine local break change. Persistent case/pack quantity preferences cancel in that difference. The corrected shifted-menu placebo places a future donor break in earlier consecutive months where neither menu has a nearby break. It uses a within-buyer preperiod difference.

| Design | Incidence | Evaluated transitions | Held-out buyers | Difference (pp), [95% interval] |
|---|---|---:|---:|---|
| actual_break_transition | all_units | 3 | 15 | 0.00 [-20.07, 20.00] |
| actual_break_transition | incremental | 16 | 73 | -1.26 [-7.54, 4.41] |
| shifted_future_menu_preperiod | all_units | 0 | 0 | Not estimable |
| shifted_future_menu_preperiod | incremental | 16 | 68 | -4.37 [-11.73, 2.24] |

| Independent price validation | Fraction [95% interval] |
|---|---|
| resolved_menu_coverage | 0.845 [0.842, 0.849] |
| heldout_price_explanation | 0.955 [0.937, 0.968] |
| heldout_price_explanation_in_training_support | 0.978 [0.960, 0.989] |

The retained cohort is recurring purchasers, and the retail catalogue is still unobserved. These are conditional quantity-distribution associations; a placebo non-rejection does not establish exogenous menu assignment. Eligibility and absent paired buyers are explicitly counted. Independent price predictions are reported without selecting buyers on their prediction fit.

Intervals resample buyer clusters and refit Phase 3 density counterfactuals, product-seasonal factors, fixed-effect regressions and transition regressions. Legacy descriptive targets condition on frozen Phase 2 measurement; the corrected retail contrasts use independently trained buyer-fold menus. These menus are not refit within each bootstrap. Full learned-pipeline uncertainty remains a later requirement. Unknown buyer identities are order-scoped clusters, with that independence assumption explicit.

## Inventory targets

| Market | Prior frequency | Estimator | Slope [95% interval] |
|---|---|---|---|
| iowa | 1-12 | lagged_OLS | 0.416 [0.405, 0.427] |
| iowa | 1-12 | year_minus_2_IV | 0.558 [0.542, 0.574] |
| iowa | 13-26 | lagged_OLS | 0.847 [0.831, 0.860] |
| iowa | 13-26 | year_minus_2_IV | 0.840 [0.821, 0.857] |
| iowa | 27-39 | lagged_OLS | 0.895 [0.877, 0.909] |
| iowa | 27-39 | year_minus_2_IV | 0.870 [0.843, 0.892] |
| iowa | 40+ | lagged_OLS | 0.817 [0.788, 0.863] |
| iowa | 40+ | year_minus_2_IV | 0.797 [0.767, 0.840] |
| iowa | pooled_frequency_strata | lagged_OLS | 0.438 [0.426, 0.448] |
| iowa | pooled_frequency_strata | year_minus_2_IV | 0.583 [0.567, 0.597] |
| online_retail_ii | 1-12 | lagged_OLS | 0.577 [0.551, 0.602] |
| online_retail_ii | 1-12 | year_minus_2_IV | Not estimable |
| online_retail_ii | 13-26 | lagged_OLS | 1.017 [0.876, 1.141] |
| online_retail_ii | 13-26 | year_minus_2_IV | Not estimable |
| online_retail_ii | 27-39 | lagged_OLS | Not estimable |
| online_retail_ii | 27-39 | year_minus_2_IV | Not estimable |
| online_retail_ii | 40+ | lagged_OLS | Not estimable |
| online_retail_ii | 40+ | year_minus_2_IV | Not estimable |
| online_retail_ii | pooled_frequency_strata | lagged_OLS | 0.578 [0.551, 0.603] |
| online_retail_ii | pooled_frequency_strata | year_minus_2_IV | Not estimable |

The lag instrument does not establish its own exclusion restriction. First-stage intervals are in `iv_first_stages.csv`. Order-size/gap slopes use actual buyer purchase-day opportunities and retain censored endings as censored.

## Price-response horizons

| Market | Price source | Change | Horizon (months) | Events | Purchase response %, [95% interval] |
|---|---|---|---:|---:|---|
| iowa | recorded_posted | rise | 1 | 42 | 8.3 [-13.1, 34.0] |
| iowa | recorded_posted | rise | 3 | 9 | 45.9 [-11.5, 93.7] |
| iowa | recorded_posted | cut | 1 | 65 | -3.8 [-17.2, 10.3] |
| iowa | recorded_posted | cut | 3 | 17 | 11.0 [-11.4, 34.1] |
| online_retail_ii | inferred_transaction_base_proxy | rise | 1 | 17 | 19.8 [-45.8, 211.0] |
| online_retail_ii | inferred_transaction_base_proxy | rise | 3 | 6 | 88.7 [-39.5, 382.1] |

Iowa actual posted prices are observed in the clean July–October 2025 window. Six- and twelve-month effects are unavailable. The three-month cohort is compared with its own one-month response when calculating fade; different horizon samples are not mistaken for timing. Response fade and temporary-cut traces describe purchases, not observed consumption.

Retail September 2011 results use inferred transaction-base proxies and are descriptive repricing diagnostics. Amazon posted-price events are not identified from these files. Every requested horizon has an availability status in `event_availability.json`.

## Weekly transition and conditional cost ratios

| Metric | Estimate [95% interval] |
|---|---|
| price_elasticity_of_transition | -0.221 [-0.261, -0.173] |
| c50 | 65.753 [53.967, 84.787] |
| k_over_h | 627.429 [592.903, 658.800] |

The empirical transition is the lagged usage where a product is bought on 50% of observed buyer purchase occasions. Its price association can be compared with −1; it is not imposed. The k/h ratio is EOQ-implied under stationary usage, optimal ordering and weekly holding-cost units. It is not a direct observation of buyer costs.

## Bunching and procurement

Density estimates, support failures and window sensitivities are in `bunching_estimates.csv`. Case mass is packaging evidence. Raw retail breakpoint mass and its original shuffle are descriptive diagnostics, not the corrected causal/placebo target. Austin distributions are separated by channel and date. A support ceiling does not identify a notch cost.

Dollar costs in `notch_costs.csv` are conditional isoelastic utility-loss calculations from an observed hole boundary, shown for elasticity assumptions 0.5, 1 and 2. Censored holes yield conditional lower bounds. They are not point-identified compliance costs. Candidate shaving, splitting and contract follow-ups are shares of observed near-threshold orders, with ordinary recurring purchases retained as an alternative. The state-date difference contrast does not confirm the unresolved City implementation date.

## Placebo gate

Design version 3: NO_EFFECT_DETECTED. Joint centered-bootstrap max-t intervals control the familywise 95% rejection criterion across estimable primary fake thresholds, fake dates and the corrected shifted-menu preperiod test. Non-rejection is not proof of exact zero.

| Placebo | Estimate | Simultaneous interval | Detected nonzero |
|---|---:|---|---|
| austin_PO_all_10000 | Not estimable | Local support unavailable | — |
| retail_shuffled_preperiod_all_units | Not estimable | Local support unavailable | — |
| austin_PO_all_4000 | -0.0313 | [-0.0683, 0.0058] | False |
| austin_CT_all_4000 | -0.0111 | [-0.0545, 0.0324] | False |
| austin_CT_all_10000 | 0.0161 | [-0.0141, 0.0463] | False |
| austin_DO_all_4000 | -0.0088 | [-0.0196, 0.0019] | False |
| austin_DO_all_10000 | 0.0079 | [-0.0190, 0.0348] | False |
| retail_shuffled_preperiod_incremental | -0.0437 | [-0.1540, 0.0667] | False |
| fake_price_date_iowa_h1 | 0.0055 | [-0.0592, 0.0701] | False |
| fake_price_date_iowa_h3 | 0.0105 | [-0.0431, 0.0640] | False |

A failed placebo gate withholds causal interpretations. Descriptive targets remain available for checking the later decoder; the build does not force the placebos to pass.

[Open gallery](../results/p3/index.html) · [Methods](phase3_methods.md) · [Run manifest](../results/p3/run_manifest.json)
