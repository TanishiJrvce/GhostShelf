# Phase 3 — model-free estimates

Build status: **BUILT_PLACEBO_GATE_FAILED**. All estimator outputs are built. The placebo gate is **not passed; later phases are not started.

Intervals resample buyer clusters and refit Phase 3 density counterfactuals, product-seasonal factors, fixed-effect regressions and transition regressions. They condition on the frozen Phase 2 menu measurement. Full learned-pipeline uncertainty remains a later requirement. Unknown buyer identities are order-scoped clusters, with that independence assumption explicit.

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

Density estimates, support failures and window sensitivities are in `bunching_estimates.csv`. Case mass is packaging evidence. Retail price-break mass can also reflect packaging and endogenous inferred break locations. Austin distributions are separated by channel and date. A support ceiling does not identify a notch cost.

Dollar costs in `notch_costs.csv` are conditional isoelastic utility-loss calculations from an observed hole boundary, shown for elasticity assumptions 0.5, 1 and 2. Censored holes yield conditional lower bounds. They are not point-identified compliance costs. Candidate shaving, splitting and contract follow-ups are shares of observed near-threshold orders, with ordinary recurring purchases retained as an alternative. The state-date difference contrast does not confirm the unresolved City implementation date.

## Placebo gate

FAILED_NONZERO_PLACEBO_EFFECTS. Joint centered-bootstrap max-t intervals control the familywise 95% rejection criterion across estimable primary fake thresholds, fake dates and shuffled menus. Non-rejection is not proof of exact zero.

| Placebo | Estimate | Simultaneous interval | Detected nonzero |
|---|---:|---|---|
| austin_PO_all_10000 | Not estimable | Local support unavailable | — |
| online_retail_ii_retail_all_units_shuffled | 0.5594 | [0.5077, 0.6112] | True |
| online_retail_ii_retail_incremental_shuffled | 0.2268 | [0.1933, 0.2603] | True |
| austin_PO_all_4000 | -0.0313 | [-0.0684, 0.0059] | False |
| austin_CT_all_4000 | -0.0111 | [-0.0547, 0.0325] | False |
| austin_CT_all_10000 | 0.0161 | [-0.0142, 0.0464] | False |
| austin_DO_all_4000 | -0.0088 | [-0.0196, 0.0020] | False |
| austin_DO_all_10000 | 0.0079 | [-0.0191, 0.0349] | False |
| fake_price_date_iowa_h1 | 0.0055 | [-0.0594, 0.0703] | False |
| fake_price_date_iowa_h3 | 0.0105 | [-0.0432, 0.0642] | False |

A failed placebo gate withholds causal interpretations. Descriptive targets remain available for checking the later decoder; the build does not force the placebos to pass.

[Open gallery](../results/p3/index.html) · [Methods](phase3_methods.md) · [Run manifest](../results/p3/run_manifest.json)
