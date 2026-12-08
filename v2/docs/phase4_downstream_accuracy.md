# Downstream decoder accuracy calibration

The 0.03 mean-TV and 0.10 world-p95 targets were implementation choices. These experiments measure their scientific implications; historical gates and checkpoints remain unchanged.

## Design and limits

The full run includes 16 new diagnostic worlds, with equal numbers of two- and three-product baskets. Each history contains 156 periods. Prices and physical quantities are observed; starting stock is hidden and integrated out. The true starting-stock prior is matched, and equivalent pack compositions are marginalized.

Inference jointly estimates product-1 consumption and shared trip cost on a fixed grid, with a matched discrete prior. Other product consumptions, costs, noise and menus are known. Consumption spacing is 0.5 units; trip-cost spacing is 0.5 monetary units. Easy recovery on this grid cannot establish continuous-consumption or full-encoder V2 performance.

Five diagnostic policies interpolate exact and neural probabilities across the entire candidate parameter grid, with neural fractions 0, 0.25, 0.5, 0.75 and 1. These are oracle-assisted sensitivity interventions, not deployed policies. Each uses identical data and priors. Approximation can affect inference through likelihood errors at neighboring parameters even when TV at the truth is zero.

## Measured recovery

| Products | Mean action TV | Exact trip-cost RMSE | Neural trip-cost RMSE | Exact 90% coverage | Neural 90% coverage |
|---|---:|---:|---:|---:|---:|
| 2 | 0.10081 | 0.84506 | 1.30962 | 98.6% | 53.5% |
| 3 | 0.18105 | 1.07691 | 1.66753 | 99.0% | 37.9% |

The accompanying JSON includes world-cluster bootstrap intervals, all five sensitivity levels, signed bias, consumption results and known-parameter counterfactual errors. Replicate histories within one world do not count as independent worlds for uncertainty.

At known parameters, the 90th percentile of absolute annual trip-rate error is 4.10 trips for two products and 7.48 for three. Repackaging trip-effect RMSE is 3.13 / 3.78 trips per year. These are policy-only errors with parameters known, not full inferred-economic uncertainty.

## Real purchase-history resolution

A deterministic sample of 500 buyer-year spans per market measures within-span weekly any-purchase activity. Calendar-year spans need at least 26 weeks to support both 4- and 13-week circular-block probes. Missing activity within the first/last purchase is treated descriptively as no recorded purchase; attrition and changing menus remain limitations.

- iowa: across-buyer 90th percentile of within-history bootstrap 90th-percentile event-probability changes is 0.0980 with 4-week blocks and 0.0963 with 13-week blocks.
- online_retail_ii: across-buyer 90th percentile of within-history bootstrap 90th-percentile event-probability changes is 0.1154 with 4-week blocks and 0.1111 with 13-week blocks.

This is uncertainty in a binary observed activity statistic, not full-basket conditional action TV, an irreducible model-error floor, or evidence that the neural decoder is accurate enough.

## Accuracy requirement

Use downstream performance as the primary requirement: at most 10% added parameter-estimation MSE relative to exact inference, and nominal 90% intervals covering at least 85% of truths (at most five percentage points below nominal). Do not demand that a neural method reproduce conservative overcoverage from coarse exact intervals. Apply the same budgets to derived economic quantities when the full inference pipeline is available. These are explicit provisional practical precision budgets, not universal constants or numbers learned from real-data percentiles. Report both budgets and sensitivity; validate on new independent worlds.

Keep action TV as a diagnostic rather than treating 0.03 as a necessary or sufficient scientific condition. No universal replacement TV threshold is justified by this pilot. No scalable decoder was frozen, and no full Phase 5/6 result is claimed.

Counterfactual comparisons here hold parameters known, flatten menus and then increase desired usage within the declared training domain. They measure policy propagation errors, not fitted price elasticity. Expected outcomes are integrated deterministically, excluding Monte Carlo noise. Per-row normalization error and its measured finite-horizon mass drift are retained with a horizon-dependent numerical bound; the saved neural weights are unchanged.

Compute: 297.7 seconds, CPU peak 1618.6 MB; GPU tensor peak 298.8 MB. Full filter versus quantity-compatible filter control difference: 0.

Scripts: `calibrate_phase4_downstream.py`, `measure_phase4_data_resolution.py`, `report_phase4_downstream.py`. Detailed evidence: `results/p4/downstream_calibration`.
