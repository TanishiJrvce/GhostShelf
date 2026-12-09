# Phase 3 methods and commands

Run from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase3.py --resume
```

The build reads the frozen Phase 2 schedule artifact, checks its checksum, and uses the completed purchase ledgers and entity/cycle tables. Raw files and earlier phase outputs stay unchanged. `--resume` reuses sufficient statistics only when input metadata and preparation code match. Figures, tables, target records and run manifests are under `results/p3`; the findings are in `docs/phase3_report.md`.

## Inference and computation

The default is 399 buyer-bootstrap repetitions, giving about ten ordered bootstrap draws per 2.5% tail. `--bootstrap-reps` and `--seed` are explicit command options. All point estimates use the original sample. Each replicate resamples buyer clusters with replacement and recomputes the Phase 3 estimator: density fits, item-seasonal factors, product/year fixed-effect means, IV covariances and binomial transition regressions. Sufficient statistics retain the information these operations need; they do not replace refitting with fixed standard errors.

Intervals are percentile 95% bootstrap intervals. Every row reports the number of identified bootstrap draws. A sample without the required support produces an explicit unestimable result. Intervals with missing replicates are conditional on identified draws. Unknown retail/Austin identities are represented by their Phase 2 order-scoped keys; treating those orders as independent clusters is a limitation, not a recovered buyer history.

Legacy descriptive targets condition on frozen Phase 2 menu measurement. Corrected retail contrasts use independent buyer-fold menus, held fixed within the buyer bootstrap. Neither propagates uncertainty through the future decoder/encoder or re-trains menus within each draw. Complete learned-pipeline uncertainty remains required later. These are model-free descriptive targets for that pipeline.

The CPU dry run includes known slopes, an IV example, a temporary cut with a known quantity response, seasonality, threshold ceilings, dollar cost units and a deliberately nonzero placebo. Preparation uses DuckDB's two-GB managed-memory budget. NumPy uses one BLAS thread for the small fits. Sparse buyer/feature sums and exact covariance identities avoid allocating a bootstrap-by-line tensor or sorting every order history again. Runtime and peak process memory are recorded. GPU use is authorized when useful; these data reductions and small regressions use the installed CPU runtimes without downloads.

## Quantity mass and procurement

Retail distributions align quantities with the frozen all-unit/incremental breakpoints. Results count line–break comparisons; one line can face several breaks. Price-list access is not independently observed. Iowa compares bottle quantities with the recorded first-case size, separately for each case size, as packaging evidence. Austin aligns order amounts with each specified legal lead and both fake thresholds, separating PO, CT and DO and dates before/from the state September 2025 change. Pooled-period estimates are also retained.

The primary normalized half-window is 0.5 of a threshold, with 0.3 and 0.7 sensitivities. Retail and Austin use relative bins; Iowa case quantities use the integer-bottle grid. A log-quadratic Poisson fit outside the central bunch/hole band gives a positive smooth counterfactual. The fit is repeated in every bootstrap. Excess mass is observed minus predicted mass, divided by all local comparisons; negative estimates remain negative. Floating bin-boundary comparisons are counted separately. Discrete pack grids and inferred break selection remain alternative explanations for retail mass.

No counterfactual is estimated without two-sided support and sufficient nonzero outer bins. In particular, a department-channel ceiling cannot identify the distribution of orders that would have crossed it. A detected pile is not enough to infer a compliance cost.

For a supported notch, the first recovered upper bin bounds the observed hole; a hole continuing through the window is right-censored. Dollar conversions use the utility gain from choosing the unconstrained expenditure H rather than the threshold T under isoelastic demand. For elasticity one this is `H*log(H/T) − (H−T)`; other elasticities use the corresponding integral. The table shows elasticities 0.5, 1 and 2. These are conditional utility costs, or conditional lower bounds when censored, not point-identified legal compliance costs. Bin resolution and the unknown elasticity remain substantive assumptions.

Avoidance candidates are classified in order: a same-buyer/vendor commodity-overlapping DO follow-up within seven days; an open-market follow-up crossing the combined threshold; or a smaller comparable single-line quantity than that buyer's previous six-month median at the same vendor, description, unit and unit price. All other near-threshold orders remain unclassified/ordinary recurring. The shares concern observed near-threshold orders, not an identified population of intentional avoiders. A difference contrast compares changes near $78k and $100k; City implementation chronology and the contract-versus-order running variable remain qualified as in Phase 0.

## Price-event horizons

The actual-price analysis uses the unique recorded Iowa posted fields in July–October 2025. Other months' paid prices do not fill that field. Product/calendar-month seasonal factors are estimated from earlier complete observed years and recomputed under each resampled set of buyers. The event outcome is seasonally adjusted average monthly purchased units over the horizon relative to the preceding month, net of stable-price products in the same category. Permanent-event estimates require an observed price throughout the horizon and no additional price change. Temporary cuts are followed separately through their return path.

One-, three-, six- and twelve-month availability is recorded explicitly. The current Iowa posted window can support only short horizons. Fade compares the same event cohort at one and three months, and remains a purchase-response summary rather than a consumption decomposition. Temporary cuts are not forced to show a spike or a subsequent dip.

The retail September 2011 calculation repeats the horizon diagnostic using inferred transaction-base levels, identified customers and prior-year item seasonality. It is labelled a proxy-price diagnostic. Amazon lacks an observed posted menu, so price-event responses are not identified from these files. Missing quotes or seasonal support remain visible in the event-eligibility table.

## Inventory targets

Mean order size is related to the previous period's purchases, within product/current-period/prior-frequency groups. Iowa uses calendar years; retail uses complete December–November market years. Usage is divided by the actual period's weeks, including leap years. The IV uses purchases two periods earlier; its first-stage interval is supplied and its exclusion restriction is not assumed established.

The order-size/gap regression uses within-buyer/product covariances, with and without calendar-month effects, for both calendar-day and purchase-occasion gaps. Buyer bootstrap multiplicities leave these within-buyer means unchanged, so stored covariance sums reproduce the exact resampled estimator. Missing next purchases remain right-censored.

The empirical weekly transition is the usage where a binomial regression predicts a product purchase on half of observed buyer occasions. Price and cycle length enter separately. The estimated price elasticity of that transition can be compared with the theoretical inverse-price relation; that coefficient is not imposed. It is a between-product association. For intermittently ordered products, `mean_order² * posted_price / (2 * earlier_weekly_usage)` supplies an EOQ-implied k/h ratio, conditional on stationary usage, optimal ordering and the weekly holding convention.

## Placebo gate

Primary fake thresholds are $4k and $10k where their local distributions are estimable. Fake Iowa price dates are assigned to a pre-specified hash half of stable-price products, using the other half as controls; the design cannot cancel to zero algebraically. The original shuffled-menu raw density diagnostic is preserved, but is no longer treated as a valid zero-effect test: most shuffled local all-unit comparisons retained a real breakpoint.

Design version 3 learns retail menus on training buyers and evaluates quantity mass on separate registered buyers. Within recurring buyer/product pairs, fixed quantities are compared between active and inactive months, with common quantity support and stable descriptions. The placebo moves future breaks into earlier locally inactive months. Inactivity requires at least two training buyers on each side of the focal quantity and no unexplained local price gradient under quote-rounding tolerance. Eligibility does not use evaluation quantities or held-out price fit. A global flat-fit share cannot certify local inactivity. Unsupported transitions remain unavailable. See `results/p3/retail_validation_v3/design.json` and its eligibility counts.

Joint centered-bootstrap max-t intervals give a familywise 95% rejection criterion across estimable primary placebo tests. Unsupported tests stay unavailable; required families need an estimable representative. Eight identified tests do not reject zero and two are unavailable. The incremental retail placebo is estimable; the all-unit retail placebo is unidentified. Non-rejection is not proof of zero or causal identification. Definitions were revised to correct diagnosed measurement and price-support failures, with prior versions preserved. The owner authorized Phase 4 after this correction.
