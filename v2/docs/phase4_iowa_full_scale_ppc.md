# Prepared full-scale Iowa posterior predictive check — NOT RUN

Execution waits for an explicitly chosen, load-verified frozen decoder and its validated menu/input domain. No candidate is declared frozen by this plan. The symmetric identical-product experiment does not validate heterogeneous Iowa stores.

## Sample and inputs

Use Phase5 adapter outputs and the frozen Phase2 product-month menus. Keep all products and all valid pack/tier choices at each store's actual basket size; do not replace the rest of the store with a composite. Choose stores before seeing fit, stratified by observed product count and purchase frequency. Save store IDs, seed, observation dates and eligibility counts. Unresolved menus, missing price calendars and returns retain their existing explicit flags; do not silently impute posted prices from paid prices. Report stores excluded for missing required inputs and the resulting scope.

## Replication contract

For each eligible store draw consumption, shared store K, other costs, sigma and initial stock from the Phase5 posterior, then simulate the original observation window with the actual product-specific price calendar and product availability. Use identical aggregation, purchase-day opportunities, censoring and pack-unit conversion for observed and simulated records. One posterior draw drives a complete store history, preserving common trips. Carry posterior uncertainty and simulation uncertainty separately. Replicate conditional on menus; this does not include refitting uncertainty of the menu learner. Save decoder checkpoint/source/menu hashes and random seeds.

## Targets and comparisons

Compute the existing Phase3 estimators on replicated purchases rather than comparing latent simulated consumption directly to empirical purchase proxies:

| Target | Saved reference | Required comparison |
|---|---|---|
| Inventory slopes by prior-frequency band | results/p3/inventory_slopes.csv | Same lag definitions, frequency bands, controls and identified OLS/IV specification; report unavailable IV cells |
| Purchase size versus order-cycle gap | results/p3/order_size_gap_slopes.csv | Same buyer/product opportunities and right-censoring rules |
| Whole-case share | results/p3 histograms and case-mass outputs; Phase1 X3 packaging tables | Same case metadata, physical-unit conversion and denominator |
| Trip-gap distribution | Phase5 adapter purchase-week calendars | Same store-week trip definition, observation boundaries and censoring; report empirical CDF/quantiles, including zero-purchase weeks |

Report observed target, posterior predictive median and intervals, signed discrepancy and predictive rank, by store and pooled with store-cluster uncertainty. Plot replicated envelopes against observed coefficients/distributions. Report the number of stores supporting each target. Predeclare targets and sample before running; do not change menus, posteriors or decoder weights to improve these checks. This is a model check, not proof of causal menu assignment or a substitute for parameter recovery. Initial replicate count is chosen by a CPU pilot and reported Monte Carlo precision, not by results looking satisfactory.

## Execution interface to implement after decoder choice

Inputs: frozen decoder identifier, adapter manifest, Phase5 posterior draws, frozen menus, store-sample manifest and seed. Outputs: simulated purchase ledgers, per-store target tables, pooled predictive intervals, figures and an explicit COMPLETE/FAILED manifest. GPU execution, if needed at real basket sizes, requires the usual small CPU correctness/timing check first. No full-scale simulation has been launched.
