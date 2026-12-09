# Rest trip-clock surrogate: design before implementation

## Measured outcome

CPU dry and same12-world/384-history pilot completed. Exact joint KRMSE0.671576; trip-clock composite0.840653, addedMSE56.69%. Raw nominal90 coverage84.11% versus exact99.74%; mean widths1.14193 versus1.40625. Neither gate passes. Tested13/26-week conditional-contribution bootstrap coverage71.61%/66.41%; no correction is validated. Do not widen intervals or deploy real-storeK inference with this proxy. Per owner fallback, await the frozen neural decoder for realK inference; continue independent Phase5 work instead of more proxy variants.

Numerical controls pass: K0 history LL discrepancy3.83e-10; focal-policy discrepancy1.29e-11. The surrogate is solved exactly, but these controls do not prove its reset closure reproduces the original rest basket. With usage(1,1), stocks(0,1) and(0,2) both have clock0. The same order(2,0) gives next stocks(1,0) and(1,1), hence next clocks0 and1. Non-earliest stock information still affects resets. Uniform clock-conditional averaging is a model approximation, not a sufficient statistic theorem.

Pilot runtime25.83seconds, peak51.6MiB. Full results in results/p5/composite_validation/clock_pilot; positive-K independent filter control and counterexample in clock_controls.json. These are the same development worlds used for earlier prototypes, not untouched final calibration. No GPU training source, parameter or schedule changed.

Scope: CPU-only validation on the same12 saved three-product worlds x32histories. Consumption/nuisance parameters are known; K is inferred on the same grid. No neural-training changes or Iowa deployment. The finite surrogate can be solved exactly; equivalence to the full basket is not assumed.

State: focal stock, integer rest clock, observed price regime. Clock is floor(min(rest stock/rest usage)): complete weeks of cover remaining. Without a rest order it counts down by one, floored at zero. Initial clock mass is the push-forward of the same independent uniform initial-stock priors used by exact joint inference.

For each candidateK and price, solve each rest product's single-product policy exactly. Remove the current shared-trip charge from positive-order logits to obtain opportunistic rest choices on an already open trip; their continuation values still contain future trip costs. Average over uniformly weighted rest-stock configurations conditional on clock. From those choices derive the probability of any rest order and the distribution of next clocks conditional on that event. This closure assumption is explicit: the discarded rest-stock composition is not recovered from true hidden states or the joint oracle.

Do not force all rest trips to occur only at clock0: stochastic buyers and price changes allow earlier orders and occasional shortages. The soft controller has focal-quantity/rest-trip-event alternatives, with the derived event probabilities as reference weights. Reset clocks are random transitions whose future values are averaged, not controllable actions. Focal immediate costs plus K once for any nonempty trip enter the objective. No second currentK is embedded in the reset logits.

Conditional focal likelihood is logP(focal quantities,observed rest-trip indicators)-logP(observed rest-trip indicators), with hidden focal stocks/clocks filtered in both terms. All focal components use the same K and observed price path. They remain statistically dependent.

AtK0, event weights/reset laws do not alter the focal soft optimum: require agreement with its exact independent policy, and require summed conditional likelihood agreement with full exact joint history likelihood. A failure stops validation. Exact stochastic policy iteration must satisfy normalization/convergence controls before the recovery test.

Admission: compare K MSE against exact joint inference(<=10% added error), nominal90 coverage(>=85%), bias and interval widths on all saved histories. Any uncertainty correction is reported separately; it cannot fix point bias. If this also fails, no real-storeK inference with these proxies: keep the neural runout path and continue decoder-independent Phase5 work. Equal clocks may conceal different non-earliest stocks, so passing numeric controls alone is not a recovery pass.
