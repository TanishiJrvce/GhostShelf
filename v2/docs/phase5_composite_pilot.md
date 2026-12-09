# Focal-plus-composite admission pilot

## Conditional-component follow-up

On the same saved12worlds, focal-history conditional likelihood is computed as logP(focal,rest)-logP(rest), with the denominator integrating over unobserved focal actions and hidden stock. This avoids repeatedly scoring rest marginals. AtK0 its summed log likelihood matches exact joint independence within2.65e-9. This is a numerical/control success, not positive-K validation.

Conditional composite KRMSE0.84843; addedMSE59.60%; raw coverage96.35%; mean interval width1.60417. Mean signed bias falls to0.08437 but squared error worsens, illustrating why mean bias/coverage alone do not establish fidelity. The tested13/26-week block-objective bootstrap gives39.58%/37.24% coverage and is not validated. Both sum-stock constructions fail the added-error criterion before any real-data deployment. This does not establish that all composite likelihood designs fail; it identifies a missing rest-state representation in these prototypes. A new rest-state/process design must be reported before further modeling. Results: composite_validation/conditional/summary.json. Histories, menus and likelihood curves are preserved; no fresh simulations or neural-training changes were used for this follow-up.

This CPU pilot tests one explicit sum-of-rest-stock approximation before real-data use. Twelve three-product worlds have32 independent histories each. Products have common physical/monetary primitives and flat menus; consumption and nuisance parameters are known; sharedK varies on0:0.5:4. This is an intentionally favorable aggregation subdomain, not validation of real heterogeneous baskets.

For each focal product, the other two products become one stock with summed capacity/usage. Nominal rest action multiplicities enter as logit multiplicity weights. The starting-stock prior is the push-forward of the original uniform component-stock prior, not an invented uniform aggregate prior. Complete observed purchases and prices are identical across inference methods. Composite likelihood sums all three focal+rest log likelihoods.

| K metric | Exact joint | Raw composite | Block13 adjustment | Block26 adjustment |
|---|---:|---:|---:|---:|
| RMSE |0.67158|0.78526|0.78526|0.78526|
| Added MSE relative to exact |—|36.72%|36.72%|36.72%|
| Nominal90 interval coverage |99.74%|74.22%|51.82%|52.08%|
| Mean interval width |1.40625|0.89844|0.43378|0.43577|

The adjustment is a within-store conditional-likelihood-contribution block bootstrap(199replicates), retaining original filtered-stock contexts. It is not a generative bootstrap formed by splicing purchase weeks into inconsistent inventory paths. Raw intervals are discrete posterior credible intervals; adjusted intervals are basic-bootstrap confidence intervals. This particular adjustment performs poorly and is not validated. A different sandwich/bootstrap construction must not be assumed to solve the problem. There are384 histories but only12 economic worlds; do not treat this as384 independently sampled market configurations.

The proxy adds point error as well as undercoverage. Sum stock loses economic state: with rest consumption(1,1), stocks(0,2) and(1,1) both sum to2. With no purchase their next stock totals are1 and0 respectively. The proxy predicts0 for both. Unequal stock cannot be transferred between products to cover a shortage. Individual capacity and feasibility constraints are lost too. Retaining action multiplicities and a correct pushed-forward prior does not restore that information. This is a structural approximation, not a numerical exact reduction. The current evidence does not justify applying it to Iowa or rejecting all possible composite constructions.

CPU dry run(1world,4histories) preceded the pilot. Pilot21.28seconds/45.0MiB. Independent full-action filtering agrees with the increment scorer under numerical_controls.json. No GPU training settings or canary supervision changed. The next design discussion must define a richer rest state or a separately justified trip process and validate its point error before trusting an interval correction.
