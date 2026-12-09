# Exact conditional population recovery

The active benchmark is `results/p5/population_exact/beta_0p999/full/summary.json`:100 independently seeded two-product stores,156 weeks each, beta0.999. Both consumption rates and one sharedK per store are unknown; capacities, other costs, sigma and the price process are known. K is drawn from a declared discrete population on0:0.5:4; consumption is drawn uniformly on each product's declared grid. Capacities2..4, sigma0.08..0.25, holding/line costs and price persistence vary. All five menu kinds occur in five cyclic pair patterns; this is not exhaustive interaction coverage. This is an exact benchmark conditional on known nuisance parameters, not amortised encoder V2 or real-market validation.

| K metric | Separate stores with shared basketK | Hierarchical populationK |
|---|---:|---:|
| RMSE |0.757870|0.709408|
| Bias |0.230637|0.094322|
| Nominal90 coverage |100%|100%|
| Mean interval width |2.245|2.215|

Pooling narrows mean K intervals by1.34%, a modest effect. It improves K point estimates in this sample. Coverage is conservative, not demonstrated nominal90 calibration. Both consumption errors are below1e-15 with zero-width intervals and100% coverage under these deterministic finite-grid fixtures; this does not establish real-world precision. Hyperparameter uncertainty is fully mixed over a finite(mu,tau) grid; no plug-in hyperparameter approximation or duplicated likelihood is used. A separate two-store brute-force joint enumeration agrees within4.45e-16. The correct generating hyperparameter pair is included in the family; misspecification is not yet tested.

The five-store CPU dry run passed before the100-store run. Runtime50.53seconds; peak145.9MiB after retaining full histories and generative menus for later identical-history neural comparison. Impossible candidate log likelihoods are saved as JSON null with explicit -infinity semantics; no finite floor. The earlier beta0.98 benchmark remains preserved under the original paths and is not the active neural-comparison benchmark.

# Iowa adapter dry run

`results/p5/iowa_adapter_dry/summary.json` verifies the Phase0 verified-lines and Phase2 menu SHA256 values. Three complete observed weeks(7–27July2025) are retained for three deterministic store IDs. All204 rows are accounted for:105/47/52 rows and96/44/50 products. Full monthly menus attach for every product; there are no missing/unresolved records in this small sample. No purchased quantity is recoded into a different unit, no products are trimmed, and paid prices never fill posted-price gaps.

Real posteriors were NOT produced. Market-specific capacity/grid/nuisance priors and complete posted-price-calendar expectations are unfinished, and the exact small-basket backend cannot handle these44–96-product baskets. Neural integration waits for a frozen validated decoder. The dry run is an adapter/input-integrity result, not market inference or an economic claim.
