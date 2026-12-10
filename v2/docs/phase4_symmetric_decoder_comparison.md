# Identical-product decoder comparison protocol

Approved scope: capacities2/3/4, quantum0.5, three common price regimes, flat/all-unit menus. Scale J3/5/10/15/20 subject to measured600s/4096MiB per exact solve. Report tested cells and resource failures separately; absent cells are not passing validation. The CPU track stops its own workers if shared free RAM crosses1GiB to avoid forcing a GPU job to pause.

Step2 uses fixed snapshots of original best and second latest, with checkpoint hashes and steps recorded before evaluation. Neither snapshot is called a scientifically validated decoder freeze. Within each capacity/J use at least8 identical-product worlds, both menu types, K spread across0–4 and grid-aligned usage0.5–2; log complete primitives and seeds. J>3 is basket-size extrapolation. Report any additional usage/cost/menu extrapolation independently.

Action TV must be over labelled baskets or mathematically equivalent multiplicity-weighted macro actions, preserving equal-quantity pack identities. Record weighting over stock states and price regimes explicitly; report stationary-weighted and uniform-state diagnostics separately. Do not sum TV over unordered actions without multiplicity.

K recovery uses8 exact-policy-generated156-week histories per world, identical histories, K grid, prior, hidden-starting-stock integration and interval rule for both actors and exact inference. Report exact/neural RMSE, absolute and fractional added MSE, signed bias, coverage and widths, not coverage alone. Plot these and action TV against J, faceted by capacity, with explicit unavailable/resource-limited cells.

## Exact filtering issue to resolve before recovery numbers

The symmetric control state is an occupancy vector. Actual observations label product purchases. Conditioning on different product-specific purchase histories generally destroys exchangeability across products: two hidden labelled-stock assignments can have the same aggregate counts but different probabilities for the next labelled observed basket. The existing observed-history filter enumerates labelled initial-stock paths, not only occupancy vectors. Therefore the new DP does not by itself supply an exact large-J history filter. Known-starting-stock, particle or pseudo-likelihood recovery must not be reported as uniform-hidden-stock exact recovery. Test the intended compressed filtering law against the existing exact filter at J2/3 before scaling it. If exact integration cannot fit, report the missing recovery cell explicitly and retain action-level results; do not silently substitute an approximation.

Status: domain scaling running; decoder error and recovery curves have not yet been measured. Iowa predictive checks remain prepared and unrun.
