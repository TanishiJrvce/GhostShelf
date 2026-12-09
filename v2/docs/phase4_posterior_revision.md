# Latest owner revision

Old run stopped383; latest durable375 and350 archived. New run loads actor200 ONLY and creates fresh Adam: optimizer reset at warm start.100% full156 history batches; >=64worlds per size before training. Windows diagnostic only. Original156 and4heldout selection worlds per size drive decisions; final worlds untouched. Probes every25updates or60minutes, checkpoint/exposure counts each time. GPU timings reported with projected hours; wait for owner if>24hours. CPU recheck and GPU preflight must match new sources. Push code-backup after stop, CPU, GPU and every probe. Phase5 real histories require validated156 spans and matching uniform stock prior, or length-specific recovery.

# Posterior objective revision and separate second-runout experiment

Owner10December2026: finish current step400 and unchanged32world x8history selection, then stop; archive350/400 with diagnostics. New run starts original200 model/Adam/RNG, architecture unchanged. Sequential weights unchanged. CPU dry run then GPU timing/precision before training.

## Objective-only run

Previous loss ALREADY used exact-posterior-weighted curve errors and posterior KL, plus slope and inventory-belief penalties averaged over prefixes. New history loss is ONLY terminal KL(exact joint posterior over consumption1,K || neural joint posterior), per history, with identical uniform joint prior and hidden-stock integration. Remove curve, slope, prefix-averaged and belief penalties from this history objective. Policy loss, matched pairs,70/30 occupancy, sampled monotonicity,32policy worlds and sigma scaling remain unchanged. Added scalar policy telemetry was CPU-tested to give identical full parameter gradients.

At least50% of history batches within EACH basket size are full156weeks, with uniform starting-stock prior matching selection. Remaining52windows retain declared candidate-specific stationary starting-stock priors. Reduce histories/world to1 before shortening histories; retain2three-product worlds per history update averaged at aggregate weight2, one2product world at weight1. Exact full-history target pool grows toward128worlds per size on CPU without restarting; it reuses complete cached economic worlds and verifies old exact targets. Full histories are freshly simulated, never stitched stationary windows.

Every25updates evaluate8fixed worlds per size per horizon (32total). Original156 cohort was seen before warm-start200;52cohort was seen by previous revised run and may not yet be seen by the new run. Log actual new-run exposures explicitly. Same histories and baseline200, terminal KL/history loss, mean per-world K RMS displacement, signed displacement. At300 (100newupdates), stop/report if full156displacement fails to improve versus200 for either size. This is a diagnostic stop, not a gate pass. Selection remains32balanced worlds x8histories, final worlds untouched, same <=10% added K MSE and >=85% coverage requirements.

The baseline CPU evaluation completed32worlds in363seconds. Full156 K RMS displacement:0.211454 for2products,0.417593 for3products. Finalized CPU preflight PASS, analytic KL gradient error5.56e-17, policy telemetry gradient change0, peak1321MB. GPU runtime/precision and training still queued behind old selection400. Do not advertise25-minute feedback until measured GPU update/probe times exist.

Initial concurrent CPU baseline/cache/preflight left0.67GB free of15.26GB RAM. Cache generation was stopped with completed targets preserved, then resumed after baseline/preflight finished. Scheduling change only; no precision reduction.

## Separate architecture candidate

Energy: independent local cost/value plus K once for nonempty trip plus G(m1,m2)+sum_j phi(h_j,m1). m1,m2 are smallest/second-smallest post-order cover, counting ties with multiplicity. Existing phi retained. A zero-initialized residual head depending on both covers extends existing G without changing its warm-start function. Existing K/sigma gate preserves K0 and pack identities.

For l<u define product weight categories L:h=l, U:h=u, H:h>u, with phi tilting at l. Positive4-state recurrence tracks exactly one L and at least one U. For l=u a3-state recurrence tracks number of L capped at2, accepting>=2; H is h>l. These disjoint events partition baskets by first2order statistics, including ties, without subtracting nearly equal probabilities or enumerating baskets. Sum event mass*exp(-G(l,u)); existing empty-basket correction charges K once. Suffix recurrences sample exact category-conditioned baskets.

Work is linear in products PER runout PAIR after local menu sums, and depends on menu size and number of support pairs (up to quadratic in unique cover support). No unconditional O(products) claim. Measure24-product time/memory before scalability claims. Tie-error enrichment is association, not an architectural impossibility proof; existing additive phi already responds to tied product covers.

Separate untrained CPU candidate checks PASS: brute-force normalization max3.56e-15, K0max4.45e-16, pack odds max2.85e-14, finite gradients, sample shape; zero-residual warm agreement max5.69e-14. Complete2break/3pack fixture path retained. CPU33.8seconds, peak680MB. Candidate NOT imported by objective-only trainer. Architecture training waits for objective feedback; post-training A4 tie-share remains pending.

## Saved free-G capacity check on original8fixtures

Same previously measured training fixtures; free state/world-specific G, not learned NN. Phi absent in this G-only comparison; retained phi is richer than either row. Values below are certified best normalized-TV projections for these free-G families.

| Products | Fixture | Free G(m1) TV | Free G(m1,m2) TV |
|---|---:|---:|---:|
| 2 | 1 | 0.077206 | 0.000000 |
| 2 | 2 | 0.005550 | 0.000059 |
| 2 | 3 | 0.026699 | 0.000008 |
| 2 | 4 | 0.002234 | 0.000768 |
| 3 | 1 | 0.013450 | 0.002853 |
| 3 | 2 | 0.066641 | 0.031045 |
| 3 | 3 | 0.069139 | 0.019712 |
| 3 | 4 | 0.097658 | 0.013691 |

Across8 mean0.044822 ->0.008517; worst second-runout residual0.031045. Additional representational capacity, not a neural recovery guarantee.

Additional candidate checks: trained checkpoint200 phi migration changes scores by0 on tested fixtures; matched-shape physical pack marginalization error<=2.85e-14. FP32 re-batching error4.10e-6 and action-count batching error3.89e-8 are separately reported, not hidden by a relaxed algebra tolerance. Selected-checkpoint likelihood/recovery precision still required; no architecture training has started.
