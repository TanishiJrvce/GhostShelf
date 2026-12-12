# A/C/B follow-up: 12 December 2026

The head4 production run remains unchanged to update 30,000. The final checkpoint remains the result. A is complete; C's CPU check passed but its shared GPU precision check failed. B's data-only pilot passed and policy generation is authorized after reporting these estimates.

## C: precision failure preserved

The first shared GPU update stopped before an optimizer step. Relative gradient L2 differences were 6.044e-6 (policy), 3.752e-5 (pair), and 2.038e-4 (posterior); the posterior limit was 1e-4. Posterior loss absolute difference was 5.021e-5, exceeding 1e-5. The guard remains unchanged. CPU20 passed: median 139.004 s, maximum 535.110 s, peak 1019.973 MiB. Shared GPU20 has not passed and no production full-objective training has begun.

A frozen, identical-weight 16-query diagnostic found maximum CPU/GPU observed-action log-probability error 2.6064e-5 in the original mixed-precision neural path. A diagnostic FP64 linear-layer control reduced it to 4.7655e-7; independent base-Q difference was zero in both. This supports arithmetic in the neural path as a contributor. It does not prove full-history/gradient agreement, and the control is not an adopted trainer change. No optimizer or production parameter was changed. Failure evidence is retained under `results/p4/head4_generalisation_30000/followup_ABC/C/`.

## B: estimates reported before bulk policy generation

One complete candidate-grid world per basket size was measured. All policies, states, actions and exact occupancy weights are retained. CPU scalar-reference and baseline-reuse checks passed. The registry contains 1,000 new worlds per basket size with zero recorded seed overlap.

| Per-world workload | Two products | Three products |
| --- | ---: | ---: |
| Full policies and occupancy, active seconds | 3.381 | 321.300 |
| Policy storage, bytes | 5,088,204 | 59,596,236 |
| Eight 156-week histories plus exact posterior targets, seconds after policies exist | 0.813 | 4.383 |
| Compact history-target archive, bytes | 4,831 | 4,396 |
| Uncompressed compiled observation-plan tensor bytes | 10,396,512 | 130,063,284 |

For 1,000 worlds of each size, the pilot projects **90.19 active CPU hours** and **60.24 GiB** for policies. The measured disk has **308.15 GiB free**. An intentional 7,510.639-second suspension is excluded from the three-product estimate; the raw elapsed time is preserved separately. Wall-clock completion will also depend on background-budget pauses and laptop availability. One fixture per size is a limited runtime estimate: capacities and menus materially affect complexity.

After policies exist, the two history pilots project 1.44 CPU hours and 0.00859 GiB for compact targets across 2,000 worlds. Retaining all uncompressed compiled observation-plan tensors instead would add about 130.81 GiB. These history estimates exclude policy construction. **Bulk history generation is not authorized and has not started.**

The policy estimate was reported in chat before starting the authorized data-only build. No candidate grid, states, model size or update count was reduced. Saves are incremental with candidate checksums. CPU priority is IDLE, under the owner's 10% timing target and 15% emergency rule; main training has priority. C is stopped at its precision failure, not automatically retried.

Source evidence: `followup_ABC/B/estimates.json`, `B/active_estimate_summary.json`, `C/gpu_precision_failure.json`, `C/frozen_precision_path.json`, and the separate completed A reports. Future full-objective training and bulk history targets still require owner approval. Unshared GPU timing must be measured after head4 completes before a launch decision.
