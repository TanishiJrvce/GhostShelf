# Four CPU diagnostics of the stopped distillation pilot

All diagnostics use saved checkpoints and frozen target samples. No optimizer step, new training run, objective change, inference gate change or checkpoint selection is performed. Intermediate potential/TV measurements are post-hoc diagnostics explicitly requested after accepting the update100 result; they do not replace that result.

## 1. Did supervision move the predictions?

Same accepted states, same current-stock tie definition and same gauge at every checkpoint. Each entry is G RMSE / phi RMSE in sigma units, equal-world/equal-state as in the original report.

| Split / state | Update0 | Update25 | Update50 | Update75 | Update100 |
|---|---:|---:|---:|---:|---:|
| training / tied | 12.94842 / 4.96718 | 13.23866 / 4.96689 | 12.79388 / 4.96693 | 12.83761 / 4.96695 | 12.97905 / 4.96673 |
| training / untied | 15.43401 / 1.40089 | 15.49462 / 1.40086 | 15.39453 / 1.40086 | 15.37667 / 1.40086 | 15.39036 / 1.40086 |
| heldout / tied | 15.87143 / 5.95839 | 15.96360 / 5.95828 | 15.84225 / 5.95828 | 15.86186 / 5.95827 | 15.89779 / 5.95818 |
| heldout / untied | 17.15628 / 2.76479 | 17.10110 / 2.76476 | 17.14988 / 2.76475 | 17.11448 / 2.76474 | 17.12212 / 2.76472 |

Loss scalars below are the actual training logs, grouped by25 updates. Posterior KL is the mean per sampled history-world before the existing three-product weight2; supervised loss includes the fixed global coefficient. The policy objective also contains the separately reported matched-pair term. Fresh batches differ between updates: these means are not a controlled fixed-batch loss trajectory.

| Updates | History basket | Policy KL | Pair loss | Posterior KL | Weighted posterior | Weighted supervision |
|---|---|---:|---:|---:|---:|---:|
| 1-25 | all | 0.56734 | 0.12262 | 1.08092 | 2.12603 | 0.95029 |
| 1-25 | two | 0.59719 | 0.09129 | 0.06886 | 0.06886 | 0.77290 |
| 1-25 | three | 0.53501 | 0.15656 | 2.17732 | 4.35464 | 1.14246 |
| 26-50 | all | 0.57017 | 0.22693 | 0.69741 | 1.04706 | 1.41125 |
| 26-50 | two | 0.59638 | 0.29204 | 0.66877 | 0.66877 | 1.57019 |
| 26-50 | three | 0.54178 | 0.15640 | 0.72844 | 1.45688 | 1.23907 |
| 51-75 | all | 0.68180 | 0.16391 | 3.85906 | 5.42966 | 1.12406 |
| 51-75 | two | 0.62502 | 0.06625 | 4.40089 | 4.40089 | 1.12871 |
| 51-75 | three | 0.74331 | 0.26972 | 3.27208 | 6.54415 | 1.11902 |
| 76-100 | all | 0.58200 | 0.19282 | 3.16303 | 4.43535 | 1.21513 |
| 76-100 | two | 0.58139 | 0.18062 | 3.63597 | 3.63597 | 0.84800 |
| 76-100 | three | 0.58266 | 0.20604 | 2.65067 | 5.30134 | 1.61285 |

Per-component gradient norms were NOT logged during training. They are reconstructed for each actual update using its PRE-update checkpoint and exact RNG/batch identities. Policy KL, matched-pair and supervised gradients are evaluated on CPU. The total pre-clip gradient is recovered from consecutive Adam first moments: g_total=(m_t-beta1*m_(t-1))/((1-beta1)*clip_factor), with clip_factor=min(1,10/(logged_norm+1e-6)). Subtracting the other components, including the scheduled monotonicity gradient, gives the posterior gradient. No Adam update is executed. All100 batch target IDs, history seeds, end RNG states and replayed policy/supervised losses are checked against the recorded update.

Direct full156 CPU replay validated posterior norms on updates1 and5:

| Update | Direct norm | Reconstructed norm | Relative difference |
|---|---:|---:|---:|
| 1 | 5.314222839 | 5.314207931 | 0.000281% |
| 5 | 1.215311494 | 1.215300100 | 0.000937% |

The inversion is subject to FP32 moment roundoff and CPU/GPU arithmetic differences. Each update includes a conservative moment-inversion L2 roundoff bound; validation is not a claim of bitwise equality. Norms are over all G/phi coupling and conditioning parameters, before clipping.

| History basket | Policy KL norm median [min,max] | Policy+pair norm | Weighted supervised norm | Weighted posterior norm | Supervised/posterior median ratio |
|---|---:|---:|---:|---:|---:|
| all | 0.79647 [0.27311,2.24118] | 0.96882 | 1.85982 | 9.22115 | 0.23386 |
| two | 0.82363 [0.34379,2.13891] | 0.97691 | 1.85322 | 5.40946 | 0.56842 |
| three | 0.77182 [0.27311,2.24118] | 0.91623 | 1.86510 | 30.55683 | 0.10534 |

Per-update norms, all min/max/mean summaries and gradient alignments are in summary.json and losses_and_gradients_100.csv. Gradient alignment measures local conflict; changes in losses on changing batches alone do not establish a causal conflict. Five two-product posterior norms are within twice the moment roundoff bound; exclude their directional cosines as numerically indeterminate. All three-product posterior norms exceed this bound.

| History basket | Negative supervised/policy alignments | Median cosine | Negative supervised/posterior alignments | Median cosine |
|---|---:|---:|---:|---:|
| all | 57.0% | -0.09277 | 53.7% | -0.02409 |
| two | 57.7% | -0.17739 | 57.4% | -0.02702 |
| three | 56.2% | -0.05665 | 50.0% | 0.00353 |

## 2. Reachable versus unreachable G error

Reachability enumerates every feasible labelled basket, preserving all menu/pack actions; no probability cutoff is used. The probability-weighted measure uses the exact joint policy mass at each earliest runout. The stored G grid is built from feasible basket minima, rather than an arbitrary rectangular grid. Unreachable RMSE is N/A when there are no such entries, rather than a reported zero error.

| Update | Split / state | Reachable entries | Unreachable entries | Reachable SSE share | Unreachable SSE share | Exact-probability-weighted G RMSE |
|---|---|---:|---:|---:|---:|---:|
| 0 | training/tied | 1390 | 0 | 100.000% | 0.000% | 5.02084 |
| 0 | training/untied | 1614 | 0 | 100.000% | 0.000% | 14.36525 |
| 0 | heldout/tied | 373 | 0 | 100.000% | 0.000% | 4.61499 |
| 0 | heldout/untied | 382 | 0 | 100.000% | 0.000% | 5.18060 |
| 25 | training/tied | 1390 | 0 | 100.000% | 0.000% | 4.94747 |
| 25 | training/untied | 1614 | 0 | 100.000% | 0.000% | 14.11926 |
| 25 | heldout/tied | 373 | 0 | 100.000% | 0.000% | 4.68187 |
| 25 | heldout/untied | 382 | 0 | 100.000% | 0.000% | 5.18028 |
| 50 | training/tied | 1390 | 0 | 100.000% | 0.000% | 5.09307 |
| 50 | training/untied | 1614 | 0 | 100.000% | 0.000% | 14.55607 |
| 50 | heldout/tied | 373 | 0 | 100.000% | 0.000% | 4.54577 |
| 50 | heldout/untied | 382 | 0 | 100.000% | 0.000% | 5.22145 |
| 75 | training/tied | 1390 | 0 | 100.000% | 0.000% | 5.02100 |
| 75 | training/untied | 1614 | 0 | 100.000% | 0.000% | 14.45683 |
| 75 | heldout/tied | 373 | 0 | 100.000% | 0.000% | 4.54729 |
| 75 | heldout/untied | 382 | 0 | 100.000% | 0.000% | 5.20743 |
| 100 | training/tied | 1390 | 0 | 100.000% | 0.000% | 4.99837 |
| 100 | training/untied | 1614 | 0 | 100.000% | 0.000% | 14.36171 |
| 100 | heldout/tied | 373 | 0 | 100.000% | 0.000% | 4.62104 |
| 100 | heldout/untied | 382 | 0 | 100.000% | 0.000% | 5.15347 |

Raw reachable/unreachable RMSE and per-state SSEs are retained in each states_*.json. The ordinary loss averages categories within a state, then states/worlds; pooled category RMSE can differ because states have different numbers of feasible minima. A potential error is not itself a policy distance; shared energy shifts and low-mass categories make item4 necessary.

## 3. Stability of free-projection targets

Four training worlds were chosen with seed20261216 before refit results. Fifty distinct accepted positive-K states are sampled,25 tied and25 untied, balanced6/6/6/7 per world in each stratum. K0 is excluded from this sensitivity test because its allowed coupling is identically zero, so there cannot be two distinct allowed initial functions. Refits start from zero versus seeded independent N(0,1) logit potentials, with the same IPF order,1000-cycle limit, absolute residual<=1e-8 and log residual<=1e-5 quality rule, and the identical gauge. Rejected refits are reported and not replaced. Zero-start implementation is checked against the unmodified production fit.

| States | Attempted | Both accepted | Reachable G RMS difference | Unreachable G RMS difference | phi RMS difference | Maximum policy TV between accepted refits |
|---|---:|---:|---:|---:|---:|---:|
| tied | 25 | 25 | 0.159136029 | N/A | 0.157195027 | 8.50824831e-11 |
| untied | 25 | 25 | 1.73670913e-05 | N/A | 2.04539207e-05 | 4.76571935e-11 |
| all | 50 | 50 | 0.112526166 | N/A | 0.11115367 | 8.50824831e-11 |

Every state, world, initialization seed, cycle count and residual is retained in refit_specification.json and refits.json. These are stability diagnostics, not a new training-target acceptance rule.

## 4. Policy gap on those same fixed states

These are total-variation distances between full labelled-basket policies. The network uses its native complete-menu normalizer; the free policy is reconstructed from the stored gauge-fixed G/phi and exact independent costs/shared K. Exact/free TV is also given to distinguish projection error from network prediction error.

| Split / state | Network/free TV at0 | Network/free TV at100 | Free/exact TV |
|---|---:|---:|---:|
| training/tied | 0.120491 | 0.118615 | 0.000672406141 |
| training/untied | 0.197769 | 0.195555 | 0.000639932909 |
| heldout/tied | 0.148859 | 0.150020 | 0.00030152535 |
| heldout/untied | 0.138097 | 0.135342 | 0.000327051733 |

The strict original diagnostic stopped at update50 when native basket mass differed from1 by1.0580644e-7. At the failing state, the witnessed total matched exhaustive enumeration exactly, while the separate empty-basket log energy differed from its batched evaluation by1.0587265e-7. This is a small numerical discrepancy, not evidence of a missing basket. For diagnostic TV at50/75/100 only, normalize the enumerated native log energies and retain raw mass residual and raw half-L1 alongside the correction bound mass_error/2. At50 the largest TV correction bound is5.29e-8; update100 has4.63e-8. No production normalizer, probability, inference result or training objective was changed. The original0/25 raw half-L1 values passed the1e-7 mass check, so their difference from normalized TV is bounded by5e-8. This does not affect the displayed six-decimal comparisons.

## Interpretation — no fix adopted

Weak effective supervision is supported by the nearly flat fixed-state G/phi errors and small basket-TV movement. However, the supervised gradient is not absent or uniformly too small relative to policy: its median norm is1.865 versus0.916 for policy+pair on three-product updates. The posterior gradient median is30.557, exceeding supervised magnitude by over10x on23/48 three-product updates;33/48 such updates invoke global clipping. This supports scale imbalance and clipping as mechanisms that can limit effective progress, without proving that a new weight would solve it.

Unreachable-G target noise is ruled out for this target support: there are zero unreachable entries. Different accepted initializations produce tied-state coordinate differences(G0.1591 and phi0.1572 sigma RMS), while their policies differ by at most8.51e-11 TV. Thus some fitted potential coordinates are initialization-sensitive despite stable choices. This is not instability on unreachable G and is far smaller than the network potential errors; it should not be used to dismiss the network shortfall.

There is local gradient conflict: supervised versus policy+pair has a negative dot product on27/48 three-product updates; supervised versus posterior is negative on24/48, with median cosine about0.0035. This is mixed alignment, rather than uniform opposition. The logged supervised loss does not consistently fall while the others rise, and batches change. Consequently the evidence does not isolate a clean loss-tradeoff explanation. All hypotheses should be read together; no objective change or new training is authorized by this report.

All checkpoint hashes and complete per-state records are retained. No fix is run or adopted by this report.
