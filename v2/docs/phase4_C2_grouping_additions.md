# C2 additions and subsequent training order

Owner authorization12December2026. The existing1/4/8 timing sweep continues unchanged. New work uses isolated CPU copies at checkpoint15,000, IDLE priority under the10% main-training budget. No full-objective production training is authorized.

## History-gradient variation

Select16 existing training worlds per basket size, recording seeds and four history indices/world before computation. Compute all128 individual full156-week posterior gradients at the same weights, with no optimizer movement. Store the complete158,066-coordinate vectors losslessly, with checksums, parameter ordering inherited from the fixed actor, and per-history exact-reference diagnostics. Three-product gradients include the existing aggregate2x multiplier; this constant cancels in the relative-error comparison within size.

For each basket size, let the overall mean be the mean of its64 stored gradients. Report the expected norm of `(group mean - overall mean)/norm(overall mean)` for H4 and8 using10,000 resamples. One-world samples choose a world uniformly and resample its four stored histories **with replacement**. Thus H8 here is a bootstrap, not eight distinct observed gradients from that world. Distinct-world samples choose H worlds without replacement and one of the four histories from each. This estimates variation in the empirical16-world population, not uncertainty about all possible worlds.

Compute the resampling norms through the centred64x64 Gram matrix, avoiding a huge draws-by-parameters tensor. The CPU check agrees with direct vector calculations to2.22e-16. Report Monte Carlo uncertainty: a grouping is clearly lower when the95% Monte Carlo interval for the difference of expected relative errors excludes zero. This interval concerns simulation error only; it is not a scientific gate or a generalization confidence interval.

Measure actual posterior computations separately for both groupings, H4/H8 and both basket sizes, with three recorded repeats. Within-world H8 timing uses eight actual cached histories, unlike the four-history bootstrap. Distinct-world timing uses H actual worlds and one history each. Candidate grids and hidden starting-stock sums remain complete.

## Pair variants

| Variant | K-pairs | Usage-pairs | Singles | Logical candidates/size | Distinct parameter worlds/size | Total state examples across sizes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small pair share | 1 | 1 | 10 | 14 | 12 | 896 |
| Replacement pair share | 4 | 2 | 2 | 14 | 8 | 896 |
| Additive pair share | 4 | 2 | 10 | 22 | 16 | 1,408 |

Construct one additive master batch and retain subsets for both controls. Shared candidates retain identical stock/price samples, full action menus and importance weights. Each pair samples the mean of its members'70/30 occupancy mixtures; ordinary policy KL retains the member/mixture importance correction. The CPU check confirms identity exactly. Report three matched timing repeats for all variants, independently of the earlier sweep's timing seeds.

## Handoff and40-update preflight

An OS-directory-event waiter observes the old timing summary and holds that disposable worker only AFTER the full old sweep finishes. It uses no polling loop and changes none of that sweep's source/configuration. It records that no old optimizer update began. The old automatic calibration/preflight is superseded. Do not resume the held old worker as generic budget recovery.

The new preflight first considers H8, then H4, using the clearly lower-variance grouping whenever feasible. Prefer additive pairs; if their measured CPU update exceeds600seconds, consider the replacement and then small-pair option. Use the higher-variance grouping only when preferred groupings exceed the budget. If no grouping is clearly lower or none fits, report that instead of silently guessing. Per-size pair settings remain fixed on every policy batch; alternating the history size does not alter that policy contract.

Component-sum timing estimates are verified with full combined CPU updates of each basket size before calibration. The combined check must pass the600-second rule. Then40 frozen-initializer calibration batches set fixed weights from raw-gradient medians; fresh Adam and40 disposable CPU updates follow, with the previously requested per-component5x past-median cap (window50, seeded with40 calibration norms). No global clip. All cap events, norm distributions, cosines and largest posterior-loss histories remain required. Sources, settings, optimizer/RNG and cap histories are saved. No scientific gate changes.

Scripts: `measure_phase4_C2_grouping.py`, `handoff_phase4_C2_sweep.py`, `preflight_phase4_C2_selected.py`. Results live under `results/p4/head4_generalisation_30000/followup_ABC/C2/additions/`.

## Planning after head4

1. Head4 finishes unchanged at30,000; that final checkpoint remains its result.
2. Further policy-KL training uses the enlarged pool as complete worlds arrive.
3. A full-objective fine-tune starts from that later policy-KL checkpoint; it is not another30,000-update full-objective run.

These are the planned stages, not launches approved by this document. After head4 ends, measure unshared GPU update time for policy KL on the actually available enlarged pool and the full objective at the chosen settings. Record the actual pool counts/checksums and checkpoint; do not label old-pool timing as enlarged-pool timing. Preserve batch/model size, precision evidence and memory limits. Include loading/transfer, forward/backward, filter/gradient replay, optimizer and peak memory. Project full-objective times as500,1,000 and2,000 times the measured per-update cost, distinguishing computation from checkpoint/evaluation overhead. No full-objective production training starts before owner confirmation; numerical guards remain unchanged. C1's evidence-based precision proposal, if any, still needs owner confirmation before adoption.
