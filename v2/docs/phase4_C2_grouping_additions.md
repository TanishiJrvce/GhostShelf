# C2 additions and subsequent training order

> Owner update12December: CPU runtime no longer chooses history count, grouping or pair variant. The historical600-second selection/check rules below are superseded by `phase4_C2_GPU_preflight_plan.md`. The CPU measurement workers continue unchanged; their bootstrap/runtime proposals are not the authoritative preflight settings.

Owner authorization12December2026. The existing1/4/8 timing sweep continues unchanged. New work uses isolated CPU copies at checkpoint15,000, IDLE priority under the10% main-training budget. No full-objective production training is authorized.

## History-gradient variation

Select16 existing training worlds per basket size, recording seeds and four history indices/world before computation. Compute all128 individual full156-week posterior gradients at the same weights, with no optimizer movement. Store the complete158,066-coordinate vectors losslessly, with checksums, parameter ordering inherited from the fixed actor, and per-history exact-reference diagnostics. Three-product gradients include the existing aggregate2x multiplier; this constant cancels in the relative-error comparison within size.

For each basket size, let the overall mean be the mean of its64 stored gradients. Report the expected norm of `(group mean - overall mean)/norm(overall mean)` for H4 and8 using10,000 resamples. One-world samples choose a world uniformly and resample its four stored histories **with replacement**. Thus H8 here is a bootstrap, not eight distinct observed gradients from that world. Distinct-world samples choose H worlds without replacement and one of the four histories from each. This estimates variation in the empirical16-world population, not uncertainty about all possible worlds.

Compute the resampling norms through the centred64x64 Gram matrix, avoiding a huge draws-by-parameters tensor. The CPU check agrees with direct vector calculations to2.22e-16. Report Monte Carlo uncertainty, but **bootstrap results are diagnostics only** after the owner's finite-population correction. They do not choose the preflight grouping.

### Owner correction: unbiased variance components govern grouping

For M=16 worlds and n=4 histories/world, let g_ih be the full gradient vector, g_i its world mean and g the overall mean. Using the same stored gradients and their Gram matrix:

```
MS_within  = sum_i,h ||g_ih - g_i||^2 / [M(n-1)]
MS_between = n * sum_i ||g_i - g||^2 / (M-1)
W_hat = MS_within
B_hat = (MS_between - MS_within) / n
```

Under independent histories conditional on world, E[MS_within]=W and E[MS_between]=W+nB. Thus these are unbiased **traces** of within-world and between-world gradient covariance. No independence of weeks within a history is assumed. Keep signed B estimates; do not silently truncate negative estimates or take square roots of negative predicted variances.

For a large pool, report `sqrt(B+W/H)/||g||` for histories from one world and `sqrt((B+W)/H)/||g||` for H distinct worlds, at H4 and8. Use these component predictions for grouping, not the bootstrap. The B/W estimates are unbiased; nonlinear RMS predictions and the normalization by estimated mean norm are plug-in estimates, not unbiased estimates or confidence statements.

The old H8 distinct-world bootstrap's finite-world correction is8/15=0.5333 for its world-sampling component. Resampling four observed within-world residuals uses variance3/4 of their unbiased sample variance. The ANOVA decomposition addresses these directly; do not multiply the entire bootstrap variance by one blanket factor.

The two-product64-gradient result is B=3429.514304, W=318.022537, B/(B+W)=0.915138, and overall mean norm16.402358. B and W have squared-gradient-norm units.

| H | One-world predicted relative RMS | Distinct-world predicted relative RMS |
| --- | ---: | ---: |
| 4 | 3.611492 | 1.866108 |
| 8 | 3.590977 | 1.319537 |

These point estimates favor distinct worlds subject to the runtime check;16 worlds do not establish population certainty. Three-product results wait for its64 stored gradients. No extra neural evaluations are needed. The estimator's CPU check exactly matches direct ANOVA; a seeded5,000-replicate reference gives mean B1.00613 (true1, MCSE0.00364) and mean W0.70156 (true0.7, MCSE0.00132). A negative-B fixture confirms signed estimates are retained.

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

The new preflight first considers H8, then H4, using the grouping favored by the **large-pool unbiased variance-components estimates** whenever feasible. Prefer additive pairs; if their measured CPU update exceeds600seconds, consider the replacement and then small-pair option. Use the higher-variance grouping only when preferred groupings exceed the budget. A negative B holds automatic grouping choice for reporting rather than silently constraining the unbiased estimator. Per-size pair settings remain fixed on every policy batch; alternating the history size does not alter that policy contract.

Component-sum timing estimates are verified with full combined CPU updates of each basket size before calibration. The combined check must pass the600-second rule. Then40 frozen-initializer calibration batches set fixed weights from raw-gradient medians; fresh Adam and40 disposable CPU updates follow, with the previously requested per-component5x past-median cap (window50, seeded with40 calibration norms). No global clip. All cap events, norm distributions, cosines and largest posterior-loss histories remain required. Sources, settings, optimizer/RNG and cap histories are saved. No scientific gate changes.

### Operational suspension is separate from compute time

Native suspension is included in the original workers' wall-clock timers. Preserve those raw readings. `phase4_pause_timing.py` writes separate active-timing artifacts subtracting only the overlap with documented native suspend/resume intervals. Contention, loading and I/O remain included. The suspended sweep case J3/H1/repeat2 recorded6368.840586seconds raw, including6243.444619seconds of intentional suspension:125.395967seconds active. Its policy/posterior sub-timers remain explicitly labelled raw where exact component endpoints were not stored.

Retrospective timings infer the endpoint from the atomic result file's modification time, with small write-lag uncertainty stated. The future selected preflight uses direct UTC/performance-clock endpoints and records both raw and pause-adjusted durations. The600-second cutoff is unchanged. Preserve any old raw runtime-limit failure as such; it is not a numerical/hash guard pass and does not replace the new combined CPU check. The event waiter accepts a closed30-case raw timing sweep without declaring its raw resource check passed. It never permits an old optimizer update to begin.

Worker-name journal matching follows restarts without assuming a fixed PID. Direct prospective timers use their actual current PID. Interval unions avoid duplicate/overlapping pause counts. Five CPU interval tests pass. Running sweep/gradient/model sources are unchanged; the selected preflight had not started when its timing instrumentation was updated.

Scripts: `measure_phase4_C2_grouping.py`, `phase4_gradient_variance_components.py`, `handoff_phase4_C2_sweep.py`, `preflight_phase4_C2_selected.py`. Results live under `results/p4/head4_generalisation_30000/followup_ABC/C2/additions/`.

## Planning after head4

1. Head4 finishes unchanged at30,000; that final checkpoint remains its result.
2. Further policy-KL training uses the enlarged pool as complete worlds arrive.
3. A full-objective fine-tune starts from that later policy-KL checkpoint; it is not another30,000-update full-objective run.

These are the planned stages, not launches approved by this document. After head4 ends, measure unshared GPU update time for policy KL on the actually available enlarged pool and the full objective at the chosen settings. Record the actual pool counts/checksums and checkpoint; do not label old-pool timing as enlarged-pool timing. Preserve batch/model size, precision evidence and memory limits. Include loading/transfer, forward/backward, filter/gradient replay, optimizer and peak memory. Project full-objective times as500,1,000 and2,000 times the measured per-update cost, distinguishing computation from checkpoint/evaluation overhead. No full-objective production training starts before owner confirmation; numerical guards remain unchanged. C1's evidence-based precision proposal, if any, still needs owner confirmation before adoption.
