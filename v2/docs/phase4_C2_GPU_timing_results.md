# C2 completed unshared-GPU timings

Recorded 2026-12-22T14:39:40.618202+00:00. All12timing cases complete; three repeats per setting at fixed weights. Source-matched CPU/GPU precision passed previously. The runtime-report boundary triggered before any calibration or disposable update. Actual costs were reported before resuming the authorized preflight; this is not a new production-training launch.

| Products | Distinct posterior worlds | Median seconds | Maximum seconds |
| --- | ---: | ---: | ---: |
| 2 | 8 | 194.846 | 289.869 |
| 2 | 16 | 396.848 | 475.543 |
| 3 | 8 | 1147.241 | 1535.457 |
| 3 | 16 | 2496.843 | 2628.730 |

Projected40calibration+40disposableupdates:32.152hours, based on the mean of the two basket-size16world medians and alternating sizes. Estimated calibration and update portions are each half, about16.1hours. Actual worlds and contention vary; no completion guarantee. Excludes future evaluation/checkpoint overhead.

| Future full-objective updates | Projected hours | Projected days |
| --- | ---: | ---: |
| 500 | 200.95 | 8.37 |
| 1000 | 401.90 | 16.75 |
| 2000 | 803.80 | 33.49 |

These long fine-tune projections are planning evidence only; no500/1000/2000-update training run is authorized. Full objective would start from a future enlarged-pool policy checkpoint, which does not yet exist. Initialization here remains the preflight15,000checkpoint.

| Setting | Mean loading seconds | Mean policy transfer/forward/backward seconds | Mean posterior filter/replay seconds |
| --- | ---: | ---: | ---: |
| J2/H16 | 3.469 | 34.656 | 381.537 |
| J3/H16 | 4.109 | 34.520 | 2256.778 |

Observed combined GPU memory max:397.0MiB. The posterior filter/replay section dominates runtime; these timers do not isolate CPU filtering from GPU replay, so memory usage alone does not prove the precise cause. CPU B jobs were active, so GPU-exclusive timing still includes possible CPU/disk contention. No model/horizon/grid/world count was reduced.

Selected settings remain16distinct posterior worlds and additive pairs,40calibration batches to equalize median gradient norms, independent5xrunning-median component caps and40disposable updates. Production fine-tuning remains prohibited until explicit owner confirmation. All existing saves are reused on resume.

At report:965complete policies and963compact archives/7704histories. No worker errors.
