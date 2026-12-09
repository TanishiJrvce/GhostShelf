# Sequential decoder: completed evaluation

Training completed 4000 steps after resuming checkpoint 1000, without another CUDA error. Both evaluations use the same saved neural actor, without joint planner refinement. No new training was started.

## Independent probability and sequence checks

All 32 new worlds completed (16 per basket size). Sequence errors compare deterministic 52-week distributions, initialized identically and uniformly over stock/price states.

| Products | Mean action TV | Mean absolute annual trip error | Worst annual trip error |
|---|---:|---:|---:|
| 2 | 0.08200 | 0.975 | 2.526 |
| 3 | 0.16112 | 3.235 | 8.417 |

## Conditional parameter recovery

All 16 worlds and 1024 histories completed. Starting inventory is integrated out. Product-1 consumption and shared trip cost are inferred on a coarse discrete grid; other parameters are known. This is a conditional pilot, not full encoder V2.

| Products | Exact K RMSE | Neural K RMSE | Added K MSE | Exact coverage | Neural coverage | Budget met |
|---|---:|---:|---:|---:|---:|---|
| 2 | 0.8451 | 1.2062 | 103.8% | 98.6% | 74.8% | False |
| 3 | 1.0769 | 1.7640 | 168.3% | 99.0% | 55.7% | False |

The existing provisional budget allows at most 10% additional estimation MSE and requires at least 85% coverage for nominal 90% intervals. TV is diagnostic; it is not converted to a classification accuracy. Completion of execution does not establish a passing Phase 4 freeze.

Detailed recovery uncertainty and counterfactual diagnostics: `results/p4/sequential_calibration_matched_cuda_resume_1000/full_summary.json`. Individual sequence results: `results/p4/sequential_v1/full`.

Candidate SHA-256: `142cc09aa62c2a6ec281175aa9a474f42084c6e32bc9c1e79c63230368260394`.
