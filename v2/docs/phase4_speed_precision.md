# Speedup precision verification and GPU restart

The owner authorized resuming only after checking that the exact observed-basket speedup preserves inference precision. Both actor families were checked, but only extended runout is being trained; the saved sequential model is retained as a comparator.

`verify_phase4_speed_precision.py` compares the optimized path with an independent full-action normalized forward filter over all stock states and compatible pack compositions. It also checks the original probability-space filter, full-table deterministic-path scoring, joint consumption/K likelihood curves, posterior means, peaks, interval endpoints/widths, inventory beliefs and the complete history-objective gradient. Fixtures use two/three products, eight histories each, 156 weeks, six joint parameter candidates, two price breaks, three pack listings, zero/positive K and sigma 0.20/0.05. No selection or final worlds enter this verification.

## Results at the verified microbatch of 32

| Device / model | Max likelihood discrepancy | Max parameter-mean discrepancy | Intervals and peaks |
|---|---:|---:|---|
| CPU runout | 3.64e-12 | 6.22e-15 | Identical |
| CPU sequential | 3.64e-12 | 3.00e-15 | Identical |
| GPU runout | 1.10e-6 | 8.35e-8 | Identical |
| GPU sequential | 2.24e-5 | 3.71e-7 | Identical |

CPU complete-history loss: original 1.8198097437751588, optimized 1.8198097437751557. Relative parameter-gradient discrepancy 1.18e-6, with float32 neural parameters. Likelihoods/filter calculations remain float64; matmul precision is explicitly `highest`; AMP/reduced precision is not used. No history truncation, parameter-grid coarsening, probability floor or economic menu truncation was introduced. Index-cache int32 values are exact integers and are converted to long for indexing. Physical-prefix pruning removes only mathematically impossible paths, not low-probability paths.

The first GPU check at different reference/query microbatches (32/128) exceeded the predeclared raw-curve numerical check for sequential (relative curve discrepancy 0.00023912). Its parameter-mean discrepancy was 2.85e-7 and all intervals/peaks agreed. A fixed-weight batch-layout diagnostic found max absolute likelihood errors for runout of 1.09e-6 / 0.00015076 / 0.00004734 at chunks 32/64/128; sequential 0.00001387 / 0.00021252 / 0.00023083. We aligned the microbatches at 32 and reran the complete CPU/GPU checks. Acceptance tolerances were not loosened. This is ordinary FP32 batch-layout roundoff, not a change to the mathematical policy, but it is recorded rather than silently ignored.

These finite-fixture results do not guarantee bit-identical nonconvex training trajectories or universal agreement at every future weight. Recheck the selected trained checkpoint against the independent reference before freeze; final recovery and Sequence V1 remain mandatory. The scientific MSE/coverage requirements were not changed.

## Restart

### Log-belief underflow correction (9 December)

The first baseline selection stopped at world 26: an exact-positive stock belief was compared with a neural probability that had underflowed to zero. The neural log belief was finite (-845.7784579110139); this was numerical underflow, not physically removed inventory support. The auxiliary belief KL now uses grouped log beliefs directly. No probability floor, history removal or gate relaxation was introduced. CPU and GPU replay of the actual failed cohort passes with finite gradients; the synthetic analytic-gradient discrepancies are below 8.3e-15. Original likelihood and probability outputs are unchanged. Current CPU/GPU speed-precision checks were rerun and passed after the correction.

The restarted baseline completed all 32 worlds x eight histories and saved step-zero latest/best checkpoints. Initial exact-target training-block generation follows this baseline; a step-zero checkpoint is not a trained result. Evidence: `extended_runout_history/logbelief_cpu_check.json`, `logbelief_cuda_check.json`, `belief_underflow_diagnosis.json`, `selection/step_000000.json`.

The stopped start had not created an optimizer checkpoint; restart therefore uses the identical preserved runout warm start (SHA256 `ff382f6ec66bb9f3c5a18347fc3ed6eaf58c902fa23e51ee44d2f713f8d900bf`) and reuses completed selection cohort caches. Sequential comparator SHA256 remains `142cc09aa62c2a6ec281175aa9a474f42084c6e32bc9c1e79c63230368260394`.

Current entry point `train_phase4_extended_runout.py`: GPU, 2000 requested updates, fresh block every 100 updates, 32 source pairs per size, four history cohorts per size/block, four training histories/cohort; actual 32-world policy steps with eight explicitly matched worlds. Checkpoint selection: 32 separate worlds x eight histories, including displacement, posterior-surface Hellinger distance and interval-width error, with primary-gate preference. Atomic checkpoints every 25 updates. Final seed 2740631 is reserved and unused. Initial selection is evaluated before optimizer updates; no accuracy/freeze claim is implied by RUNNING.

Evidence: `results/p4/precision_verification/cpu.json`, `cuda.json`, `fixtures.pt`, and `results/p4/extended_runout_history/{cpu,probe,train_manifest,selection_progress,data_progress}.json`.
