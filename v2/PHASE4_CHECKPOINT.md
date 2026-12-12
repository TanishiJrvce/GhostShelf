# Phase 4 checkpoint

10 December2026 — Requested9-run/2000-step copy sweep COMPLETE. Best mean
network/free TV0.065566(exact-policy KL at3e-3); all tested3e-3 objectives
remain above0.05. Owner's third diagnostic pattern holds under this setup,
not a mathematical representation impossibility. Production remains stopped
and unchanged; no decoder freeze or fix authorized. All45 snapshots under
projection_distillation/overfit_sweep; earlier8.322e-6 result was free IPF,
not a neural fit. See overfit_sweep/report.md for metrics and timing.

10 December2026 — Mechanical follow-up diagnostics complete. No missing/frozen
optimizer parameters or coordinate mismatch; phi gradients nonzero and head
updates. Phi hidden layers unsaturated; G hidden near-bound fraction50.71%
at production100. Supervised-only diagnostic COPY at300 still has G/phi
RMSE8.743/3.417 and TV.2222 on64 fixed training states. No production fix,
new frozen decoder or gate revision. See mechanics_diagnostics/report.md.

10 December2026 — Distillation pilot remains stopped at its designated update100
(three-product displacement0.687785). Four requested CPU diagnostics COMPLETE;
no new training or objective change. Fixed-state errors remain nearly flat;
three-product posterior gradients often dominate supervised gradients.
All G support is reachable;50 accepted refit pairs yield stable basket policies
(max TV8.51e-11) despite some tied potential-coordinate variation. Full report:
results/p4/projection_distillation/stop_diagnostics/report.md. No decoder freeze.

Posterior-only step325 fixed40-world probes measured; see results/p4/posterior_kl_second_runout/probe_reports/step_000325.report.json. Same baseline200; no final gate claim.

Posterior-only step300 fixed40-world probes measured; see results/p4/posterior_kl_second_runout/probe_reports/step_000300.report.json. Same baseline200; no final gate claim.

Posterior-only step275 fixed40-world probes measured; see results/p4/posterior_kl_second_runout/probe_reports/step_000275.report.json. Same baseline200; no final gate claim.

Posterior-only step400 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000400.report.json. Same baseline200; no final gate claim.

Posterior-only step250 fixed40-world probes measured; see results/p4/posterior_kl_second_runout/probe_reports/step_000250.report.json. Same baseline200; no final gate claim.

Posterior-only step375 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000375.report.json. Same baseline200; no final gate claim.

Posterior-only step225 fixed40-world probes measured; see results/p4/posterior_kl_second_runout/probe_reports/step_000225.report.json. Same baseline200; no final gate claim.

Posterior-only step350 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000350.report.json. Same baseline200; no final gate claim.

Posterior-only step325 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000325.report.json. Same baseline200; no final gate claim.

Posterior-only step300 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000300.report.json. Same baseline200; no final gate claim.

Posterior-only step275 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000275.report.json. Same baseline200; no final gate claim.

Posterior-only step250 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000250.report.json. Same baseline200; no final gate claim.

Posterior-only step225 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000225.report.json. Same baseline200; no final gate claim.

Full156/fresh-Adam CPU recheck PASS (100.28s,peak1281MB), optimizer state entries at start0, pushed code-backup58276a7. GPU preflight plus40-world baseline underway; no training updates yet. Full cache >=64worlds/size; RAM guard pauses only cache below2GiB.

Old run STOPPED at completed update383; durable latest375 and350 archived/load-verified with Adam/RNG. No selection400. New run: actor200 with FRESH Adam (optimizer reset at warm start),100% full156, >=64worlds/size before start; fixed seen156 and heldout156 probes every25updates or60minutes. CPU recheck and GPU preflight pending. Phase5: score real histories only in validated156-week spans with the same uniform stock prior, or first pass recovery at actual history length (Iowa~260,ORII~104). No unvalidated longer-history scoring.


Owner10December objective revision: current run must finish selection400 then stop (external verified-PID watcher active). New terminal joint-posterior-KL-only trainer starts original200; >=50% full156 within each basket size, same uniform stock/parameter prior as inference on full histories; remaining52 stationary windows explicitly distinct. Finalized CPU PASS (analytic gradient error5.56e-17, unchanged policy gradient0, peak1321MB). All32 fixed baseline probes complete; full156 K RMS displacement2products0.211454,3products0.417593. Every25updates probes32 fixed worlds; stop300 if either full156 displacement fails to improve vs200. Source/config guards, float64 likelihood, highestFP32, noAMP, chunk32, actual32policy worlds/8matched, selection32x8, saved sequential, final worlds untouched. GPU preflight/new training QUEUED, NOT STARTED: see results/p4/posterior_kl_history/continuation.json. CPU full156 cache builder resumes completed targets and grows pool128/size. See docs/phase4_posterior_revision.md. Separate second-runout+phi candidate CPU algebra tests PASS, including trained-phi warm-start identity and pack marginalization at matched evaluation shape; FP32 re-batching log-prob difference up to4.10e-6 separately recorded, so this is not selected-checkpoint precision certification. Architecture not connected to objective run; no architecture training before objective feedback. GitHub push remains deferred.


Revised run authorized and started from200; original400 stopped/preserved. Dynamic growing cache, two three-product history worlds per history update with averaged2x weight; same selection32, cadence200. CPU/GPU preflights pass; sampled discounted-trip K penalty every25 updates is explicitly new. New checkpoints are tensor/primitive-only with Adam/RNG and archive every25. See ACTIVE_BUILD for pipeline/report details. Canary evaluation only: K0 history LL agreement max6.77e-8; exact broad positive-K plateau rejects0 while neural200 peaks0 in all8. Marginal primitive coverage present in71-world cache; exact joint configuration absent. At trueK4 and common exact-filtered stock beliefs, [2,2,0] probability13.84% exact vs4.57% neural; [2,2,2]1.58% vs8.11%. No training change based on canary; first revised selection pending.

Current authorized sequence: keep original baseline running through400; build128-world history cache on CPU in parallel; evaluate two-product training fit at400; compare selection200/400 before restarting from the best baseline. No new full revised training yet. Three-product seen-world fit at200 has53.57% added K MSE (neuralRMSE1.02023 vs exact0.82327) despite90.625% coverage. Window target/filter/gradient checks pass CPU andGPU, with scalar/batched policy discrepancy<=2.31e-11 and independent-forward LL discrepancy<=1.82e-12. A single test-fixture update reduces window loss0.0084108->0.0062802; this is not recovery evidence. CPU cache builder now supports --device cpu without occupying the baseline GPU. New trainer prepares two history worlds per three-product history update averaged at aggregate weight2x; CPU preflight must match current sources. Source and output separation preserve the unchanged baseline.

Step200 selection completed: 32 worlds x eight histories. Fidelity score 0.0980763 -> 0.0974189; selected best200. K RMSE J2 1.09548 -> 0.98065 (exact0.83637); J3 1.38094 -> 1.36972 (exact0.74082). Added K MSE37.48% /241.85%; nominal90 K coverage78.91% /79.69%. Neither primary stratum passes. Training continues with fresh block2 targets; final worlds unused. Original selected checkpoint archived at checkpoints/step_000200.pt. Its NumPy scalar selection metadata requires a narrow safe-load allowlist. A separate resume_step_000200.pt converts metadata scalars only and passes default weights_only loading; weights/optimizer tensors/RNG verified identical. Do not use the original archive with the unmodified default resume loader. See accompanying JSON verification. This does not modify the running training source.

Training is underway: observed optimizer step28 following complete32-world baseline. A separate immutable step25 checkpoint is saved under results/p4/extended_runout_history/checkpoints/ and verified loadable on CPU with optimizer/RNG/source state; see its JSON digest. This verifies resumability contents, not downstream accuracy. Selection at200 and untouched-world recovery remain pending.

9 December: all 32 baseline selection worlds x eight histories completed and step-zero latest/best checkpoints saved. First fresh training-block exact targets are generating. A finite-log-belief underflow correction passed CPU/GPU replay and precision checks; see docs/phase4_speed_precision.md. No trained recovery gate is implied by baseline completion. Periodic optimizer checkpoints are configured every 25 updates. Push retry failed for missing GitHub credentials.

Verified-speedup restart: CPU/GPU precision checks passed on complete joint likelihood curves, posterior means, inventory beliefs and unchanged interval/peak decisions. See [precision evidence](docs/phase4_speed_precision.md). Current runout-only GPU workflow uses chunk32, highest FP32 matmul precision and float64 history scoring; selection is 32 worlds x eight histories. Sequential weights remain unchanged for final comparison. The stopped run had no optimizer checkpoint, so the same preserved warm start and completed cohort caches are reused. Final recovery, Sequence V1 and trained-checkpoint precision verification remain pending; no freeze.

Latest completed results: [history/extension report](docs/phase4_history_results.md). The controlled 20-update fresh-world pilot yields no primary recovery pass; sequential retained its initial checkpoint. Product-runout phi passes full-menu probability contracts and substantially improves representational capacity on the original eight training fixtures. CPU/GPU fit preflights pass, but its full neural fit remains pending. Discounted-trip response and canonical K/sigma input checks pass as separate components, not an integrated accuracy result. No final worlds used or decoder frozen.

Current controlled fresh-world history pilot is running for both actors with equal budgets; source and progress under `results/p4/history_stream_v1`. Actual 32-world/32-state updates passed CPU and CUDA correctness/resource checks, including 25% explicitly matched-pair worlds and 70/30 exact-stationary/uniform policy weighting. CPU is faster on this measured workload and is used for the bounded pilot. Downstream selection worlds are separate from training; final calibration remains pending. See [history build](docs/phase4_history_training.md). No new decoder is frozen.

Both history-objective CPU learning fixtures (2/3 products) completed equal 20-step budgets per actor. Three-product RMS K displacement improved for both; added MSE remains above the primary budget. An exact starting-stock-path likelihood reduction also passed score/belief/gradient equivalence checks, with max score/gradient error <=1.43e-14. These are implementation/learning milestones, not a scalable decoder freeze. Broad history-training and controlled recovery are still pending.

Objective-only learning milestone: both unchanged warm-start actors reduced held-out history/posterior and filtered-stock errors on the two-product CPU fixture after equal 20-update budgets. K displacement shrank to +0.023 (runout) / +0.047 (sequential) versus exact. Evidence and limits: [history training](docs/phase4_history_training.md). This is one training-world learning experiment, not the primary recovery gate or a new freeze.

History-training continuation: both actors retained. Shared differentiable 156-week history filter/objective CPU checks PASS; see [implementation state](docs/phase4_history_training.md). Actor training with this objective and recovery comparison remain pending; no decoder freeze or new training-result pass is claimed.

Latest, 9 December 2026: CUDA-resumed sequential training completed all 4000 updates; 16/16 recovery worlds (1024 histories) and 32/32 independent probability/sequence worlds completed. Read [completed evaluation](docs/phase4_sequential_evaluation_results.md). Neural conditional trip-cost RMSE is 1.20625 / 1.76399 (2/3 products), against exact 0.84506 / 1.07691; interval coverage is 74.8% / 55.7%. The downstream budgets are unmet. Independent mean action TV is 0.08200 / 0.16112. The owner requested reporting these completed results before new steps; no new training started or scalable freeze was declared. Older status paragraphs below are historical.

Latest accuracy-calibration update: the owner requested replacing unsupported fixed TV tolerances with downstream error requirements. A completed 16-world conditional recovery pilot finds material trip-cost inference errors, so relaxing TV alone is insufficient. Read [downstream report](docs/phase4_downstream_accuracy.md) and [working requirements](results/p4/downstream_calibration/accuracy_requirements.json). This pilot is not full encoder V2. Historical limited-hybrid success and unsuccessful actor fits below remain preserved; no new scalable freeze occurred.

Update 9 December: scalable Phase 4 remains open. The energy experiment is archived after 20,000 updates; no training is active. The proposed earliest-runout coupling and its second-runout extension were checked analytically/numerically on the eight fixed training worlds. The first cannot satisfy the required eight-world gate; the second narrowly misses one fixture even with unrestricted per-state functions. See [feedback assessment](docs/phase4_runout_feedback_assessment.md) and [capacity evidence](results/p4/runout_feedback_check/capacity_cpu.json). Preserve the historical limited hybrid status below; it does not establish a passing raw scalable actor.

Saved 8 December 2026. The [manifest](results/p4/run_manifest.json) is **PASS_VALIDATED_DOMAIN**, and the [frozen decoder](results/p4/frozen_decoder.json) is **FROZEN_VALIDATED_DOMAIN**. This status applies to the hybrid decoder on single products and small baskets. The raw scalable actor still fails V1, so scalable full-market basket inference is an unresolved part of the intended decoder.

The exact soft reference, supervised single-product network, shared-trip maximum-entropy RL actor, differentiable policy refinements, sequence simulator, frozen API and results gallery are built. No real orders trained them. Raw data and prior frozen market schedules are unchanged. The owner authorized GPU use and the isolated PyTorch installation after CPU dry runs.

Open the [gallery](results/p4/index.html), [report](docs/phase4_report.md), [methods](docs/phase4_methods.md), [probability evidence](results/p4/basket_v1.json), [sequence evidence](results/p4/sequence_v1.json), and [claims register](results/p4/claims_register.csv).

Eighteen CPU checks pass: seven exact inventory tests, four single-product tensor/gradient tests and seven basket/sequence tests. The exact economic cases reproduce square-root order-size scaling, weekly fast-product ordering, discounted-tier piles and shared-cost bundling. The frozen API verifies code/weight hashes, retains finite continuous-stock and economic-input gradients, and freezes neural parameters.

The single-product model trains on 4,096 exact synthetic settings and uses 512 separate validation settings. Three differentiable policy-evaluation layers are selected on validation; the 512-setting untouched test has mean action TV 0.01252 and setting p95 0.08103. Every menu class passes 0.03/0.10 tolerances. The raw network's mean TV is 0.10998 and does not pass.

The shared-trip actor trains on 512 synthetic worlds using its own simulator's maximum-entropy planning replay, without independent joint-oracle training labels. It charges K once, retains per-product line costs and pack compositions, and uses economic joint action entropy. Normalizing each latent plan prevents arbitrary score offsets from changing mixture weights. Original online training and the failed fixed-depth replay test are preserved in `results/p4/revisions`.

Joint small-basket refinements stop when maximum per-state policy TV change is at most 1e-7; failure to converge within 100 iterations raises an error. On 32 new two-product and 32 new three-product worlds, mean TV versus the independent NumPy reference is 3.96e-8 and 8.93e-8. Exact tests cover capacity 2–4, not arbitrary storage dimensions. The raw actor's corresponding mean errors remain 0.13882 and 0.20152. Do not cite refined errors as evidence that the neural actor generalizes to large baskets.

Sequence V1 uses 512 paths per setting for 156 weeks, discards 52 burn-in weeks and compares common-random-number purchase histories. The single-product mean joint-pattern/gap/quantity TV errors are 0.000068/0.000344/0.000113; the refined small-basket simulations match under those random draws. Identity and deliberately wrong-policy controls pass. This is finite simulation evidence, not proof of exact equality for every possible history.

The final validation/freeze run took about 44 seconds; sequence validation took about 30 seconds. Basket training used about 627 MB peak GPU tensor memory, with representative probes recorded. The final 6,000-update replay fit took about 323 seconds, excluding simulated planning replay and validation. The unexplained earlier Phase 3 wall-clock gap is not counted as active CPU training time.

Reproduce the saved build from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase4.py --resume
```

`--stage reference` runs CPU tests/theory only; `--stage finalize --resume` repeats sequence validation and freezing using saved weights. These commands require the project-isolated `.deps-phase4` environment, which `phase4_runtime.py` loads automatically under the available CPython3.13 interpreter.

The public API is `scripts/phase4_decoder.py`. Preserve its range/accuracy flags. `single_tensor` is differentiable; `basket_grid` provides the validated small-basket hybrid; `scalable_distribution` returns the raw actor with an explicit failed-accuracy flag. Inference must not silently clamp parameters into the training range or substitute the raw actor for the validated hybrid. The core whole-trip architecture has not been replaced by conditioning on observed trip weeks. Phase 5 and real-data inference have not started.

## Current head4 final result —13December2026

Head4 policy-only30k run and337world final evaluation COMPLETE. FreshJ3occupancyTV0.05108495,maxworld0.16647950: fixed0.02/0.05generalisationcriteria NOTMET. FreshJ2occupancy0.03099148 vsstep4000.05358985; no-regressionguardPASS. Final30000remainssole result; no retrospectivecheckpointchoice orscalablefreeze. See docs/phase4_head4_final_results.md. Preflight/scale diagnostics are authorized; no productionfine-tune. Older refined-decoder results below/above do not establish a head4neural recovery pass.
