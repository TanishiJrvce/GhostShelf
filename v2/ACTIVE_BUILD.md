# Current continuation

10 December2026 — Nine-case isolated overfit sweep COMPLETE,2000 steps each.
Best final mean network/free TV0.065566(policy KL; LR3e-3); no case below0.05
or near1e-3. All3e-3 cases exceed0.05, matching the owner's third pattern
under this64-state/2000-step setup. Squared/Huber are not rescued by higher
LR; policy KL improves choices but still misses the free-fit scale.
Achieved free/exact reference on the SAME64 states0.002134. All45 requested snapshots,
plain/exact-weighted G/phi RMSE and G saturation shares are preserved.
Actual summed successful run time13.08min; first timed case49.49s, projection
reported before continuation15.93–19.91min. One Windows metadata replacement
error resumed policy-KL1e-3 from saved1000 with optimizer state unchanged.
Only diagnostic metadata retry was added; numerical/production code unchanged.
No candidate promoted, no production fix adopted. Full report:
results/p4/projection_distillation/overfit_sweep/report.md.

10 December2026 — Owner-authorized nine-case OVERFIT SWEEP on isolated update0
copies is running; production remains stopped/unchanged. Same64 fixed states,
LR1e-4/1e-3/3e-3 crossed with squared G/phi, Huber10 residual loss, exact-policy
KL only;2000 steps each, no other losses or clipping. Report0/250/500/1000/2000.
CPU/GPU full-batch checks PASS(all objective gradient differences<4.57e-7).
First full squared-loss LR1e-3 run took49.49s; total15.93–19.91min projection
was reported BEFORE starting the remaining eight. First final TV.154302;
Huber LR1e-3 final TV.145601. All cases preserve their own saved copies.
Earlier8.322e-6 capacity result was a free IPF projection(up to100 cycles),
not Adam/neural fitting. See docs/phase4_overfit_sweep.md. No fix adopted.

10 December2026 — Owner's four mechanical checks COMPLETE; no fix adopted.
All29 parameters are trainable/in Adam at LR1e-4 throughout; no scheduler.
Grouped gradients reach phi; phi head changed1.827% from0 to100. Direct oracle
insertion into the trainer's original decoder/loss passes(max injected/free
TV1.28e-14; max supervised loss2.89e-31). Phi hidden tanh saturation is absent
on990 training states; G |tanh|>=.99 share47.19% at0 and50.71% at100.
The separately authorized supervised-only64-state COPY completed300 CPU
steps: G RMSE12.702→8.743; phi3.467→3.417; network/free TV.2564→.2222.
It does not fit easily without posterior loss, so imbalance alone is not
established as the fix. No copy is promoted; original runs/pilot remain stopped.
Full report: results/p4/projection_distillation/mechanics_diagnostics/report.md.

10 December2026 — All four owner-requested CPU stop diagnostics are complete:
fixed-state G/phi at0/25/50/75/100; reachable/exact-probability-weighted G error;
50 two-initialization refits; and basket TV. All100 component gradient norms
are reconstructed from saved Adam moments plus CPU policy/supervision replay,
validated against direct full-history replay. Three-product median norms:
policy+pair0.916, weighted supervision1.865, posterior30.557;33/48 updates clipped.
All stored G entries are reachable. Both refits accepted on50/50 states;
tied G/phi RMS differences0.1591/0.1572 sigma but maximum policy TV8.51e-11.
Fixed-state network errors/TV barely moved. No training, objective change,
selection or fix was started. See projection_distillation/stop_diagnostics/report.md.
The small update50 normalization-check residual is exposed; production
probabilities are unchanged, with diagnostic-TV correction bounded by5.3e-8.

10 December2026 — Distillation final update100 COMPLETE and STOPPED per locked
rule. Three-product pooled K RMS displacement0.687784673 vs original400
0.702875254 (2.147% reduction); above0.50, so NO32-world selection or extension.
Two-product mean-world RMS0.481113472 vs0.505242998 passes no-regression.
Canary neural meanK1.6497e-8 vs exact2.302665390: not literally zero, but still
collapsed near zero; no recovery claim. Mean signed eight-world bias+0.208753.
Training/held-out G/phi errors remain substantial; tied phi errors are larger,
but errors are not limited to ties. All101 pilot checkpoints and all13 world
recovery results are durable. No previous GPU job resumed; no new run started.
See results/p4/projection_distillation/pilot_result_report.md and summary JSON.
Phase4 remains incomplete; this measured pilot does not authorize freezing.

10 December2026,12:29:43 IST — New distillation pilot launched (PID33900),
exclusively on GPU. Verified CPU Adam step and checkpoint roundtrip PASS.
Initial pilot checkpoint0 is saved; preparing fresh policy block4 before
the first update. Target100; no intermediate held-out network evaluation.
Entry point and artifacts are isolated under projection_distillation.

10 December2026 — Projection-distillation preflights PASS: one global supervised
weight0.012883068269834128; identical1/32 state coefficients for tied and untied
current stocks. Only the existing target-quality mask excludes supervised fits;
policy/posterior data remain intact. CPU gradient dry run93.999s; GPU gradient
updates10.551s(J2) /48.147s(J3); allocated GPU peak273MiB. Supervised CPU/GPU
loss difference4.16132e-6 and relative gradient difference1.64778e-7. These
are preflight checks, not a recovery pass. See projection_distillation files.

Owner-locked pilot protocol: final update100 is THE designated checkpoint;
no intermediate evaluation of the eight held-out worlds or canary for choosing
weights. Train100 updates from original400 with fresh Adam; save weights,
optimizer and RNG after every update. Report gauge-fixed sigma-unit G/phi
errors for training/held-out crossed with current-stock tied/untied strata.
Fixed reporting sample is separate from training weighting. At final100,
also compare the same four two-product held-out worlds with original400
mean-world K RMS0.505242997664712; above the owner ceiling0.56 fails the
two-product no-regression check. The original d thresholds and canary rule
remain unchanged. A result0.25<d<=0.50 authorizes extending FROM update100's
saved Adam/RNG state only after reporting the extra updates/time. Keep the
update100 result intact; no extension budget chosen yet. Entry point:
scripts/train_phase4_distillation.py. Neither previous GPU job may resume.

10 December2026,10:07:31 IST — Owner locked distillation decision rule BEFORE training/evaluation: d<=0.25 triggers32-world selection;0.25<d<=0.50 also triggers selection but is partial improvement/not expected to pass;d>0.50 prohibits selection and requires per-world displacement plus training-vs-held-out supervised error. Every outcome reports canary1740946(8histories; exact mean2.302665; literal zero estimate fails), signed8-world bias and sigma-unit G/phi errors. Do not revise after results. See docs/phase4_projection_distillation.md and results/p4/projection_distillation/evaluation_decision_rule.json. Original scientific gate unchanged.

10 December2026 — OWNER SUPERSEDING GPU PRIORITY: do not resume either previous GPU training run. Original400 is complete; second trainer stopped at reported342, retaining all saved states and the designated300 comparator. Preserve original checkpoint400 and second checkpoint300. Distillation pilot alone may use GPU, after CPU dry run. Canary free-projection recovery remains CPU-only. The older emergency resume instructions for previous GPU training are superseded. See results/p4/posterior_kl_second_runout/owner_distillation_stop.json.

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

2026-12-10 04:41 IST — Second GPU preflight paused by its resource guard before completion: free system RAM crossed the2GiB floor; only the second child was terminated. Current run remains active at step300 probe (34/40 worlds at04:41). The recorded3.683GiB free RAM is measured AFTER second-process termination, not the triggering low-water value. GPU free memory at the guard sample was4905MiB, so this was system RAM pressure. No complete timing/precision/baseline-reuse result exists; second training has not started. Keep second paused to prioritize current run. CPU warm identity and CPU source checks remain PASS. No training, objective, gate or hyperparameter changes.

2026-12-10 04:38 IST — Owner-approved second-run baseline shortcut: CPU warm-function identity PASS (max log-probability difference 1.4210854715202004e-14). Second preflight alone restarted to check one original156 and one heldout156 world per basket size against the immutable current-run checkpoint200 baseline. Reuse all40 saved baseline rows only if every recorded metric matches (atol1e-7, rtol1e-6); otherwise compute the full baseline and record/report the discrepancy. Record source SHA256 and checks in baseline_reuse.json and preflight/train manifests. Future probes still evaluate all40 worlds; their ETA uses a labelled conservative full-probe estimate, not the four-world check time. CPU source-hash recheck PASS; reuse/fallback CPU fixture PASS. Current run untouched; no objective, gate, data-mix or hyperparameter change.

2026-12-09T22:32:25.575175+00:00 — Pre300 stopping amendment: Held-out is the decision-relevant signal; the seen probe (8 worlds x 4 histories) is small. Stopping rule only; no evaluation or gate is affected. Resume saved275 with optimizer/RNG; updates since275 must replay.

Posterior-only step275 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000275.report.json. Same baseline200; no final gate claim.

Posterior-only step250 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000250.report.json. Same baseline200; no final gate claim.

Posterior-only step225 fixed40-world probes measured; see results/p4/posterior_kl_history/probe_reports/step_000225.report.json. Same baseline200; no final gate claim.

Full156/fresh-Adam CPU recheck PASS (100.28s,peak1281MB), optimizer state entries at start0, pushed code-backup58276a7. GPU preflight plus40-world baseline underway; no training updates yet. Full cache >=64worlds/size; RAM guard pauses only cache below2GiB.

Old run STOPPED at completed update383; durable latest375 and350 archived/load-verified with Adam/RNG. No selection400. New run: actor200 with FRESH Adam (optimizer reset at warm start),100% full156, >=64worlds/size before start; fixed seen156 and heldout156 probes every25updates or60minutes. CPU recheck and GPU preflight pending. Phase5: score real histories only in validated156-week spans with the same uniform stock prior, or first pass recovery at actual history length (Iowa~260,ORII~104). No unvalidated longer-history scoring.


Owner10December objective revision: current run must finish selection400 then stop (external verified-PID watcher active). New terminal joint-posterior-KL-only trainer starts original200; >=50% full156 within each basket size, same uniform stock/parameter prior as inference on full histories; remaining52 stationary windows explicitly distinct. Finalized CPU PASS (analytic gradient error5.56e-17, unchanged policy gradient0, peak1321MB). All32 fixed baseline probes complete; full156 K RMS displacement2products0.211454,3products0.417593. Every25updates probes32 fixed worlds; stop300 if either full156 displacement fails to improve vs200. Source/config guards, float64 likelihood, highestFP32, noAMP, chunk32, actual32policy worlds/8matched, selection32x8, saved sequential, final worlds untouched. GPU preflight/new training QUEUED, NOT STARTED: see results/p4/posterior_kl_history/continuation.json. CPU full156 cache builder resumes completed targets and grows pool128/size. See docs/phase4_posterior_revision.md. Separate second-runout+phi candidate CPU algebra tests PASS, including trained-phi warm-start identity and pack marginalization at matched evaluation shape; FP32 re-batching log-prob difference up to4.10e-6 separately recorded, so this is not selected-checkpoint precision certification. Architecture not connected to objective run; no architecture training before objective feedback. GitHub push remains deferred.


A3 fixed seen-world diagnostics COMPLETE at200/275/325 (48 evaluations). Revised52 loss -5.2% but K displacement +14.2%; original156 loss/displacement both worsen ~14%. Summary aggregation repaired from saved rows after live checkpoint moved; no reruns. See results/priority_diagnostics/DIAGNOSTIC_REPORT.md. GPU unchanged, last observed357; no selection400 yet. Fixed CPU probe350 complete. Report before any training changes.

Priority diagnostics A/B underway; GPU unchanged. Latest observed343. A2 fixed CPU probes at200/275/325 complete: separate G/phi/shared gradients measured; no vanishing-history conclusion on sampled3product probes; direction conflict varies. These are not historical production gradients. External phase4_cpu_probe_logger.py begins at350 and each saved25-update checkpoint, preserving probes separately from deduplicated production telemetry. Original per-basket policy/pair logs cannot be reconstructed; A1 plots label pooling. A3 fixed8 original156 and8 revised52 seen-world trends still computing. A4 acrossall16 selection worlds:79.38% TV in identity-set changes but only4.07% in strict unique-to-unique switches; ties dominate; not causal proof. B prior-matched100 stores: Kcoverage99%, mean actual discrete interval posterior mass98.95%, randomized-PIT central90 fraction92%; no interval/gate changed. Fine-grid four-world test complete. Results under results/priority_diagnostics. C/D queued after A/B report. Owner correction: Amazon STATIC pack-choice only with income/household size interactions; no household inventory decoder. Austin model-free notch bunching only; no PO-total inventory model. No further GPU training changes authorized by these diagnostics.

Trip-clock composite designed and CPU-tested per owner. Same12saved worlds x32histories: KRMSE0.84065 vs exact0.67158; addedMSE56.69%, coverage84.11%, so both admission gates fail. K0LL/policy controls pass3.83e-10/1.29e-11; exact solution of surrogate is not equivalence to joint basket. Equalclock states can yield different reset clocks after the same order; documented closure loses information. Per owner fallback: no more composite proxy variants and no real-dataK inference with these; wait for frozen neural runout while independent Phase5 tasks proceed. Read docs/phase5_trip_clock_design.md and composite_validation/clock_pilot/summary.json. GPU unchanged, last observed326. Final calibration worlds untouched.

Composite conditional follow-up: same12worlds/384histories, logP(focal,rest)-logP(rest), hidden focal/rest stocks integrated. K0identity error2.65e-9. AtpositiveK, conditionalRMSE0.84843 vs exact0.67158; addedMSE59.60%, rawcoverage96.35%. Tested block-bootstrap intervals fail coverage. Rawsum-proxy priorpilot addedMSE36.72%/coverage74.22%. Neither prototype qualifies for Iowa; do not pick the conditional method solely for better coverage or widen intervals to claim success. Results in composite_validation/{pilot,conditional}. Market prerequisite tasks queued. GPU untouched, last observed309; wait for revised selection400 under prior decision plan.

New owner request: evaluate focal-plus-composite exact inference before real-data use. CPU pilot COMPLETE, not passed for inference:12three-product worlds x32histories, common units/primitives/flat menus, nuisance/consumption known. ExactK RMSE0.67158 vs sum-rest proxy0.78526; addedMSE36.72%; coverage99.74% exact vs74.22% raw composite. Conditional-score block bootstrap13/26 gives51.82%/52.08% coverage, not validated. Correct prior push-forward and action multiplicities retained; sum-stock aliasing loses distinct stockouts/capacity constraints. Do not apply this proxy to Iowa or equate its failure with impossibility of every composite method. Read docs/phase5_composite_pilot.md. Market stock-grid/prior and posted-calendar tasks queued in results/p5/market_configuration_queue.json. GPU unchanged, last observed302; continue agreed selection plan.

Phase5 CPU benchmark complete:100 two-product stores x156 weeks at beta0.999; both consumptions/sharedK unknown, other primitives known. KRMSE0.75787->0.70941 with hierarchy; Kcoverage100% both; mean interval width2.245->2.215(1.34% narrower), not proof of nominal90 calibration. Full hyperparameter mixing checked against brute-force enumeration4.45e-16. Both consumptions recover on deterministic finite grid; not full encoderV2. Histories/full menus saved for later neural comparisons. CPU50.53sec/145.9MiB. Earlier beta0.98 results preserved. Iowa adapter dry run:204/204 rows,3stores,96/44/50 products, full frozen menus attached and source hashes verified. Real posteriors NOT ready: capacity/grid/priors and price calendar unfinished; scalable frozen backend unavailable. See docs/phase5_population_recovery.md. GPU run unchanged; last observed292. Git pushing remains deferred.

Phase5 thin slice built on CPU: adapter->complete synthetic frozen-schema menus->exact decoder->joint inference of both consumption rates and sharedK. Actual frozen Phase2 menu hash/full-array loader checkPASS separately. One156-week fixture mean consumptions0.5/0.5; Kmean2.60578 true1.5 interval[1,4]. Pipeline demonstration only, not populationV2 or real-market inference. Core0.184sec/peak37.4MiB; no GPU changes. Review caught/fixed a reused two-dimensional posterior interval loop after widening to three unknowns; independent Phase5 marginal summaries now check all dimensions. Neural backend is interface scaffolding requiring a genuine frozen artifact and is unvalidated. Full real menu/time-process integration, pooling and amortised encoder remain pending. Read docs/phase5_thin_slice.md and results/p5/posterior_dimension_failure.json before widening.

10 December Phase5 CPU work started: phase5_history_adapter.py implements the initial buyer-history observation contract; fixturePASS in results/p5/adapter_cpu_dry.json. It accounts for all rows, preserves returns separately, retains source quantity units and purchase-event dates, and never substitutes paid for missing posted prices. This is a foundation only: frozen-menu joining and explicit capacity/stock-grid configuration remain pending; inference_ready=false. Encoder implementation/training, pooled inference and Phase5 recovery have NOT been completed. Frozen data schemas inspected read-only in local Downloads checkout because worktree Parquet files are LFS pointers. GPU revised run resumed from275 after no live process was found; last old progress287 implies12 updates replayed. Temporary awake helper runs until revised selection400.

First revised-selection owner request: leave training/reparameterization unchanged. Compare three-product canary signed/absolute bias and per-world min/max with original200 (-2.302665 canary/min; +1.083165 max). If canary does not move, perform evaluation-only composition-error analysis across all16 three-product selection worlds, stratifying actions by whether earliest-runout identity changes. Handle ties explicitly; separately report changes in minimum cover without identity change because G depends on the minimum's value. See results/p4/runout_history_v2/first_selection_checks.json. No extra evaluation before the revised selection is ready.

Evaluation-only scale diagnostic from saved200: among all16 three-product worlds, K/sigma correlation with absolute signed K bias is Pearson0.314/Spearman0.567. Removing5 exact-by-construction K0 worlds leaves11 positive-K worlds: Pearson0.0415/Spearman-0.209 for absolute bias and Pearson-0.0105/Spearman-0.0727 for RMS displacement. No robust positive scale association. Do not reparameterize or change the current run based on this; wait for first revised selection. Full rows and leave-canary-out analysis in results/p4/runout_history_v2/bias_scale_diagnostic. Git pushing is deferred at owner's request.

Owner superseded the revised-training hold: original stopped at400; runout_history_v2 started from verified200 with model/Adam/RNG restored. CPU/GPU workload checks passed. Dynamic pool uses complete three-product caches as they arrive; two distinct history worlds averaged at aggregate weight2x. Two-product CPU caches queued after128 three-product worlds and will be discovered dynamically. Sampled matched-K discounted-trip monotonic penalty is new and runs every25 updates; it is not a global guarantee. Same32 selection worlds, cadence200, final worlds untouched. Reports compare to original200 and include up to16 deterministically selected seen worlds per basket size, with horizon/prior distinctions explicit. Checkpoints archived every25. Canary support/actions evaluations are evaluation-only: see runout_history_v2/canary/{pool_support,positive_K_actions,shape_report}.json and curves.png. No changes based on canary. Latest canary support snapshot71 worlds; K/sigma36.38 lies within trajectory-truth range0..58.46 and target range0..72.97; marginal capacities/usages/menu kinds covered but exact joint capacity/usage/menu pattern absent. Positive-K basket composition mismatch measured under exact filtered beliefs. Original400 archived and verified.

Owner instruction: HOLD revised training until explicitly resumed. Do not launch train_phase4_runout_history_v2.py training after cache completion or selection400. Original baseline GPU training and CPU cache build continue. Step400 checkpoint archiving and the requested CPU two-product training-fit evaluation remain authorized; neither starts revised training.

Latest owner steering: original extended_runout_history GPU baseline continues unchanged through selection400 (restored from verified step275; no superseding training has started). Three-product training-fit evaluation at200: exact K RMSE0.82327 vs neural1.02023; added MSE53.57%; coverage90.625% on eight seen worlds x4 histories. Generalization and fitting both need work; percentages on different cohorts do not identify a causal contribution of coverage. CPU history_windows_v2 cache build resumed to128 worlds x8 stationary histories, retaining six complete caches. Three correlated 52-week windows per history; same K grid. Full156-week selection remains16 worlds per basket size /32 total. New training entry train_phase4_runout_history_v2.py is PREPARED only: two three-product history worlds averaged per history update with2x aggregate history weight; existing two-product objective retained. Do not launch until baseline400 comparison and cache readiness, then initialize from the best saved baseline checkpoint. Two-product training-fit evaluation at400 is queued on CPU. See window_history/{cpu,cuda,cache_cpu,cache_probe,cache_build}.json and extended_runout_history/training_fit_200/summary.json. Original and new code/checkpoints remain separate.

Latest selection: step200 COMPLETE (32 worlds x8 histories); best checkpoint200. K added MSE37.48% /241.85% and coverage78.91% /79.69% for2/3 products: primary gates still fail. Full results results/p4/extended_runout_history/selection/step_000200.json. Training continues; no final worlds used. Verified resume archive checkpoints/resume_step_000200.pt fixes NumPy metadata scalar serialization only, preserving all weights/optimizer tensors/RNG; see PHASE4_CHECKPOINT.md for safe-resume detail.

Training-start milestone: baseline 32/32 completed and GPU optimizer updates are underway (observed step28). The step25 checkpoint was copied to results/p4/extended_runout_history/checkpoints/step_000025.pt and loaded on CPU: step25; 22 optimizer-state entries; RNG state and source hashes present. SHA256 049d044960c9bceb0aa47a6a16b4a3ff30b17bdf1c75aa90e0d61e4e9612b6e9. The ongoing run continues checkpointing every25 updates; first post-training selection is scheduled at200. Commit4195893 preserves the baseline/fix/recovery artifacts; GitHub push remains blocked by missing credentials.

9 December update: baseline selection COMPLETE at 32 worlds x eight histories; step-zero latest/best checkpoints saved. Exact targets for the first fresh training block are generating; optimizer progress must be read from progress.json, not inferred from a RUNNING manifest. The earlier selection-world-26 failure was probability underflow in auxiliary belief KL; grouped log-belief KL passes CPU/GPU analytic and actual-cohort checks without floors or changed likelihoods. Repeated speed-precision checks PASS. See docs/phase4_speed_precision.md. GitHub push was retried and failed for missing credentials; local commits preserve progress.

Newest authorized run: ONLY extended runout is actively trained; sequential is preserved unchanged for final comparison. The user stopped the first start, then authorized restart after precision verification. CPU/GPU joint-curve/posterior/belief checks PASS at matched chunk32: runout GPU max likelihood difference 1.10e-6 and mean-parameter difference 8.35e-8; intervals/peaks identical. Complete-history gradient relative difference 1.18e-6. See `docs/phase4_speed_precision.md`. GPU training workflow has restarted using preserved warm weights and cached selection cohorts, with 32 worlds x eight histories for selection; initial selection precedes optimizer updates. Entry `train_phase4_extended_runout.py`, outputs `results/p4/extended_runout_history`. Final worlds remain unused. Verify the selected checkpoint again before freeze. Prior status notes below are historical; no accuracy completion is claimed.

Latest numbers: the objective-only fresh-world pilot is COMPLETE (20 updates/actor, 1136.3 seconds). Runout selected step10 with only slight improvement; sequential kept its step0 warm start. Neither passes the primary recovery requirements on the separate small selection cohort. Read `docs/phase4_history_results.md` and `results/p4/history_stream_v1/selection_summary.json`; no final worlds were used. Per-product runout phi is now built, passes full-menu brute-force/independence/pack checks, and reduces free-potential capacity error dramatically on the eight training fixtures (worst feasible TV 0.000136). CPU/GPU neural-fit preflights pass, GPU reserved 948 MB; the full eight-world neural fit has not started. Discounted-trip response loss/gradient and a K/sigma sequential-input variant are built/tested separately but not integrated into the completed objective-only pilot. Both actors remain active, no freeze. GitHub authentication remains pending; commits are local.

Active objective-only controlled pilot: `train_phase4_history_stream.py --device cpu --blocks 2 --updates 10 --pairs 16 --history-groups 1 --paths 4`, outputs `results/p4/history_stream_v1`. Both actors use the same fresh data, states and update budgets, actual 32-world batches (8 paired), 70/30 stationary/uniform policy weighting, full joint history grids and downstream checkpoint selection on separate worlds. CPU and GPU update/resource checks passed; CPU chosen because the identical measured workload is faster (20.1 vs 42.1 seconds). See `docs/phase4_history_training.md`. No primary recovery pass, runout-product expansion, response-constraint pass or freeze is claimed. Initial selection compares the warm starts too. New generator price-kernel normalization and cache metadata issues were fixed at source with failure evidence preserved. Local commits continue; GitHub push is pending user reauthentication.

Both two- and three-product history-training CPU experiments are now COMPLETE (20 updates/actor, unchanged representations, independent validation histories within each fixture). Three-product K RMS displacement improved runout 0.1794 -> 0.1474, sequential 0.2443 -> 0.1291; neither is a broader recovery pass. The deterministic-starting-stock-path likelihood reduction matches the normalized filter's scores and gradients within 1.43e-14 on representative CPU fixtures. See `phase4_history_paths.py`, `docs/phase4_history_training.md` and `results/p4/history_training/cpu_three_product/paired_displacement.json`. Optimized fresh-world training/comparison remains to be built; no GPU training has started for this history objective.

History objective-only learning milestone: both unchanged warm-start actors completed equal 20-step CPU training on one two-product fixture with independent held-out histories. Mean K displacement versus exact fell runout +0.309 -> +0.023, sequential +0.296 -> +0.047; both policy and belief KL improved. See `docs/phase4_history_training.md` and `results/p4/history_training/cpu_evidence_weighted`. This is not fresh-world generalization, full recovery or a freeze. Three-product CPU counterpart is separate. Preserve the measured uniform-curve imbalance revision; do not silently discard it. Next broad work still requires fresh/matched worlds, exact occupancy policy weighting, downstream checkpoint selection, scientifically justified parameter-response checks and controlled untouched-world recovery. Both actors remain active.

Latest authorized work: both actors remain active; implement history-likelihood and filtered-stock supervision before considering set-based replacements. Shared differentiable filter/objective CPU checks PASS (2/3 products, 156 weeks; exact score error zero; gradient relative error 1.03e-9). This is not an actor recovery pass. Read `docs/phase4_history_training.md`. Preserve all prior checkpoints and primary downstream gates. Next: warm-start objective-only experiment with held-out training-world histories, then controlled both-actor comparison. Do not blame neural displacement on identification or substitute aggregation for full-basket accuracy.

Latest completed evaluation (9 December 2026): training resumed checkpoint 1000 and completed step 4000 without another CUDA error. All 16 recovery worlds / 1024 histories and all 32 independent probability/52-week sequence worlds completed. See `docs/phase4_sequential_evaluation_results.md` and `results/p4/sequential_evaluation_summary.json`. Independent mean TV is 0.08200 / 0.16112 (2/3 products); mean absolute annual trip error is 0.975 / 3.235. Conditional K RMSE is 1.20625 / 1.76399 versus exact 0.84506 / 1.07691; added MSE is 103.8% / 168.3%, and nominal-90% coverage is 74.8% / 55.7%. Both fail the existing provisional downstream budgets. No new training was started; the owner requested completing these evaluations and reporting before further steps. The selected candidate and latest checkpoint remain saved. Phase 4 is not newly frozen. This completed status supersedes the in-progress CUDA notes below.

Current worktree repair: `codex/phase4-likelihood-repair`. Read `docs/phase4_sequential_repair.md` and `docs/phase4_cuda_recovery.md`. The sequential actor fitted all eight fixed worlds (mean TV 0.01553, worst 0.02980); cached scoring is numerically identical to that fitted function. Full-menu compact descriptors are now synchronized with actual menus. The active fresh matched-world run is `train_phase4_matched_conditional.py`, outputs `results/p4/matched_conditional_corrected`. It failed with CUDA illegal-address error after step 1000, but the checkpoint is finite and load-verified. The complete next shard regenerated successfully under synchronous CUDA diagnostics. The exact run resumed with `CUDA_LAUNCH_BLOCKING=1` and reached step 1500 without recurrence. The original asynchronous fault has not been reproduced or conclusively attributed. `finish_phase4_recovery.py` is waiting to run immutable-checkpoint CPU/full recovery after genuinely COMPLETE training; it stops explicitly if training fails again. No Phase 4 accuracy completion or freeze is claimed. Historical status notes below refer to earlier experiments.

Latest owner instruction: calibrate accuracy against downstream scientific errors rather than treating 0.03/0.10 TV as inherently justified. The completed 16-world, 1,024-history pilot and real-purchase resolution study are in `results/p4/downstream_calibration`; read `docs/phase4_downstream_accuracy.md` and `accuracy_requirements.json`. Conditional joint recovery of product-1 usage and K holds other parameters known; it is not the full Phase 5 encoder. Neural K RMSE is 1.310/1.668 versus exact 0.845/1.077; nominal-90% coverage is 53.5%/37.9%. Coarse usage recovery is resolution-limited. Real weekly activity bootstrap variability near 0.10 is a different statistic and cannot certify basket action TV. Original TV targets remain diagnostics, not proven scientific necessities. Working downstream budgets are <=10% added estimation MSE (~4.9% added RMSE) and >=85% coverage of nominal-90% intervals; these are explicitly chosen provisional precision budgets. Economic quantities need the same calibration through full inference. Current actor does not satisfy the pilot budgets. No training is active or new decoder frozen. Preserve original checkpoints and historical gate results.

The owner authorized finishing Phase 4 and proceeding through Phases 5 and 6. Continue fixing unmet gates; do not stop the build at an unsuccessful experiment. CPU dry runs and measured resource checks precede substantial/GPU work. Preserve the agreed whole-trip model and truthful numerical gates.

The sigma-unit critic passed the shared eight-world CPU fit (worst TV 0.02714282). The sigma-unit actor also passed its shared eight-world CPU fit (worst TV 0.02884139). The broader actor replay has completed all 20,000 updates. Its best held-out mean TV is 0.08523689 for two products and 0.13791199 for three; it does not meet 0.03/0.10 V1 yet. Best/latest actor and critic states are preserved and load-verified in `results/p4/progress_backup/checkpoint_inventory.json`. These are saved research checkpoints, not a passing decoder freeze.

The energy-actor experiment completed 20,000 updates without passing. Its selected step 3,500 has mean TV 0.081914 / 0.135760. The owner requested retiring it; code snapshots and load-verified best/latest outputs are archived under `scripts/revisions/energy_actor_v1` and `results/p4/revisions/energy_actor_v1`. No training remains active. Keep the four-plan actor as a comparison. `results/p4/sigma_actor_global/error_decomposition.json` measures remaining trip and successor-value errors; this is diagnosis, not deployable oracle substitution.

The owner's proposed fresh-world/runout fixes were checked on CPU; read `docs/phase4_runout_feedback_assessment.md`. Exact capacity projection on the eight training fixtures proves earliest-only coupling cannot meet the all-eight-below-0.03 prerequisite: worst best-possible mean TV is 0.097658. Adding second-earliest runout helps but one three-product fixture still has minimum TV 0.031045. These are state-specific free-function capacity calculations, not neural training. Fresh-world streaming and separate selection/final sets are useful; use new final worlds because the existing 32-world sets have already been repeatedly inspected. Retain enough action-dependent information about the other inventories in the revised coupling and pass capacity/eight-world tests before broader training.

The broader sigma critic run is being preserved for revision; its best validation is earlier than its latest training checkpoint. The actor's successor-feature critic is an immutable copy at `results/p4/sigma_actor_global/feature_critic.pt`; it must not change under a trained actor. Actor replay uses the own simulator's maximum-entropy policy-improvement targets, not independent NumPy oracle labels. Data/replay caches have explicit source/code/feature-critic fingerprints.

`scripts/phase4_menu_economics.py` now compiles complete multi-break and variable-pack menus, preserves composition identities, and provides a differentiable independent DP. CPU tests pass for two-break schedules, three-pack choices, exact legacy agreement and finite economic-input gradients. Complete-menu decoder integration and its V1 tests remain. Do not truncate valid menus.

Current Phase 4 remaining work: correct broader raw actor accuracy, integrate/validate complete menu inputs, run untouched exact probability and sequence V1, then freeze the passing decoder. The original limited hybrid and all Phase 0–3 artifacts remain unchanged. The market ledgers do not numerically enter synthetic Phase 4 training. Read `docs/phase4_sigma_policy_test.md` and `docs/phase0_4_root_cause_audit.md` for prior evidence, not as claims that broad V1 has passed.

Phase 5 (inference/recovery/market fits) and Phase 6 (economics/designs/claims-register/write-up) are authorized but have not started training. Build them after the decoder gate. The owner has a submission deadline under twelve hours from the handoff request and asks to prioritize implementation, preserve progress and push to `TanishiJrvce/GhostShelf` after actor replay finishes. Do not overwrite the owner's unrelated edits.

2026-12-11 — Copy-only information/convergence study (owner-authorized; no production adoption). Earlier width tests widened G/phi heads only; shared trunk stayed width64. SiLU rejected. PartC CPU information audit complete: docs/phase4_information_audit.md and results/p4/projection_distillation/convergence_information/C. Fixed64 training states only; no32 selection worlds used. Six tanh-only copies passed CPU and GPU checks. B2b finished10000 cosine-decay updates: finalTV0.01812337175911417; bestTV0.01812334136660466 at9999. This meets the working64-state TV0.02 diagnostic, NOT the Phase4 recovery gate. First active runtime1331.5176s; remaining five projected11355.7564s, reported before launch in timing_projection.json.

The original timing command-session worker ended after logged2100; durable2000 restored with Adam/RNG/cosine, GPU replay KL/TV error0. Original log preserved. Remaining worker launched as hidden native Windows PID19940; sequence Bhead4,A1,A2,A3,A4,10000 updates each. KeepAwake SystemRequired/ExecutionRequired held for the worker lifetime; AC confirmed connected/battery100%. Checkpoints latest/best every500, reports1000/2000/5000/10000; bestTV tracked every update. Embeddings diagnostic-only. The original production posterior-KL400 and second-run300 remain stopped and unchanged.

Read docs/phase4_information_convergence_protocol.md and docs/phase4_information_convergence_results.md. Numerical entry: scripts/run_phase4_information_convergence.py; recovery helper scripts/resume_phase4_information_convergence.py; report script report_phase4_information_convergence.py. Results under results/p4/projection_distillation/convergence_information. Remaining stdout/stderr information_remaining.stdout.log / information_remaining.stderr.log. Do not start a duplicate worker or restart a completed copy. Complete all five, then run benchmark_phase4_wide_trunk.py for requested3/10/50-product forward timing and report before any production change.


## Owner scope revision — A1–A3 only

Recorded at 2026-12-11T02:30:39.983503+00:00. B2b and Bhead4 are COMPLETE. Final/best TV: B2b 0.01812337175911417 / 0.01812334136660466 (best step 9999); Bhead4 0.011399282439565004 / 0.011399282439565004 (best step 10000). Both meet the copy-only working TV target, not a downstream recovery gate.

The owner excludes A4 and its latency benchmark. Only A1 (embedding both heads), A2 (G only), A3 (phi only) continue; then report and wait for owner confirmation. A1 had already started under the earlier authorization. To remove the old automatic A4 queue without changing numerical source hashes, worker 19940 was stopped after its saved step-1000 checkpoint and logged progress 1100. A1 resumes from 1000 with all Adam/RNG/cosine state preserved; 100 unsaved updates are replayed, with original logs retained. CPU replay maximum KL error 6.41e-7, TV error 1.04e-8; GPU replay KL/TV errors both zero.

Restricted worker PID 29244 uses scripts/run_phase4_embedding_queue.py, with explicit SystemRequired/ExecutionRequired protection, no polling guard. Queue contains no A4. Estimated remaining active time reported before restricted launch: 75–80 minutes (manifest 77.36). Production weights and selection worlds remain untouched. The only action after A3 is reporting; no new experiment, benchmark or production change is authorized.


## Interrupted A1 queue recovered; generalisation remains queued

2026-12-11T03:00:57.124967+00:00: Worker 29244 was absent and GPU idle. A1 progress.json contained null bytes; the cause of process termination is not established. The latest readable A1 checkpoint is step 7500; weights, 30 Adam states, RNG and cosine position were retained. Infinite physical-range bounds are intentional buffers, not nonfinite trainable parameters; all trainable parameters and the CPU replay gradients passed finiteness checks. Damaged progress and previous resume metadata were preserved under .before_recovery_7500 names. The uninterrupted original and first-resume logs are retained.

A1 recorded TV: step1000 0.057181448746071936; step2000 0.0327040433156627; step5000 0.019456355710589544; saved best step7499 0.01401810288720008. A2/A3 had not started. The CPU check at 7500 passed; worker PID5400 resumes A1 then A2/A3 only, with explicit system/execution sleep protection. Estimated remaining time reported before launch: 60–65 minutes. Prior A1 elapsed metadata was corrupted, so final timing will state which segment was measured rather than invent a total. A4 remains excluded. After A1–A3: report curves versus 2b and stop for the owner.

Next requested generalisation test is recorded but NOT STARTED: copy-only 2b/head4; exact-policy KL only; all eligible states of the32 three-product training worlds plus existing two-product training worlds; production70/30 stationary-occupancy/uniform state sampling, minibatches, Adam1e-3 with cosine to1e-5. Before either configuration starts, report its measured time estimate. Fixed separate uniform and occupancy-weighted evaluation samples: three-product training, eight held-out seeds1550931–1550934/1551931–1551934, two-product training, two-product held-out. Report TV at25/50/75/100percent; establish step400 two-product baseline on exactly those samples. No selection worlds or canary. Success is held-out three-product occupancy-weightedTV<=0.02 and no worse two-product held-outTV than step400. Identify the smaller passing configuration, then wait for owner confirmation before any K recovery. No production change.


## Power-loss recovery at A1 step 8000

2026-12-11T05:07:09.070206+00:00: Owner confirmed laptop power loss. Worker5400 stopped; A1 progress JSON was unreadable. Latest checkpoint8000 and best7998 (TV0.013847755258295907) loaded successfully, including30 Adam states and RNG. Last valid log reached8200; about200 updates are replayed. CPU parameter/gradient checks passed before continuation. Recovery metadata is archived with unique timestamps, preserving earlier interrupted attempts. New restricted worker PID14256: resume A1, then A2/A3, then exit and wait. A4/generalisation/K recovery remain unstarted. Estimate roughly60–65min remaining, not a wall-clock guarantee. AC power was connected, battery50percent.


## A1–A3 COMPLETE — stopped for owner confirmation

2026-12-11T05:58:54.422652+00:00: A1 finalTV0.013576401059941503, best0.013576354893710134 at9998; A2 final/best0.016675646402595896 at10000; A3 final/best0.017843968566427552 at10000. All10,000 updates completed; queue status COMPLETE_WAITING_FOR_OWNER. GPU worker exited, GPU memory0MiB. Full curves and interpretation are in docs/phase4_information_convergence_results.md. All embeddings beat2b final0.01812337175911417, but head4 final0.011399282439565004 remains best. No A1<=0.005 result, so prescribed missing-information pattern is not established; fixed-state optimisation succeeds. A4 not run. Generalisation and K recovery NOT STARTED; wait for owner confirmation. Checkpoints remain local, no production change.


## Generalisation data preparation; actor training ON HOLD

2026-12-11T07:46:53.202057+00:00: Owner approved missing full-policy rebuild. Fixed pool152J2/145J3; fresh16+16; zero required seed overlap. CPU/GPU preflights PASS. Data-only worker31096 is running, no training launcher exists in that worker. No6-hour cap. Literal10000visits/state implies78,534,144 updates (~17461/21007 compute hours for2b/head4); owner must review estimates and approve training. See docs/phase4_generalisation_protocol.md. A1–A3 remain COMPLETE; A4 not run. No K recovery or selection.


## Owner replacement: head4 only,30000 updates; scheduled data recovery

2026-12-11T08:00:11.386715+00:00: Previous generalisation prompt entirely superseded; no visits-per-state repetition or2b run. Record head4_30000_plan.json and docs/phase4_generalisation_protocol.md. Current data worker31096 must finish unchanged. All32 fresh grids complete; total337 data grids. Verified active30-minute heartbeat26a8a4c9-ee7d-4938-ae3c-1c74d3437adf resumes the SAME data-only rebuild after confirmed worker exit, never duplicates/restarts a live worker, and disables itself on completion. No actor training has started. Head4 compute-only projection~8h for30000; total runtime/memory pending data and evaluation timing before owner go-ahead. No automatic shrinking.


## Policy rebuild resumed after owner-reported shutdown

2026-12-11T10:30:33.535703+00:00: All203 complete policy worlds passed fresh SHA256 verification, including32 fresh and8 historical. No completed data lost. Old worker absent. Same unchanged data-only script resumed hidden as PID19544, skipping verified completed worlds;134 worlds remained at launch. Confirmed current world1553934 advanced to10/18 candidates, stderr empty, system/execution requests active. No actor training started. Existing30-minute recovery automation remains the scheduled mechanism.


## Rebuild power-loss recovery:325 saved worlds verified

2026-12-11T12:15:30.871818+00:00: Old worker absent after owner-reported shutdown. All325 complete policy files matched their SHA256 checksums. Same unchanged data-only rebuild resumed as PID20620,12 worlds remaining at restart. All32 fresh and8 historical worlds intact. No actor training,K recovery or selection has started;30-minute auto-recovery remains configured.


## Policy rebuild COMPLETE, verified337/337

2026-12-11T12:23:59.315065+00:00: Every expected policy file has a COMPLETE record and matching SHA256; no missing/extra world or checksum failure. Training152J2/145J3, fresh16+16, historical8. Required overlap counts zero. Fresh policy/occupancy/sample generation785.864seconds (13.10min), excluding earlier separately unmeasured grid compilation. Head4-only30000-update compute projection8.0245hours; total loading/evaluation runtime remains unmeasured. Worker exited normally and GPU memory0MiB. Scheduled rebuild automation26a8a4c9-ee7d-4938-ae3c-1c74d3437adf deleted on completion. WAIT for owner; no actor training,K recovery or selection run started. See results/p4/generalisation_copies/data_completion_report.json.


## Head4 pretraining report: runtime exceeds24h; WAIT

2026-12-11T12:32:51.211635+00:00: Actual mixed-world sampler/memory-mapped loading/collation/CUDA timing plus fixed evaluation estimates39.2–44.6hours for unchanged head4/30000 updates/1024-state batches. Prior8h number excluded real heterogeneous data-loading and evaluation. Peak allocated1104.5MiB,reserved1462MiB. CPU/GPU precision PASS; no training launched, no shrinking. Full section1 data report and seeds in docs/phase4_head4_pretraining_report.md. User go-ahead/decision required; no K recovery or selection.


## Owner approved>24h; head4 launch preparation PASS

Head4 remains30000updates/32worlds/1024examples, no clipping or size change. Full GPU residency3399.5MiB;20 reference/resident pairs have exact zero loss/FP64/FP32 gradient differences. Allocated peak4789.2MiB,reserved5124MiB. Updated projection27.0h plus required archive overhead. CPU checkpoint/RNG/optimizer resume and compressed-evaluation tests PASS. CPU exact156/reference/IPF tests PASS. See docs/phase4_head4_launch_preflight.md. All1000 andquarter checkpoints retained; per-update and100-step diagnostics; low-priority CPU background and5-minute system logs; automatic Windows-task recovery. Source/actual scaling snapshot recorded. Automatic launch is authorized; no K recovery or selection.


## Head4 run LAUNCHED and gradient updates confirmed

2026-12-11T13:37:01.342145+00:00: WindowsTask GhostShelfHead4Recovery RUNNING,supervisor15840,CUDAworker27288. Observed actual training step275/30000; baseline337-world compressed archives COMPLETE (682.0s including archiving). Initial immutable checkpoint0 saved. BackgroundCPU12664 and5-minute system logger17060 confirmedIDLE priority; exact reference32x8x156 COMPLETE,free projections ongoing. Twenty parity pairs zero FP64/FP32 gradient/loss differences; resident payload3399.5MiB,allocated preflight4789.2MiB,reserved5124MiB. Observed GPU memory4979MiB. Quarter reporting heartbeat7ad854ea-a729-4b1f-bb7d-0a5bbf297f63 ACTIVE. Every1000 andquarter checkpoints retained; live logs/archives remain local. No numerical/operational errors. Final30000 only,no monitoring selection,no neural K recovery or additional workflow. See launch_verified.json and docs/phase4_head4_launch_preflight.md.


## Head4 update 7500 report — 2026-12-11T20:42:33.817872+00:00

Scheduled evaluation complete: 337 worlds, 8964 compressed candidate archives. Fresh J3 occupancy TV 0.05606202, uniform 0.13985508, occupancy world maximum 0.14357911. Fresh J3 remains above mean 0.02 and max-world 0.05 requirements; gap to 0.01 target is 0.04606202. Fresh J2 occupancy TV 0.03822203; both J2 guards improve vs step400. Training J3 occupancy 0.04407503; training J2 occupancy 0.02761791. See docs/phase4_head4_generalisation_results.md and completed evaluation summary for all strata. Monitoring is not selection: continue unchanged to final30000; no neural K recovery authorized. Checkpoint7500 SHA256 11269cdee30292bc5fafbc7302b6bf9e3d93b257823445051b8dbfceadfbd0ec.


## Head4 update 15000 report — 2026-12-12T03:26:49.807925+00:00

Scheduled evaluation complete:337 worlds,8964 compressed candidate archives; runtime 786.93s. Fresh J3 occupancy TV 0.05105817, uniform 0.13015952, occupancy world maximum 0.13282986. Fresh J3 remains above mean0.02 and max-world0.05; gap to target0.01 is0.04105817. Fresh J2 occupancy TV 0.03323964, uniform 0.06331535; both guards pass vs step400. Training J3 occupancy 0.03253534; J2 occupancy 0.02083701. Training continues unchanged to final30000; monitoring is not selection. No neural K recovery authorized. Checkpoint15000 SHA256 80708b8253524942789cd19e7541c3e945bb226ae26a4be7e6c2d9073ebc8b6b. Full strata in completed summary and docs/phase4_head4_generalisation_results.md.


## Owner-requested fixed-checkpoint CPU diagnostics — 2026-12-12T03:59:35.810368+00:00

Head4 training unchanged; final30000 remains result. First five saved-output diagnostics complete in docs/phase4_head4_diagnostic15000.md. Source-prior comparison, economic case-vs-flat-cash label clarification, world-clustered prior tests, and all161 J3 per-world conditional tied/untied7500/15000 trajectories complete under prior_diagnostic and docs/phase4_head4_prior_tests.md. Case appears in10/48 fresh J3 economic slots; zero in cash-dictionary labels is relabelling, not exclusion. Shared sigma prior U(0.05,0.30); observed J3 training vs selection world-level medians0.181675/0.115721, KS p0.005481, cluster permutation p0.0050 (Holm24 p0.115). Do not dismiss the cohort shift.

Owner additionally authorizes diagnostic K recovery at fixed15000 and400 on the same fresh32 histories and exact-noise-weighted TV at400/7500/15000. CPU preflightPASS: exact LL replay max2.2e-14 and pack scorer difference max4.4e-14. Fresh CPU worker running/resumable; IDLE CPU queue waits for it, then runs aligned-TV training297, preflightPASS projected6h. All use existing worlds/histories only. See scripts/finish_phase4_requested_diagnostics.py and requested_diagnostics/status.json. No GPU diagnostic workload, no training/objective/architecture/hyperparameter changes or checkpoint choice. Existing30min automation extended to report completed diagnostics once; no polling loop.


## Fresh fixed-checkpoint CPU recovery complete — 2026-12-12T05:12:17.220403+00:00

All32 fresh worlds x8 histories x156 weeks complete, checkpoints400 and15000 compared to exact on identical histories. J2 RMS displacement0.481162 ->0.462969; signed bias+0.082646 ->+0.028196; nominal90 coverage0.890625 ->0.984375; width1.750000 ->1.722656 (exact1.699219). J3 RMS1.051119 ->0.954713; signed bias-0.083651 ->-0.309266; coverage0.710938 ->0.828125; width1.394531 ->1.539063 (exact2.230469). Neural K0 mass>0.5/exact<0.1 attraction counts J2 2->0; J3 9->5, all remaining5 in world840000004. Fresh noise-aligned TV400/7500/15000: J2 .112665/.076128/.068818; J3 .180111/.147005/.140337. See docs/phase4_fresh_K_recovery15000.md and per-world CSV/JSON. Diagnostic only; final30000 unchanged, no selection or run changes. Training aligned-TV still running and combined report pending.


## Owner A/C/B follow-up and revised operational timing budget — 2026-12-12T06:05:18.408172+00:00

Head4 unchanged; latest checked17750/30000. Owner raised background slowdown target from5percent to10percent; >15percent pauses lowest-priority job first, never all/main. Fixed baseline3.406937697s, target3.747631467s, emergency3.917978352s. Initial5percent pause preserved; onlyA resumed first, nowcomplete6worlds. Prefix recomputation active601.779s excludes382.612s intentionalpause. Terminal curve/sigma-bin report and six-worldprefix report complete. World7/14 errorgrowth exponents.915/.928 withnegativeKslopes; goodworld11also.934, world5nearconstant.

Scheduling identity PASS: learninghashesunchanged; NumPy/Torch/CUDARNG andworld/candidatecounts match1000-update16000->17000 replay. Prior20reference comparisons loss,FP64 andFP32grad differences0. No claim of a second complete unshared GPU trajectory. See followup_ABC/scheduling_identity.json.

C prepared prototype has no production launch mode. DisposableCPUoneupdatecheckPASS;20CPUupdatesrunning, followed by pacedsharedGPU20 onlyifCPUsource/precisionguardPASS. Initialglobalweights policy1,pair1.5482273591,posterior.03321647912 equalizeinitialRMSgradient1.1135868494;noclip. GPUcombined<=5800MiB,sharedtimingprovisional,unsharedretimingrequiredafterhead4completionbeforelaunchdecision. Original32world/1024example andfull156historysamplers preserved.

NativeABCcoordinator PID18800 ownsA->Ccpu->Cgpu->resumeBpilot17184. Bpolicyestimate pausedafterJ2complete/J3 35of36candidates;2kdisjointseedregistry recorded. NoBbulkpolicies untilestimatesreported;noBbulkhistories(ii)untilownerapproves. Oldaligned29928 andparent5540 remainpausedlowerpriority;preserveallprogress. Existing30minautomationupdatedfornewscope; no duplicate monitor or production training.


## C CPU20 preflight complete — 2026-12-12T07:11:59.008519+00:00

PASS on disposable20update copy, no production training. Median139.004s,max535.110s,peak1019.973MiB. Fixedweights policy1,pair1.548227359,posterior.033216479 unchanged. Weightedposteriorgradient ranges2.38e-69–213.178, so initial normbalancing doesnotpromise persistentbalance; noretuning. Source-guarded GPU20preflight started07:00:49UTC atpaced3percent duty, combinedGPUcurrently5464MiB<5800; noGPUresultyet. Head4 healthy19050/30000, timingratio.9482ofbaseline. BstillpausedbehindC, asownerordered. ClosedCPUreport andCSVpreserved.


## A/C/B precision failure and authorized data build — 2026-12-12T07:51:22.501442+00:00

Head4 healthy19825/30000; main weights, batches, RNG, loss and schedule unchanged. C GPU preflight stopped before its first optimizer step: posterior gradient CPU/GPU relative L2 2.038e-4 >1e-4 and loss absolute difference5.021e-5 >1e-5; policy/pair comparisons passed. Failure and coordinator exit retained, no automatic retry or guard relaxation. Frozen16-query identical-weight control reduced observed-action logprob error2.606e-5 to4.765e-7 with FP64 linear layers; diagnostic only, not a full-gradient/history pass or adopted change.

B estimate completed after7510.639s intentional pause excluded. Per-world policy times J2 3.381s/J3 321.300s; projected2000world policies90.19 active CPUhours/60.24GiB, disk308.15GiB free. Estimates reported BEFORE authorized data-only build launched IDLE PID6832; confirmed3/2000 complete, stderr empty. Fullcandidate grids/states retained and checksummed. History pilots8x156 project1.44CPUhours/0.00859GiB compacttargets after policies, or130.81GiB uncompressedplans; bulk history generation remains unapproved. See docs/phase4_ABC_preflight_status.md. C stopped at precision failure; main unchanged; no full-objective production launch.


## Owner authorizes compact histories and C1/C2 measurements — 2026-12-12T09:32:44.370593+00:00

Head4 unchanged to30000; final checkpoint remains result. Existing policy builder6832 continues unchanged. Compact consumer3904 authorized8x156 per completed world, full exact posterior grid, compressed only; transient compiled plans discarded. Both CPU pilot target arrays reproduce bitwise; checksums and source-manifest hashes saved perworld. C1 CPU64 reference checkpoint-value error0, max normalization3.76e-14, K0PASS; measurement24540 compares16fixedfreshhistories, includes840000007/014. Threshold change is proposal-only pending ownerconfirmation; if criterion fails, measureGPU64 as requested. Old failed GPUpreflight evidence preserved.

C2 mechanicalCPUcheckPASS:6pairs/size,14logicalworlds/size,896examples, exact156week history totals1/4/8 and independent5xmedian cap checks; policycompute105.13s. CPUworker25740 now measures five repeats perH/J, then40frozen-initializer median-calibration batches and40disposableCPUupdates at largestH with max measured update<600s. Runningmedian50 seededfromcalibration40; cap rawcomponents separately BEFOREweights, no globalclip, everycaplogged. Initializer15000, freshAdam1e-3. Htotalperselectedsize: J2oneworld, J3two splittingH whenH>=2; aggregateJ3weight2x. No fullobjective production training or numericalguard modification. See docs/phase4_C1_C2_protocol.md.


## C2 grouping variance and additive-pair additions — 2026-12-12T09:54:04.734794+00:00

Current timing sweep25740 remains unchanged. New CPUcheckPASS: Gram bootstrap vs direct vector maxerror2.22e-16; all three variants preserve shared states/importance exactly. FirstJ2/J3 single-history gradients21.61s/45.53s, complete158066coordinate vectors withSHA256. Newworker5208 builds128 gradients (16trainingworlds x4hist perbasket), then10000resamplesH4/H8 and actual within/distinct-world timings; nooptimizer movement. Additive variant22logical/16distinctworlds perbasket (1408states total); controls14logical with12 or8distinctworlds.

Native eventwaiter28864 holds superseded automatic preflight onlyAFTERoldtiming_summary completes; no polling or oldsource edits. New preflight selections depend on measured variance/runtime, then fullcombinedCPUcheck<=600s,40median-calibrationbatches and40cappeddisposableupdates. Do notresume superseded oldC2worker as budget recovery. Entry preflight_phase4_C2_selected.py --stage all, onlyafter addedmeasurements and recordedboundary. Noactualfine-tune launch. Planning order recorded: finalhead4 30000 -> policyKL enlargedpool -> fullobjective fine-tune fromlatercheckpoint; reportunsharedGPUtimes and500/1000/2000projections afterhead4, usingactualavailable enlargedpool. Docs/phase4_C2_grouping_additions.md.


## Owner corrects grouping decision to variance components — 2026-12-12T10:11:17.706141+00:00

Existing sweep and128-gradient builder remain unchanged. Added pureNumPy/CPU ANOVA fromsame16x4stored gradients, noextra neuralqueries: W=SSwithin/[M(n-1)], B=(MSbetween-W)/n, signedunbiasedtraces. LargepoolrelativeRMS sqrt(B+W/H)/||mean|| vs sqrt((B+W)/H)/||mean|| nowgovernselectedpreflight;bootstrapstaysdiagnostic only. Newselectedsourcewasnotrunningandhasnomatchingmanifestyet; itsfuturemanifestnowincludesestimatorhash. No scientificgate or guard change.

CPUcheckPASS directANOVAexact;negativeBretained. J2complete64gradients: B3429.514304,W318.022537,betweenfraction.915138,mean norm16.402358. RelativeRMS H4 one3.611492/distinct1.866108;H8 one3.590977/distinct1.319537. Preferdistinctsubject600s runtime. J3awaits64gradients. Noexistinggradients/modelweights/RNGchanged. See variance_components_J2.json and docs/phase4_C2_grouping_additions.md.


## Head4 scheduled evaluation22500 COMPLETE — 2026-12-12T10:51:23.947682+00:00

All337worlds/8964compressedcandidate archives complete,989.86s. CheckpointSHA e3ac7b912b73669bc5b36acc4370a7187106eaae7a96bb2090a1d4412c6a18e0. FreshJ3 occupancyTV.04692621 (15000 .05105817),uniform.11797173,worldmax.14265780 (prior.13282986);trainingJ3 occupancy.02713193/uniform.09131173. FreshJ2 occupancy.03233658/uniform.05960503;trainingJ2 occupancy.01563378/uniform.04573704. FreshJ3 mean/max criteria stillnotmet (.02/.05),targetgapto.01 .03692621;bothJ2guardsPASSvsstep400. Averageimprovementdoesnoteraseworseworstworld. Allper-world/K/tie/P90strata andnative/exact perstatearchives saved. Monitoringnotselection:continueunchanged30000final;noneuralKrecovery/newtraining launched. See docs/phase4_head4_generalisation_results.md andresult_metrics.json.


## Timing recovery: C1 alone resumed — 2026-12-12T12:03:04.346709+00:00

Head4 healthy23750/30000,checkpoint23000saved;unchanged. GuardhadpausedoldC2 at10:49UTC(15/30timings),thenC1at10:59UTC;Bjobsandgradientbuilderremainpaused. Latestrolling200 ratio1.016875 (1.7percentabovefixedbaseline) permitsonehighestpriorityresume. C1PID24540 resumedwithcreation-timeverifiednativehandle;no restart or newoptimizer. C2gradient79/128andB243policies/1832historiespreserved. No otherjobresumed. Scheduled22500evaluation alreadyreported/backedup7ce89fa;donotduplicate.


## C2 sweep resume and pause-adjusted operational timing — 2026-12-12T12:35:33.427877+00:00

Head4healthy24250/30000,checkpoint24000saved;rollingratio1.038728. ResumedONLYoldC2sweepPID25740at12:33:57UTC from15/30,verifiedcreationtime;C1continues,otherjobsremainpaused. No running source or modelchanged. Perf-countermeasurementincludesnativeprocesssuspension;rawtimerrecordsarepreserved. Newphase4_pause_timing.py subtractsonlydocumentednativepauseoverlap intoSEPARATEactive-timingartifacts (contention/I/Oremain). FiveintervaltestsPASS. Retrospectiveendpointsusefilemtime,withwrite-laglimitationexplicit;newselectedpreflightusesdirectstart/endclocks.600s cutoffunchanged. Newselectedsourcewasnotrunning/noexistingmanifest;future sourceguardincludeshelper. Variancecomponentsstillgoverngrouping,noextraqueries/updates.


## C2 gradient build resumed — 2026-12-12T13:03:12.409686+00:00

Head4healthy24750/30000,checkpoint24000saved;rollingratio1.013757. ResumedONLYnextpausedgradientworker5208 from79/128 usingverifiedcreationhandle. C1andoldtimingsweepcontinue;old27/30cases. Bjobsandoldalignedworkremainpaused. No model,objective,optimizer orsourcechange. J3variancecomponentsawaitall64storedgradients;nativepausesremainseparatefromcomputationtimings.


## C2 original timing sweep complete; B producer resumed — 2026-12-12T13:35:48.042040+00:00

Head4healthy25250/30000,checkpoint25000saved;rollingratio1.031449. OldC2all30timingsclosed,nooptimizerupdates;handoffverified. Pause-adjustedmedian/maxseconds J2 H1 109.58/158.46,H4 111.85/179.09,H8 124.15/190.61;J3 H1 160.70/280.18,H4 432.25/901.77,H8 535.46/1221.04. RawcutoffNO_HISTORY_COUNT retained;H1rawpauseinflationdoesnotreflectcompute,butJ3H4/H8genuinelyexceed600s in somecases. Newgrouping/additivecostsremainpending;nofinalpreflightchoiceyet. ReleasedonlysupersededpausedoldCPUworker25740 afterallartifacts/nooptimizercheck;resumedONLYnextBproducer6832from243worlds. Compact1832historiesstillpaused;C1andgradientbuildcontinue106/128. Docs/phase4_C2_original_timing_results.md.


## Compact-target consumer resumed — 2026-12-12T14:03:00.835178+00:00

Head4healthy25750/30000,checkpoint25000saved;rollingratio1.085351withintarget. ResumedONLYnextpausedconsumer3904from1832histories,verifiednativecreationtime. Policyproducer285/2000worlds;gradientbuilder124/128(J3 60/64),C1continues. No scientificsource/math/config change. All otherpausedoldalignedjobsremainheld. J3variancecomponentspendingfourstoredgradients;noextraqueriesforanalysis.


## Owner removes CPU runtime selection; GPU40 held for confirmed path — 2026-12-12T14:30:48.898129+00:00

CPU600s rule REMOVED from active selection; CPU40 entrydisabled and originalsourcearchivedunderrevisions. No CPU optimization preflight will start. NewGPUentryeligibilityHELD withCUDAuninitialized;requireshead4finalcompletion,C1reported,explicitprecisionpathconfirmationandmatchedpairevidence. PreparedunsharedGPUtiming8/16distinctworlds,40median-calibrationbatchesand40cappeddisposableupdates;NOactualfull-objectivetraining authorization. B/CPUmeasurementscontinueunder10percentguard.

All128storedgradientsavailable;pureCPUANOVAaddsH16withoutnewneuralqueries. J3 B859.254672,W2958.575257,betweenfraction.225064;normalizeddistinctRMS H8 1.783729,H16 1.261287. J2 H8 1.319537,H16 .933054. Proposal16distinctworldsbothsizes fromvariance, pairchoicependingcomplete3-repeatmatchedmeasurements. Sampler8/16unique-world/prefix/RNGcheckPASS,zeroqueries/updates/CUDA. GPUimplementationpreparedbutnumericalCPU/GPUvalidationdeferreduntilownerconditions. Currentdocphase4_C2_GPU_preflight_plan.md.

## C2 pair choice complete; policy producer resumed — 2026-12-12T15:08:01.291696+00:00

All9 matched policy/pair measurements complete, shared draws/importance exact and finite. Chose additive4K+2usagepairs+10singles per size,22logical/16distinct worlds; CPUmedian128.973s/max155.411 vs small80.156/80.442 and replacement78.905/81.737. Times diagnostic only. Histories16distinct from B/W unchanged; GPU40 held for mainfinal/C1report/ownerprecisionconfirmation. Head4healthy26825/30000,lastsaved26000. Timingratio1.026451 permitted resumeONLYBproducer6832,verifiednativecreation;317policies saved,compact2456histories remains paused. No scientificsource/config change.

## Identical-product scale diagnostic queued — 2026-12-12T15:18:01.200957+00:00

Owner authorized CPU-only test after head4final30k+evaluation, capacities2/flat, J3/5/10/15,4worlds each,8x156histories, full KxCOMMONusage grid9x2. Known stocks reconstructed separately per candidateusage; exact labelled multiplicity retained. Protocol/16world seeds pinned withzero registryoverlap; CPUJ2/J3 policyTV<=2.7e-12, candidatehistoryLLerror<=3.8e-10, stationaryresidual<1e-12. No scalesweepstarted. Existingchecker queues first J3/5/10 then reports per-size times beforeJ15. Frequenttie stress test; J>3extrapolation; rerunfinaldecoderlater. Docs/phase4_head4_identical_scale_plan.md.

## Timing-budget pauses preserved — 2026-12-12T15:37:40.487113+00:00

Head4healthy27275/30000,checkpoint27000saved,noerrors. GuardpausedONLYBproducer6832at15:20UTCafter20.77percentrolling slowdown;thenONLYC2measurement5208at15:30after13.49percent. Latestregisteredbudgetstillabove10percent,so noresume. C1continueswithoutguardchange. B351/2000policies;compact2456historiesremainheld;C2historytimings23/24saved plusall9paircases. No source,objective,weights,batch,RNG or precisionchange. ResumehighestprioritypausedCPUworkeronlywhenbudgetpermits;newscalequeuesstillhelduntilmainfinal.

## C2 final timing case resumed — 2026-12-12T16:07:33.632569+00:00

Head4healthy27800/30000,checkpoint27000saved,noerrors. Latestrolling200ratio1.025111 within10percent; resumedONLYhighestprioritypausedC2worker5208 withverifiedcreationtime from23/24closedhistorytimings. Bproducer351policies andcompact2456historiesremainpaused. C1continues. No numericalsource,objective,optimizer,config orGPUpreflightchanges.

## C2 timings complete; B producer resumed — 2026-12-12T16:38:07.858292+00:00

All24history+9pairtimingscomplete,nooptimizerupdates,oldmeasurementworker5208exitednormally. Pause-adjustedCPUmedians H4/H8distinct:J2 56.876/110.871s,J3 349.950/543.726s;lastJ3H8raw2798.134s minus2249.051s documentedpause =549.083s active. Rawfilespreserved,separatechecksum-linkedcorrections. Settingsremain16distinctworlds+additivepairs,noCPUcutoff. Head4healthy28300/30000,checkpoint28000saved;ratio1.038445 permitsresumeONLYBproducer6832from351worlds;compact2456historiesstillheld,C1active/decisionpending. GPUpreflightheldunchanged. Docs/phase4_C2_history_timing_results.md.

## B timing pause and permitted resume — 2026-12-12T17:07:32.103742+00:00

Head4healthy28800/30000,checkpoint28000saved. GuardpausedBproduceragain16:50UTC;latest200ratio1.024466 permitsresumeONLYproducer6832withverifiedcreationtime,363policiespreserved. Compact2456historiesstillheld,C1active25/27currentJ3candidategrid,noerrors. C2complete/delivered;GPUpreflightandscaleheldforhead4final. No numericalchanges.

## C1 posterior precision comparison complete — 2026-12-12T17:38:27.827070+00:00

All16fresh156weekhistoriesPASSpredeclaredmeanK/KLcomparison: maxabsdeltaK.000172906,maxKpostKL1.29667e-7,maxjointLLdiff.001177717;combinedGPUpeak5426MiB. ExistingmixedpathvsCPUFP64reference,nooptimizer. PROPOSEONLYposteriorgradientguard1e-3;ownerconfirmationpending;otherguardsunchangedincludinglossabs1e-5;noGPU64fallbackneededbyconditionalrule. Fulltable docs/phase4_C1_precision_comparison.md. C1workernormalexit. Head4healthy29325/30000,checkpoint29000saved;ratio1.022166 permittedresumeONLYcompactconsumer3904from2456histories;B411policiesalreadyrunning. GPU40helduntilmainfinal+ownerprecisionconfirmation.

## Owner confirms C1 precision path and exact guards — 2026-12-12T17:48:36.911521+00:00

RecordedC1/owner_precision_confirmation.json linkedto347fa17f00840bb1df9f1536209f1492c58d7a128483e8351be9f4f5fdeffedd. Existingmixedpathretained;posteriorgradrelL2<=1e-3,posteriorlossabs<=1e-4 OR rel<=1e-3againstabsCPUloss,nofloor. Otherguardsunchanged,nonfinitealwaysstop. ScalarCPUchecksPASS10boundary+9nonfinite,zeroqueries/updates;syntaxPASS. NoactualGPUprecision/preflightyet. Source-matchedsmallCPU+GPUfixturesafterhead4final;save/reportactualcomponentdifferencesBEFOREoptimizer,thenresumeGPUtiming8/16distinctand40calibration/40disposableupdatesautomatically. Nofullobjectivetrainingauthorized. Scalequeueunchangedaftermainfinal.

## Head4 final result and diagnostic launches — 2026-12-12T18:42:36.270514+00:00

Head4COMPLETE30k+337worldfinaleval922.446s;finalcheckpointSHA4059023a65d62b16188dcdd0db32b856e46e868da0d695744c3a1195ea16d2a1. FreshJ3occ0.05108495/uniform0.12004171/max0.16647950;7/16worlds>.05;0.02/.05criteriaNOTMET. TrainingJ3occ0.02434081;lastquartertrainimproves,freshworsens. FreshJ2occ0.03099148vsbaseline.05358985guardPASS. Allfrozenresultsreportedwithoutselectingearliercheckpoint. CPUlatency4.568msvs3.424ms. LaunchedauthorizedpreflightPID27404(CPUcheckphase,0opt)andscalePID26344(finalcheckpoint). ScaleSTOPPEDnativeprobabilitymasscheck beforeK;105stateevaluationmaxmasserror2.05172e-5,macro/directdifference2.05207e-5,batch-shape numericaleffectmeasured,nofix/renormalization/guardchange. Preserveevidence;donotrestartscaleautomatically. Docs/phase4_head4_final_results.md. No productiontraining.

## Final durability verified; preflight reporting error corrected — 2026-12-12T18:44:19.671897+00:00

All33scheduledcheckpointsand8964finalarchivesverified;allmainnumericalsourcehashesunchanged;finaloptimizer/scheduler/NumPy/Torch/CUDARNGpresent. PreflightfirstcopyfailedCPUfixturemetadataTypeError duplicateproducts;futuretimingduplicatesproducts/historiesfoundandfixed atthesamesource. Onlyreportpackagingchanged,guardhelperunchanged/scalar19casesPASS. Failedmanifest/logs/J2gradient/sourcepreservedunderadditions/gpu_preflight/revisions/metadata_failure_20261212T1846. NewPID30936rerunssource-matchedCPUcheckbeforeanyGPUoroptimizer. Scale26344stoppedandnotrestarted;numguardunchanged. Finalfullreportdocs/phase4_head4_final_results.md andperworldCSVsaved;head4finalremainsresult.

## OWNER OVERNIGHT STOP — 2026-12-12T19:02:22.220475+00:00

ALLprojectworkersSTOPPED,notpausedwaitingtoresume. MonitoringautomationDELETED;GhostShelfHead4RecoveryDISABLED;owner_stop.flagretained;no projectautorunregistryentries. B509COMPLETE(255J2/254J3),509compactarchives/4072histories;nextJ3_1100002541has11verifiedcandidate shards,notcountedcomplete. Full13664policyshards/16.1GBSHAandallcompactsource/index/progressPASS;0pendingfiles/0GPUcomputeprocesses. PreflightCPUphase0optimizer,scalealreadyfailure-stopped. All33head4checkpoints+2comparators+509targets+diagnosticNPZbackedupaslosslessgzfornonLFSbranch;largepolicycachelocalverifiedonly. Explicitownerresumerequired;NOTHINGAUTO-STARTSonreboot. Docs/SHUTDOWN_20261213.md.

## Owner manual resume — 2026-12-22T08:55:41.649220+00:00

ExplicitcontinueauthorizesmanualB+compact+disposablepreflightresumefrom509complete/509archives;11/36partialJ3shardsverified.Sourcehashes,precisionapprovalandhead4finalSHAunchanged. NewPIDs5656policies,21872compact,20852preflight. Btransientworldsdonecountsrevalidatedworldswhiletraversingcache;retained509notlost. Noautostarttask/monitorrecreated;owner_stop.flagretainedforoldhead4supervisor. Source-matchedCPUcheckpendingbeforeGPU/nooptimizer. CPUscaleprecisioncontrol105statespassedweightidentity;F64masserror8.071e-14vsmixed2.052e-5,batchdifference1.137e-13vs2.052e-5. MaxpolicyhalfL1difference1.026e-5,sotoosmalltoexplain.051freshTV. Diagnosticcopyonly,noproductionprecisionchange/normalizationguardrelaxation/scaleresume. Docs/phase4_manual_resume.md.

## Actual preflight CPU/GPU precision PASS and reported — 2026-12-22T09:49:30.110940+00:00

CPUstreamed/referencehistorygradientsmatch0bothsizes;actualGPUallcomponentsPASS. PosteriorJ2gradrel1.15631e-4/lossabs1.17242e-4/lossrel2.00559e-4;J3gradrel1.71881e-4/lossabs3.70246e-4/lossrel2.46020e-4. PosteriorlossusesapprovedrelativeORbranch;policy/pairunchanged. ActualnumbersdeliveredBEFOREoptimizer,precision_reported.jsonSHAlinked. Firstworkerexited0opt;newPID28860continuesapprovedunsharedtiming8/16,40calibration+40disposableupdates. Nofullobjectivetrainingauthorized. B567complete,565compactarchives/4520histories,errorlogsempty. Docs/phase4_C2_precision_preflight_results.md.

## GPU timings complete; >24h cost reported before preflight — 2026-12-22T14:39:40.618202+00:00

All12timingscomplete,weightsunchanged. MedianJ2H8/H16 194.846/396.848s;J3H8/H16 1147.241/2496.843s. Chosen16worldsproject40cal+40disposable32.152h;future500/1000/2000updates200.95/401.90/803.80h(notauthorized). GPUmemorymax397MiB;posteriorfilter/replaydominates,CPU/GPUportionnotisolated. WorkerpausedREPORT_PROJECTED_RUNTIME,0cal/0updates;actualruntimeNOWreported,markerSHAlinked,continuealreadyapprovedpreflightwithoutshrinking/changingsettings. B965/2000;compact963/7704histories. Docs/phase4_C2_GPU_timing_results.md.

## Calibration35/40; compact consumer recovered — 2026-12-23T01:54:23.926572+00:00

GPUpreflighthealthyPID27476,35/40calibrationsaved,0/40disposableupdates. B1997/2000,lastJ3candidate28/36. Consumerstopped1949archives/15592historiesonWinError5atomicprogressreplace;lasttarget/source/indexSHAandcountsverified. Preservedtrace/progress,changedONLYstoppedconsumerimporttolocalWindows-sharing-awareatomicJSONwriter. Actualdeny-deleteCPUtestPASS,permanentfailurestillraises,pendingpayloadretained;bounded5.1sbackofflogged. NewconsumerPID6808reusescachedarchives. No numerical/sourcechangeinactiveGPUorproducer. Docs/phase4_compact_progress_recovery.md.

## Expanded policy pool COMPLETE — 2026-12-23T01:55:17.940206+00:00

Verified2000COMPLETEm anifests:1000J2+1000J3, fullcandidategrids,53919policyshards,67181795397bytes. Producerexitednormally. ConsumerrestartedCPUvalidatedwriter,revalidatingretained1949archivesbeforefinishingremaining;itsloopcountertemporarilybelowretainedcountisNOTdataloss. Calibration35/40healthy,0disposableupdates. Data-buildmilestoneonly,noproductiontrainingoraccuracyclaim. Claimsregisterandcompleted_policy_pool.jsonupdated.

## Full compact history pool complete — 2026-12-23T03:27:29.077955+00:00

ConsumerCOMPLETE2000archives/16000full156weekhistories,1000worldsperbasketsize;errorlogempty,repairedwritercompletednormally. Policy poolalreadyCOMPLETE2000. GPUcalibration37/40saved,0disposableupdates,worker27476active,395MiB/noerrors. No newproductiontraining.

## GPU calibration COMPLETE — 2026-12-23T05:01:24.485496+00:00

All40calibrationbatchescomplete;fixedweights policy1,pair4.354571574,posterior0.040926130 equalizerawmedian gradientnorms0.981927302,0.225493435,23.992674408. Disposablepreflightnow3/40updateswithoptimizer/RNGcheckpoints;latestupdateuncapped,worker27476healthy,stderrnoerrors. No productiontrainingoraccuracyclaim. Full2000policy+2000historypoolcomplete.
