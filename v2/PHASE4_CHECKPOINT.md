# Phase 4 checkpoint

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
