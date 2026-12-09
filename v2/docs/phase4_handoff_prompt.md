# Handoff prompt: finish GhostShelf, starting with the Phase 4 decoder

You are continuing a real research implementation with a submission deadline of **under 12 hours from this handoff request**. The owner needs the entire agreed model through Phase 6. Your immediate job is to make the Phase 4 decoder work, then build the remaining agreed phases. Focus on building and resolving demonstrated causes. Do not spend the deadline reopening the design, repeating completed audits, or offering speculative changes without testing them. Do not call failed results successful to meet the deadline.

## Workspace and instructions

Local workspace: `C:\Users\jtani\Downloads\POME_EL_v2`.
GitHub: `https://github.com/TanishiJrvce/GhostShelf`.
Active fresh implementation: `v2`. Earlier `menuchoice` and `v2/_archive_v1attempt` work is preserved reference material, not an input to the fresh build.

Read these first, using the current files rather than relying on historical chat claims:

- `AGENTS.md`
- `v2/docs/working_principles.md`
- `v2/docs/project_prompt.md`
- `v2/docs/agent_tasks.md`, especially Tasks 23–36
- `v2/docs/build_rules.md`
- `v2/ACTIVE_BUILD.md`
- `v2/docs/phase0_4_root_cause_audit.md`

The owner insists on first-principles/domain-based design, no silent data changes or failures, optimized code, and a **small representative CPU run of the actual intended workload before substantial or GPU runs**, with runtime/memory measured. GPU use is authorized when useful; an isolated CUDA PyTorch installation was also explicitly approved. Do not introduce arbitrary caps or change the economic model to make a gate easier. Novelty review is 2020 onward, additive novelty is accepted, and the architecture is settled. Do not restart literature/design debates. Do not spawn subagents unless explicitly authorized by an applicable instruction.

The owner explicitly requested that **all project files and datasets be pushed**, with raw/large files in Git LFS and dependencies in requirements files. This supersedes the earlier instruction to keep raw data out of Git; raw file contents must still remain unchanged. Root `.gitattributes` preserves exact source bytes because frozen source checksums are byte-sensitive. Root `requirements.txt` and `requirements-gpu.txt` are present. Installed dependency folders and transient spill/database files are excluded. Check upload completion rather than assuming a committed LFS pointer means its remote object exists.

## Fixed economic architecture

The project separates increased consumption (expansion) from ordering the same consumption in different sizes/times (repackaging). Purchases are an indirect record of latent consumption. Posted menu prices, not paid unit prices, enter the demand equation.

The model is: differentiable menu learner → optimal whole-trip buyer decoder → amortised variational encoder → posted-price demand → measurement checks → economics/counterfactuals. The decoder is an exact soft single-product inventory DP, a supervised smooth surrogate, and maximum-entropy RL for multi-product baskets. Train the decoder **only in simulation**, validate it, then freeze it before inference. Economic decision noise sigma determines logit probabilities; it is not a tunable exploration temperature. Dollar prices anchor cost scale. There are exactly two RL uses: this decoder and the later fully optimizing buyer. Do not add a menu-design RL agent.

The decoder must decide the whole trip: whether to order, which products, and how much, charging shared K once for a nonempty basket. Do not switch to conditioning on observed trip weeks merely because the older task list mentions that fallback; the owner's subsequent instructions retained the whole-trip architecture. Purchases arrive before usage. Unfulfilled potential usage incurs shortage/lost-usage cost, not negative physical stock or accumulated backorders. Preserve feasible storage and action sets and known cash costs.

Market scope: Iowa flagship/full model; Online Retail II full model with caveats; Amazon decoder/pack choice only; Austin model-free/bunching analysis.

## Completed Phases 0–3

**Phase 0:** fresh entry point `v2/scripts/run_phase0.py`. Outputs under `v2/results/p0/restart`, `v2/data/interim/restart`, `v2/data/lines/restart`, and `v2/docs/data_cards/restart`. Status `PASS_WITH_DOCUMENTED_UNCONFIRMED_FACTS`. All ten supplied raw files retain their checksums: Iowa 2021–2025 ZIPs, Online Retail II Parquet, Austin CSV, and Amazon purchases/survey/fields CSVs under `v2/data/raw`.

**Phase 1:** descriptive exhibits complete, PASS; `v2/results/p1`, `v2/docs/phase1_report.md`.

**Phase 2:** menus/entities/order cycles complete, PASS. Frozen schedules: `v2/data/processed/phase2/schedules.parquet`, SHA256 `d7700abff1909b4c3ea0799df13a4ee1f38a94c748323b6e8016330b4a017ca4`. Unresolved menus remain flagged. Do not replace them with inferred paid prices or quietly flatten valid menus.

**Phase 3:** corrected retail placebo design version 3 is PASS **with explicit scope qualifications**. The invalid original shuffled-month placebo often preserved the actual breakpoint. The correction learns menus on independent buyer folds, compares fixed quantities within recurring buyer/product pairs, and moves future breakpoints into earlier locally inactive months, requiring replicated training-price support on both sides and no unexplained local slope. Eight identified placebos do not reject zero; two are unavailable. The all-unit retail placebo is **UNIDENTIFIED**, not an estimated zero effect. All causal-use flags remain false. Actual all-unit estimates use only three transitions and are imprecise. Full menu/encoder uncertainty is not propagated yet. Current evidence: `v2/results/p3`, `v2/docs/phase3_report.md`, `retail_validation_v3`; failed earlier designs remain in revisions.

Do not rerun these phases without a concrete need. A fresh cross-phase audit reconciled all 17,407,768 transaction source rows into 15,831,702 retained purchase lines plus 1,576,066 documented set-aside rows across 28 source streams. No missing/extra Phase 2 line links, join fanout in audited keys, or lost cycle source lines were found. Austin monetary exceptions reconcile to half-cent rounding; Amazon physical-unit conversions reconcile exactly. All ten raw hashes, preserved production source hashes, frozen menus and original decoder hashes match. Existing Phase 0–4 fixtures total 78 passing tests. These checks do not establish shared-network learnability.

Crucially, **Phases 0–3 market data do not numerically enter Phase 4 training**. Phase 4 generates synthetic worlds; it reads Phase 3 only as a readiness gate. Do not blame current synthetic fitting errors on market cleaning or placebo estimates. Evidence: `v2/results/audit_p0_p4` and the audit report.

## Phase 4: what works and what actually fails

Preserved implementation: `phase4_exact.py`, `phase4_single.py`, `phase4_scenarios.py`, `phase4_worlds.py`, `phase4_basket.py`, `phase4_joint.py`, `phase4_train_single.py`, `phase4_train_basket.py`, `phase4_decoder.py`, `run_phase4.py` under `v2/scripts`.

The exact inventory reference and tensor simulator work on the tested problems. The supervised single-product surrogate trains on 4,096 settings, validates on 512, and tests on 512. With three differentiable independent policy-evaluation refinements it passes probability V1: mean TV 0.0125226, setting-p95 TV 0.0810299. Its neural warm start alone fails (mean TV about 0.10998).

The original raw four-plan whole-basket actor **fails V1**, with mean action-distribution TV 0.1388186 for two products and 0.2015235 for three, on 32 tevest worlds of each size. Gate: equal-setting mean TV ≤0.03 and setting-p95 TV ≤0.10, separately by basket size. This concerns action probabilities and order sequences, not merely average cost.

Small-basket joint planning to convergence produces almost exact answers (mean TV about 4e-8 and 9e-8) and matching common-random-number sequences. That saved hybrid is labeled `PASS_VALIDATED_DOMAIN` / `FROZEN_VALIDATED_DOMAIN` in `v2/results/p4`. **The planner passes even without the learned actor. Its success does not complete Task 25 or validate the scalable raw policy.** `basket_decoder.pt`'s historical `v1_passed=True` refers to its planner-assisted configuration, not a passing raw actor. Preserve historical code/weights; do not overwrite their evidence or promote them as a completed whole-trip decoder.

## Confirmed causes and controlled experiments

Read `v2/docs/phase4_basket_root_cause.md`, `v2/results/p4/diagnostics/root_cause.json`, and `mechanisms.json`.

1. **Shared-trip coordination is underfit, including on training worlds.** For two difficult held-out worlds, raw actor TV is 0.29620 (two products) and 0.44050 (three). Set only shared K to zero and errors become approximately 3.4e-8 and 0.00237. Merely replacing independent continuation values with exact independent values leaves the positive-K errors essentially unchanged. Correcting trip/no-trip odds alone still leaves 0.22625 / 0.34845 TV: basket composition and quantities are wrong too.
2. The original actor uses independent K=0 continuation values plus learned item/trip score residuals. A `BasketValue` class exists but is unused in training. The trainer plans in the simulator and compresses policies directly into this actor. Future joint inventory coordination must be learned indirectly. The final replay pass gives only about 11.72 updates per world on average (not lifetime exposure), keeps the last actor, and does not establish converged training fit. A different optimizer setting has not been proven the sole cause.
3. Four freely fitted state-specific mixture plans fit sampled difficult entropy-rich states to TV below 0.004. This argues against a gross four-plan ceiling for those states; it does **not** prove the shared neural feature map is sufficient globally. A disposable per-world actor fit reaches 0.00629 in the difficult two-product world after 200 CPU updates, but the three-product fit remains 0.15424. Longer training alone is not established as the cure.
4. **Known-cost identity defect:** original action residuals can alter odds between pack compositions with the same physical successor basket. Those odds should depend only on cash-price differences/sigma. Projecting this identity barely improves total TV (0.296196→0.296191; 0.440495→0.440424). It is a real defect, not the main measured explanation.
5. **Real continuation-value cascade:** the single-product gate checked final policy accuracy, but `surrogate_policy` returns values for the policy immediately before its final improvement. Downstream code treated these as an accurate K=0 value baseline. Probability accuracy does not ensure stock-dependent value accuracy. In the initial repair dataset, zero-K worlds had baseline value RMS errors as high as 5.606 and 12.784 synthetic money units, despite sometimes good action TV. Since the repair's joint correction is multiplied by K, it cannot repair an incorrect baseline at K=0: those value targets were impossible to fit. This is now corrected in the isolated repair by converging independent policy evaluation, anchoring per exogenous price regime, and retaining float64 values. On 104 zero-K worlds, maximum normalized value MSE is about 2.23e-14 and policy TV about 1.26e-8. This fixes the baseline contract, **not** the whole positive-K failure.
6. **Long-lived inventory phases/conditioning:** beta=0.999, deterministic half-grid usage, and discrete/case quantities can preserve stock classes. Rare phase-changing actions matter over a long horizon. Small Bellman residual or value MSE need not imply accurate policy. CPU residual-only fitting and direct current-policy value fitting failed; adding a separate discounted phase-flow representation helped per-world fits.
7. **CPU scaling mistake:** successful repair CPU fits created a fresh network per world. The GPU workload trains one shared network across buyer/world parameters. The GPU preflight checked only a few updates, finite gradients and resources. These did not establish representative shared-model learning as the owner required. Before scaling again, build a small shared multi-world CPU learning fixture using the actual intended training path, not separate successful fits or an execution-only smoke check.
8. CPU/GPU same-weight probability differences are only about 2.2e-7 / 1.34e-6 mean TV on tested examples; gradients agree closely, TF32 is off and float32 precision is `highest`. Hardware precision is not supported as the cause of the observed ~0.1–0.2 errors. This does not prove every numerical issue has been excluded.

## Isolated joint-value repair: current files and state

All repair work is isolated under `v2/results/p4/joint_value` and `v2/data/simulated/phase4/joint_value`. The preserved hybrid remains unchanged.

- `phase4_joint_value.py`: `JointValue`, currently **version 3**. Permutation-invariant joint continuation critic = converged independent stock-value bias + K times joint correction. Uses stock/coverage features, a separate long-horizon periodic phase flow, and newly added independent order-probability/discounted-order-count forecast features. Per-price zero-stock anchoring removes irrelevant exogenous price-regime constants. `score_baskets` evaluates successors without inference-time joint DP; `table_value` is the efficient small-grid evaluation helper. Version 3 features are implemented/tested but **not proven to fix shared learning**.
- `phase4_value_worlds.py`: consistent independent baseline evaluation and discounted independent order-count forecasts (`base_trips`). This scales over products independently, not a joint basket solve. Failure to converge raises explicitly.
- `phase4_value_actor.py`: `ValueTripPolicy`, currently version 2. Same four-plan whole-trip representation, augmented by joint-critic successor counterfactual features. Known immediate cash costs bypass learned corrections; identical physical successors receive identical learned corrections. No joint planning is allowed at deployed raw-actor prediction.
- `run_phase4_joint_value.py`: experimental per-world CPU fit stages `dry`, `cpu_fit`, `cpu_policy`, `cpu_control`, `cpu_lbfgs`. Four separate critic fits reached roughly 0.001–0.008 TV; separate actors around 0.001–0.011. These are not shared-model validation. `cpu_lbfgs` was added but not run.
- `phase4_cpu_value_actor.py`, `phase4_value_contract_cpu.py`: saved per-world actor checks and the corrected zero-K baseline identity checks.
- `phase4_train_joint_value.py`: shared GPU critic trainer. Generates targets by model-based maximum-entropy control in its own known simulator; independent NumPy reference labels are for assessment, not joint training. Dataset has 512 two-product + 512 three-product train worlds, 32 validation worlds per size. Uses value pretraining followed by policy cross-entropy through learned successor values. A compact physics cache has CPU forward/gradient parity checks and an explicit memory budget.
- `phase4_train_value_actor.py`: written, **not run**; requires a passing shared critic. Later raw-actor independent probability/sequence V1, final API integration and a new freeze remain to be completed.
- `tests/test_phase4_joint_value.py`: nine passing tests. Original Phase 4 tests still pass, 27 Phase 4 tests total.

**Latest broad version-2 shared critic is FAILED after baseline correction.** `v2/results/p4/joint_value/critic_validation.json` reports mean TV 0.08292394 (two products), 0.14348479 (three); setting-p95 0.18794479 / 0.23416658, against 0.03 / 0.10. These are policies induced by a learned critic, not results of training the new actor. Training examples also remain inaccurate: this is not merely held-out generalization failure.

`critic_training.pt`, `critic_best.pt`, and `critic_training_history.json` save that run. Archived v2 source/checkpoints/reports are in `revisions/value_v2`; earlier inconsistent-baseline global attempt is in `revisions/global_baseline_v1`. Current code has version-3 forecast inputs but those broad checkpoints are version 2. `upgrade_value_state` explicitly zero-pads permitted input columns and new heads to preserve old predictions; it is not a newly trained v3 checkpoint. Cached datasets have corrected v2 baseline values but may lack `base_trips` until the explicit feature migration runs. The trainer supports a documented migration that retains unchanged simulator-control targets. Check metadata/version/fingerprints before loading; do not silently use mismatched caches.

The remaining shared-network fitting bottleneck is localized but has **not** been reduced to one proven optimizer/representation cause. Do not say the baseline correction fixed it, claim all bugs are ruled out, or launch the same large run hoping it works. Test a concrete shared-learning hypothesis on CPU, then scale only a path that actually learns.

## Separate menu-interface defect to fix before market inference

The Phase 2 frozen output contains 128 resolved retail schedules with multiple breaks (118 all-unit, 10 incremental) and 9 resolved Amazon schedules with three pack options. Current Phase 4 neural contexts encode one break and two pack columns. The exact reference supports arbitrary pack lists, but two-pack and corresponding three-pack neural contexts can be identical; batching three-pack actions raises a dimension/broadcast error. The `Item` tier representation is also currently a single-break synthetic parameterization.

There is no market-to-simulator adapter or current real-market decoder fit, so this is an actual coverage/interface defect, **not evidence that running market inference silently dropped those records**. Represent variable menu schedules faithfully. Do not trim valid tiers/packs to force compatibility. Evidence: `v2/results/audit_p0_p4/market_simulator_contracts.json` and `three_pack_contract.json`.

## Runtime and practical commands

Windows PowerShell. Python: `C:\Users\jtani\miniconda3\python.exe` (CPython 3.13). DuckDB 1.4.3 is in `v2/.deps`. Torch 2.14.1+cu130 and NumPy 2.5.4 are in `v2/.deps-phase4`; `phase4_runtime.py` loads them under 3.13. GPU: RTX 4050 Laptop, 6 GB; system RAM 16 GB. Torch reads may require a scoped sandbox escalation in this app; this is an environment access issue, not a failed model. Do not reinstall dependencies or download data needlessly.

From repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_audit_cpu_tests.py --phase4
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/phase4_value_contract_cpu.py
```

Historical broad trainer command form, **not a recommendation to rerun before shared CPU learning is resolved**:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/phase4_train_joint_value.py --stage critic --settings 512 --value-steps 2000 --policy-steps 14000 --resume
```

At handoff preparation no neural training job is active. Git/LFS upload may still be active; inspect the current session/upload status. Some historical experimental manifests remain FAILED/RUNNING from stopped attempts; only explicit successful current evidence counts. `v2/scripts/verify_github_snapshot.py` checks raw LFS pointer checksums, staged source hashes, regular Git blob sizes and common credential signatures.

## What to do next, and the remaining Phase 5–6 scope

First verify the requested GitHub backup, including actual LFS objects, is complete. Then resolve shared critic/actor learning with representative CPU experiments and a concrete economic/numerical explanation, preserve exact cost identities, address full menu inputs, and pass raw whole-trip action-probability and sequence V1 on separate exact worlds without a joint planner doing the prediction. Freeze the passing decoder and document its ranges. Do not lower the gate, increase sigma or change the agreed architecture to obtain a label.

**Phase 5 has not been built.** Tasks 27–30 require exact-solver simulated recovery histories, including misspecification; a whole-history amortised variational encoder for consumption level/seasonality/shared shocks, starting stock and buyer costs/sigma; a posted-price demand equation; V2 coverage/recovery and V3 misspecification; then market fits with prior sensitivity, Phase 3 comparisons, next-year baselines, cross-year/market tests and buyer-bootstrap uncertainty. Respect the market-specific scope and actual posted-price support; do not substitute paid prices or fabricate identification where it is unavailable.

**Phase 6 has not been built.** Tasks 31–36 require the expansion/repackaging decomposition and counterfactual menus, the separate fully optimizing zero-noise buyer RL agent, seller-motive evidence, the agreed research designs and economic ablations, incidence/welfare, and a paper written only from a traceable claims register. Read the task/plan documents for exact outcomes. Report unavailable/failed empirical quantities honestly while building what the data support. Do not present a synthetic demonstration as a completed full-market empirical result.

The owner needs a working, defensible implementation, not another status-only audit. Build continuously toward that outcome, save progress and push substantive changes, keep updates concise, and leave every numerical claim linked to its run evidence.
