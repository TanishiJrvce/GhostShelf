# Phase 0–4 root-cause audit

Current assessment: **Phase 4 is incomplete.** The saved small-basket hybrid works in its limited tested domain; the required reusable whole-trip actor has not passed V1. The latest shared-critic repair is also FAILED. No Phase 5 inference has started.

The audit found a real continuation-value contract failure inside Phase 4, an unrepresentative CPU accuracy test, and a separate menu-interface gap. It found no lost source rows or entity-link corruption in the checks across Phases 0–2. Phase 4 training has no numerical dependency on those market ledgers: it generates synthetic worlds and reads Phase 3 only as a readiness gate. The current synthetic fitting error therefore does not originate in market cleaning, menu estimates or the retail placebo.

## Confirmed cascade inside Phase 4

`single-product action probabilities pass → downstream assumes the returned values are accurate → values become the independent-product baseline → the joint correction cannot repair the baseline at K=0`.

`surrogate_policy` performs a fixed number of policy-evaluation/improvement steps. Its final policy is an improvement of the policy whose value it returns. A good final action distribution does not establish that these returned continuation values are accurate. Long-lived stock classes make that distinction consequential. `phase4_worlds.world` then supplies those values to the joint model without checking the stronger value contract.

In the baseline probe, the worst recorded value RMS error was 12.783668 synthetic monetary units even though its action TV was 0.013543. The repair represents joint value as an independent baseline plus K times a joint correction. At K=0 the trainable correction vanishes: an incorrect baseline creates a target the network cannot fit, regardless of training time. These are stock-dependent errors after anchoring, not harmless common value offsets. [Probe](../results/p4/joint_value/zero_K_dataset_probe.json).

The isolated repair now converges independent-product policy evaluation before consuming its values, checks convergence explicitly and retains float64 values. On 104 zero-K worlds, maximum normalized value MSE is 2.23e-14. This fixes that contract. It does **not** fix the full basket model. Exact independent values barely change the difficult positive-K examples in the earlier controlled ablations. The baseline defect must not be presented as the sole cause. [Corrected contract](../results/p4/joint_value/baseline_contract_cpu.json), [earlier ablations](../results/p4/diagnostics/root_cause.json).

## Why the basket model still fails

A shared trip cost changes the future value of all inventory jointly. A purchase can bring another product onto a visit that was already worthwhile and change the date of the next visit. Correctly charging K for today's nonempty basket does not supply this future coordination value.

The original actor starts with independent continuation values and learns per-product score corrections plus a trip correction. Its `BasketValue` class is not trained or used by the actor trainer. This is not proof that direct policy learning cannot work; it explains where the entire burden was placed. Controlled experiments localize the large error to learning shared-K behavior, including on training worlds:

| Products in difficult world | Raw actor TV | Same world, K=0 TV | Enforce equivalent-basket price identity |
|---|---:|---:|---:|
| 2 | 0.296196 | 3.42e-08 | 0.296191 |
| 3 | 0.440495 | 0.00237 | 0.440424 |

These are selected diagnostic worlds, not population averages. Correcting trip/no-trip odds alone also leaves large errors; basket contents and quantities are wrong too. Free state-specific mixtures can fit the tested difficult states closely, so a gross four-plan ceiling is not established. Global feature expressiveness and optimization remain possible contributors. [Controlled diagnosis](../results/p4/diagnostics/root_cause.json), [mechanisms](../results/p4/diagnostics/mechanisms.json).

The latest shared-critic repair fails even after independent-baseline correction:

| Model/evaluation | Two-product mean TV | Three-product mean TV |
|---|---:|---:|
| Original raw actor | 0.138819 | 0.201524 |
| Shared-critic repair | 0.082924 | 0.143485 |
| Mean-TV gate | 0.03 | 0.03 |

The repair rows measure a policy induced directly by the learned critic, before training the new compressed actor; the two rows are different model stages and test sets, not a controlled improvement comparison. Each repair group has 32 held-out settings. Its setting-p95 errors are 0.187945 and 0.234167, against 0.10. The new actor trainer has not run because its critic prerequisite fails. [Failed repair](../results/p4/joint_value/critic_validation.json).

Discounting at beta=0.999 gives a long horizon. Discrete quantities and deterministic usage can preserve inventory phases for a long time; small probability errors in rare phase-changing actions can change future costs substantially. A small Bellman residual or average value loss is therefore insufficient evidence of action accuracy. This is a conditioning mechanism found in CPU experiments, not evidence that the economic model must change.

The remaining shared-network fitting bottleneck is localized but **not fully explained by one proven optimizer or representation defect**. Claims that a longer run, another feature, or the corrected baseline alone will solve it would go beyond the evidence. Forecast features were added in critic version 3 but have not passed a shared learning test or broad training.

## Build instructions that were not met

The CPU `cpu_control` loop instantiates a new `JointValue` inside each world iteration. Those successful fits show that separate networks can learn separate tiny problems. GPU training instead fits one network across buyers, menu types and basket sizes. Its preflight takes only a few updates on one world and checks execution, gradients, runtime and memory. It does not demonstrate learning the intended shared mapping.

Treating the separate-world fits as the representative accuracy dry run did not meet the owner's instruction. I should have caught this before scaling. A shared multi-world CPU learning fixture using the actual training path must establish training fit before another substantial run. A finite-gradient smoke test cannot stand in for it. [CPU runner](../scripts/run_phase4_joint_value.py), [GPU prerequisite and preflight](../scripts/phase4_train_joint_value.py), [owner's rule](working_principles.md#9-owner-clarification-first-principles-design-and-cpu-dry-runs).

The earlier hybrid passes by running small-basket joint planning to convergence, and the diagnostics reproduce that answer without the learned actor. That validates the planner, not the reusable policy required by Task 25. The old `PASS_VALIDATED_DOMAIN` manifest explicitly discloses failed scalable accuracy, but it must not be used as overall Phase 4 completion. The saved actor header's `v1_passed=True` refers to its planner-assisted configuration and is too ambiguous for raw-actor promotion. Historical artifacts are preserved; current build status now states INCOMPLETE.

The original action residual also permits learned changes to the known cash-price odds of pack compositions with identical physical successors. Its controlled correction barely improves the difficult worlds, so this is a separate structural defect rather than the main explanation. The isolated new actor parameterization preserves that identity; it still requires successful shared training and raw V1.

## Phases 0–3: integrity, lineage and qualifications

All 10 raw-file checksums match both the checksum manifest and the original inventory. Recorded production source hashes and input metadata match for Phases 0–4. The frozen menu hash and original decoder implementation/weight hashes also match. [Integrity evidence](../results/audit_p0_p4/integrity.json).

Every source row in 28 transaction streams appears exactly once in the union of retained and set-aside rows, with contiguous source-row coverage. The totals are 17,407,768 source rows, 15,831,702 retained purchase lines and 1,576,066 explicitly set aside. Set-aside records include documented repeats, returns and unusable lines; full source-row coverage is not a claim that economic duplicates should remain purchases.

| Market | Retained purchases | Set aside | Phase 2 unique line links |
|---|---:|---:|---:|
| iowa | 12,898,264 | 1,522,870 | 12,898,264 |
| online_retail_ii | 1,015,148 | 52,223 | 1,015,148 |
| amazon | 1,849,744 | 973 | 1,849,744 |
| austin | 68,546 | 0 | 68,546 |

Bidirectional ledger/entity joins find no missing or extra links. Cycle source-line totals reconcile, and no next-order gaps are nonpositive. Audited Amazon family/product and survey/buyer keys are unique, so those joins do not fan out. [Lineage and accounting](../results/audit_p0_p4/lineage_and_accounting.json).

Apparent discrepancies were reconciled rather than suppressed: Amazon listing counts become documented physical family units and match the cycle totals exactly; Austin zero quantity/price pairs with positive amounts remain purchases with missing physical units and flags. The Austin relative-money exceptions are all within half a cent. Unknown buyers remain explicit. Posted-price fields were not filled with paid prices. These facts do not establish that every institutional interpretation is proven; Phase 0's documented unconfirmed facts remain qualified. [Contract accounting](../results/audit_p0_p4/market_simulator_contracts.json).

Phase 1 is descriptive and supplies no numerical training inputs to the decoder. Phase 2 preserves its unresolved-menu flags. Phase 3's corrected identified placebo families do not reject zero, but the all-unit retail placebo is unidentified and causal-use flags remain false. Full menu/encoder estimation uncertainty has not been propagated. A Phase 3 PASS applies to those stated tests and is not blanket causal identification. None of these qualifications numerically cause the synthetic Phase 4 fitting error. [Phase 3 report](phase3_report.md), [training dependency graph](../results/audit_p0_p4/training_dependency_graph.json).

## Real menu coverage gap that would matter downstream

The frozen Phase 2 output contains 128 resolved retail schedules with multiple breaks and 9 resolved Amazon schedules with more than two pack options. The Phase 4 neural context has one break and two pack columns. The exact reference supports three-pack actions, but a reproduced three-pack case has the same neural context as its two-pack counterpart and fails neural batch construction: `could not broadcast input array from shape (7,3) into shape (7,2)`.

There is no market-to-simulator adapter or current real-data fit, so this reproduces an unsupported interface, not observed deletion of market records. Full menu schedules must be represented faithfully before real-market inference; dropping extra breaks or packs would change buyer incentives and violate the project instructions. [Menu inventory](../results/audit_p0_p4/market_simulator_contracts.json), [minimal reproduction](../results/audit_p0_p4/three_pack_contract.json).

## Numerical and test evidence

The 78 existing Phase 0–4 fixture tests pass, including the new joint-value tests. These check specific properties, not shared-model learnability or complete research validity. Saved-model CPU/GPU parity has maximum mean policy TV 1.34e-06 across the tested examples, far below the failed model errors. Gradients also agree closely. This comparison used no optimizer steps or parameter updates. Hardware precision is not supported as the explanation in these examples. [Test records](../results/audit_p0_p4/tests/phase0_3_tests.json), [Phase 4 tests](../results/audit_p0_p4/tests/phase4_tests.json), [numeric parity](../results/audit_p0_p4/cpu_gpu_numeric_parity.json).

The audit did not rerun every full phase or externally reverify institutional legal facts. It checked current saved artifacts, full transaction lineage, code dependencies, domain fixtures and targeted numerical counterexamples. No raw files, original decoder weights or frozen market schedules were rewritten. Stopped/failed experimental manifests and revisions remain visible; none count as successful validations.

## Required continuation

Keep the agreed architecture, costs, economic noise and V1 gate. First establish a shared multi-world CPU learning run that uses the actual intended training path and measures both action accuracy and runtime/memory. Diagnose any failed training fit there before scaling. Retain the corrected independent-value contract and exact known-cost identities. Represent variable menu breaks and pack options faithfully rather than trimming valid Phase 2 schedules. Then train the shared critic and compressed whole-trip actor, validate raw probabilities and sequences on separate exact worlds, and freeze only the passing raw decoder. Joint planning remains a reference/diagnostic for this gate. Phase 5 remains unstarted.

The current failure is an explicit failed accuracy result, not an unexplained connection error. Reconnecting or repeating the same GPU training cannot correct these build contracts.
