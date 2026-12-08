# Current continuation

The owner's sigma-unit, policy-only critic test **PASSED on eight fixed training worlds**, with one shared network. Exact-reference average TV is 0.00944809, worst-world TV 0.02714282; all eight are below 0.03 after 2300 CPU updates. See [the test report](docs/phase4_sigma_policy_test.md) and `results/p4/sigma_policy_test`. No training job is active. No 512-world run or GPU training was performed for this test.

Active experimental code is `scripts/phase4_sigma_critic.py` and `scripts/run_phase4_sigma_test.py`; reloaded checkpoint verification is `scripts/verify_phase4_sigma_checkpoint.py`. Predictions use `V0 + sigma*g`, without learned horizon multipliers or a value-level training phase. Each step covers all eight worlds, equivalent to 32 balanced repeated draws; cached duplicates avoid redundant computation. The old K-scaled table helper is explicitly incompatible with this critic.

This establishes shared training fit, not unseen-world V1 or a passing compressed actor. The new checkpoint is not frozen as the completed decoder. The next build test is broader policy-only training with actual 32-world batches and held-out validation, then actor probability/sequence validation. The original failed broad run and historical limited hybrid remain preserved. No switch to conditioning on observed trips has occurred. Existing project architecture and phase boundaries still apply.

# Earlier audit and build state

# Current continuation

**Phase 4 is incomplete. No training job is active.** The owner requested a root-cause audit across Phases 0–4. See [the audit](docs/phase0_4_root_cause_audit.md) and [findings](results/audit_p0_p4/findings.json).

All raw hashes and preserved production hashes match. Full transaction lineage and Phase 2 entity/cycle accounting reconcile. Existing Phase 0–4 tests pass. No market ledgers numerically enter Phase 4 training; it is synthetic-only.

A real Phase 4 cascade was found: probability-only surrogate validation did not validate the continuation values later treated as an exact independent baseline. The isolated repair now converges independent values and passes the zero-K identity check. This does not explain or repair the main positive-K actor errors. The latest shared critic (`results/p4/joint_value/critic_validation.json`) is FAILED; the new actor trainer has not run. Critic version 3 adds forecast features but has not passed shared learning or broad training. Do not claim that these additions fixed the model.

The saved CPU accuracy fits train separate networks per world. They are not a representative accuracy dry run for one shared network across worlds. Before another substantial/GPU run, establish a shared multi-world CPU learning fixture using the intended path, including runtime/memory and actual action fit. A few finite-gradient updates do not satisfy that requirement.

The Phase 2-to-decoder interface also needs faithful support for multiple menu breaks and variable pack counts. Valid Phase 2 menus exceed the current neural schema. No market-to-simulator adapter or real-market fit exists yet; do not silently trim those menus later.

The original limited hybrid (`results/p4/run_manifest.json`, `frozen_decoder.json`) is preserved with its declared PASS_VALIDATED_DOMAIN scope. Joint planning passes without the learned actor; its pass does not complete the raw whole-trip gate. Original code/weights remain unchanged. Repair work is isolated in `scripts/phase4_joint_value.py`, `phase4_value_worlds.py`, `phase4_value_actor.py`, the joint-value runners, and `results/p4/joint_value`. Failed/revised experiments remain saved.

Phases 0–2 retain their completed artifacts. Phase 3 design version 3 has a qualified PASS: eight identified placebos do not reject zero, two are unavailable, the all-unit retail placebo is unidentified, and causal-use flags remain false. See `docs/phase3_report.md`. This does not supply blanket causal identification.

Architecture and economic sigma stay fixed. GPU use and the isolated CUDA PyTorch installation are authorized, with representative CPU runs first. Raw files and frozen menus stay unchanged. The next build objective is a passing reusable whole-trip decoder, validated against separate exact small-basket worlds without joint planning at prediction, then frozen. Phase 5 has not started and is not authorized.
