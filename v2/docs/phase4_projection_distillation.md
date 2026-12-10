# Projection-distillation pilot — owner authorized

## LOCKED owner evaluation rule — recorded10 December2026,10:07:31 IST

Recorded before distillation training or post-distillation evaluation. Authoritative machine-readable copy: `results/p4/projection_distillation/evaluation_decision_rule.json`. Do not revise after seeing results. This supersedes the earlier generic phrase "substantial improvement" below.

Primary metric d is pooled K RMS displacement from exact inference over32 histories: the same4 full156-week histories in each of1550931–1550934 and1551931–1551934. Owner baselines: step400 network0.703; free fit approximately0.002–0.003. Measured baselines are network0.702875254, free earliest0.003493044, free second0.001610809.

| Locked condition | Classification | Action |
|---|---|---|
| d<=0.25 | Consistent with the10% gate | Run full32-world selection |
| 0.25<d<=0.50 | Partial improvement | Still run full32-world selection; report not expected to pass |
| d>0.50 | No meaningful gain | Do not run selection. Report per-world displacement and supervised training-vs-held-out G/phi errors to distinguish underfitting from generalisation failure. |

Secondary checks in EVERY case:

1. Canary1740946, excluded from training: K inference on its8 histories, each estimate and mean compared with exact2.302665. Any estimate exactly0 is a failure, regardless of d. Use literal equality; do not invent a near-zero acceptance cutoff. Running a selection for a low-d model does not erase canary failure.
2. Signed bias on each of the8 worlds and their mean, checking whether upward bias remains.
3. Gauge-fixed supervised G/phi error in sigma units on training versus the8 held-out worlds, reporting denominators and rejected fits.

Owner rationale: exact three-product MSE approximately0.55,10% approximately0.055, sqrt approximately0.23; operational cutoff fixed at0.25. These are selection-trigger rules; the actual unchanged added-MSE/coverage gate must still be measured. Displacement squared alone is not guaranteed equal to added estimation MSE because a cross term can contribute. The8 worlds are held out from distillation, but were historically seen by the warm-start model; they are not untouched final calibration.

## Required reports before GPU training

The unchanged full2a build continues. `report_phase4_distillation_rejections.py --wait` waits for COMPLETE, then reads the target database without modifying it. It reports rejection counts/fractions by world, candidate-K bin(0,0<K<=1,1<K<=2,K>2), current-stock earliest-runout tie, price regime and their cross-tabulation. Worlds strictly above5% rejection are flagged. Since a fit covers an entire basket distribution, post-order ties are not a single binary fit label: a separate exact-policy-weighted tied/untied report uses fractional fit equivalents. These exact-policy tie weights are computed after2a at below-normal CPU priority, preserving the running builder's timing.

`conditioning_exact_solver_cpu.json` records independent exact-solver checks on two worlds at below-normal priority and one CPU thread. `world_exclusion_check.json` verifies the32 training world IDs have empty intersections with all8 evaluation and32 selection world IDs. The hard readiness check in `phase4_distillation_readiness.py` prohibits GPU training until these reports and checks pass.

Projection rejection controls only the supervised G/phi term. The existing policy-agreement and posterior-KL data paths do not consult projection eligibility and must continue training on those states/histories. `supervised_or_zero` implements this narrow mask; it does not filter or replace policy/history inputs. A unit check verifies rejected-target supervision is zero while policy/history gradients remain unchanged. Sampling only accepted supervision targets is permitted; excluding rejected states from other losses is not.

Previous GPU runs must not resume. Keep original400 and second300 unchanged; the new pilot alone may use GPU after CPU checks. Canary projection recovery is complete at results/p4/canary_free_projection400: earliest+phi signed displacement+0.000170155, second-runout+phi−0.000001252, network−2.302665281 on the same8 full histories. These are state-specific oracle diagnostics, not a neural recovery pass; residuals/cycle limits remain recorded.

## Targets and gauge, fixed before generation

Generate targets only for32 three-product training worlds, selected deterministically from the existing training cache before looking at target errors. Exclude1550931–1550934,1551931–1551934 and every selection/final world. Cover the full K×consumption grids and document sampled state support. No validation-history target may enter training.

Target energies are in sigma units, the negative of the fitted IPF logit potentials. For each state/candidate and each feasible earliest minimum, centre each product's phi uniformly over its distinct feasible own-cover categories. Absorb those constants into G, then subtract G at the largest feasible minimum. This leaves the policy unchanged up to one global log-normalizer. Centre network predictions by the same convention before computing supervised loss; comparing raw unidentifiable potentials is invalid. Complete product-separable feasibility is essential to this convention. Save feasible category masks, gauge-fixed targets, exact economic state inputs, solver hashes and residuals.

Target-quality requirements, separate from recovery gate: maximum absolute marginal residual<=1e-8 AND maximum log-marginal residual<=1e-5. Reject and count a fit failing either requirement (including cycle-limit failures); never drop or prune menu actions. Report rejection by world, K, usage and state/price so target filtering cannot silently narrow training coverage. K0 target is exactly zero and has its independent-limit precision check. Timings and accepted/rejected counts must be reported at2a before GPU training.

## Conditioning and training contract

Expose exact independent single-product reorder probability, state-conditional expected weeks through the next reorder, and current stock/usage cover as per-product inputs to G/phi conditioning. Specify hitting-time convention and solve it from the existing single-product policy; do not substitute1/order probability for a state-dependent cycle calculation. Existing features already contain an independent reorder-probability summary, so the direct per-product phi path and the additional cycle clock must be explicit. K0 identity, physical-pack odds, full menus and money/sigma scaling remain exact.

Warm-start original400. New conditioning paths must initially preserve its outputs. Fit the gauge-fixed potential loss alongside existing policy agreement and terminal joint-posterior KL. Choose the supervised coefficient from the initial coupling-parameter gradient norm relative to policy loss; record both norms and the resulting coefficient before training. Check CPU first, then GPU alone with precision/runtime/memory preflight. All target/probe/selection worlds remain disjoint. Evaluate the excluded8 original156 worlds after a short run and compare pooled K RMS displacement to0.702875 and their free-projection results. Report2d before extending; a substantial improvement triggers the unchanged32-world selection. No primary gate revision.
