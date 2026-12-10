# Projection-distillation pilot — owner authorized

## Global supervised weight and tied-state reporting — before pilot training

The initial gradient calibration fixes ONE global supervised coefficient at
0.012883068269834128. The policy-objective gradient norm is1.2877867697955574;
the raw gauge-fixed supervised gradient norm is99.9596325054744. Their ratio
sets the coefficient, giving a weighted supervised norm equal to the policy
norm. Calibration uses one accepted positive-K state per each of32 training
worlds; training samples include K0. The coefficient stays fixed throughout
the pilot. These are actor coupling/conditioning parameters; no value-level
network is trained.

Every sampled supervised state has the same1/32 coefficient, regardless of
CURRENT-stock ties. The tie flag is calculated after sampling and is used
only for reporting. Existing target-quality rejection is the only eligibility
mask for this term; it does not remove anything from policy or posterior losses.
The CPU/GPU preflights explicitly record `tied_and_untied_weights_identical`.

The CPU gradient dry run passed in93.999s overall, with71.347s for its full
three-product joint-loss update and1229MiB peak process memory. GPU gradient
dry runs passed:10.551s for the two-product update and48.147s for three
products,272.999MiB peak allocated /356MiB reserved GPU memory,1985MiB peak
process memory. These timings include loss/gradient evaluation, not Adam or
checkpoint I/O. Supervised CPU/GPU loss absolute difference4.16132e-6 and
gradient relative difference1.64778e-7 pass the preregistered preflight bounds.
The two full156 three-product history KL differences are2.43997e-7 and
1.81723e-6. Float64 filters/likelihoods, highest FP32 matmul precision and no
AMP remain in force. These are implementation checks, not recovery results.

`phase4_distillation_evaluation.py` pins16 attempted states per current-stock
tie stratum per world, for all32 training and8 held-out worlds. Candidate and
price draws are uniform; stocks are uniform within the requested stratum.
Sampling is identical for both splits and fixed before training. These
reporting strata DO NOT alter the training sampler or loss. Quality-rejected
attempts are counted, never replaced; missing strata are explicitly counted.
Each report gives G RMSE and phi RMSE in sigma units separately for tied and
untied states, accepted/rejected denominators, per-world MSE and an equally
weighted aggregate across represented worlds. The locked decision rule is
included in the same JSON report. This finite state sample is a diagnostic,
not an estimate over all feasible states or a new acceptance gate.

The short pilot budget is fixed at100 updates BEFORE post-training recovery.
Warm start is original400, fresh Adam(lr1e-4), clipping norm10, unchanged
policy/matched-pair and terminal full156 posterior-KL losses. The existing
three-product history schedule averages two worlds at aggregate weight2;
the two-product schedule uses one world at weight1. Four updates per basket
size alternate. The matched-K penalty remains every25 updates. Refresh the
policy pool after100 updates, beginning with fresh block4. Save actor,
optimizer and all RNG states after every completed update in this isolated
directory. An additional CPU test exercises the actual Adam update and
checkpoint roundtrip. The measured GPU gradient costs suggest roughly50
minutes for100 updates, excluding pool preparation, checkpoint overhead,
the scheduled penalty and final recovery/selection. No previous GPU run is
resumed. After100 updates, evaluate all8 excluded worlds and the canary,
report the four tied/untied error strata, then apply the locked owner rule
above without changing its thresholds.

Owner additions recorded before training: the designated result is the FINAL
update100 checkpoint. Neither the eight held-out worlds nor the canary is
evaluated on intermediate pilot checkpoints, or used to choose between them.
The reporting-only free targets were prepared before training, but there is
no update0 network evaluation on these worlds. Update100 reports also include
the SAME four two-product held-out probe worlds, eight histories each, compared
with original400 mean-world K RMS displacement0.505242997664712. Report failure
above the owner's approximate0.56 ceiling and give the fractional change;
the unrounded10%-increase reference is0.5557672974311832. This is a separate
no-regression check even if three products improve. Use the historical mean
of per-world RMS statistic, rather than silently substituting pooled RMS.

If update100 has0.25<d<=0.50, the already-required32-world selection is still
reported. The owner also authorizes an extension FROM that saved pilot state,
including Adam and all RNG states. Announce the extra updates and measured
time estimate before resuming; do not warm-start original400 again. Keep the
update100 result intact and label any extension result separately. The
trainer accepts an explicitly announced `--target-updates` with `--resume`
only after the update100 result qualifies. No extension budget has yet been
chosen. The original decision-rule JSON and its thresholds are unchanged.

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
