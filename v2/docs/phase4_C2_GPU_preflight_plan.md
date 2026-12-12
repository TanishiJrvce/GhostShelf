# Current C2 plan: evidence-selected settings, GPU preflight

Owner update12December2026 supersedes the600-second CPU rule. Shared-machine CPU timings remain measurements, without choosing/reducing history count or pair share. Head4 continues unchanged to30,000, whose final checkpoint remains its result. B, variance-component analysis, distinct-world timing and additive-pair measurements continue on CPU under the10% scheduling rule.

## History choice from the same stored gradients

All128 single-history gradients are now available. Both sizes use16 training worlds x4 histories at checkpoint15,000. The unbiased covariance-trace estimates are:

| Products | B | W | B/(B+W) | Mean-gradient norm |
| --- | ---: | ---: | ---: | ---: |
| 2 | 3429.514304 | 318.022537 | 0.915138 | 16.402358 |
| 3 | 859.254672 | 2958.575257 | 0.225064 | 12.247134 |

Three-product gradients include the existing2x aggregate factor, so their raw B/W units should not be directly compared with unscaled two-product values. Relative errors and fractions are invariant to that constant scaling.

Large-pool predicted relative RMS gradient error:

| Products | H | One world | H distinct worlds |
| --- | --- | ---: | ---: |
| 2 | 4 | 3.611492 | 1.866108 |
| 2 | 8 | 3.590977 | 1.319537 |
| 2 | 16 | 3.580675 | 0.933054 |
| 3 | 4 | 3.264946 | 2.522574 |
| 3 | 8 | 2.862563 | 1.783729 |
| 3 | 16 | 2.638458 | 1.261287 |

Proposal: **16 distinct worlds, one156-week history per world**, for each selected basket-size update. It has lower predicted averaging error than8 in both sizes (RMS ratio1/sqrt2). These are plug-in second-moment estimates from16 worlds, not a population confidence claim. The bootstrap stays diagnostic only; no finite16-world correction is used for the large-pool prediction. Posterior updates continue alternatingJ2/J3 with the existing3-product aggregate2x weight.

The8/16 sampler check confirms16 unique worlds, exactly matching first8 worlds/histories and identical NumPy RNG endpoints. No neural evaluations or optimizer updates were needed for that check. All worlds are from the existing training cache, without fresh/selection worlds entering training.

## Pair choice

The complete three-repeat matched measurements have finished; the additive variant is chosen. See phase4_C2_matched_pair_results.md. The proposal program reports a pair choice only after all three variants finish and verify finite losses, retained states/importance and declared world counts. Additive retains4K-pairs+2usage-pairs+10singles per size (22 logical candidates,16 distinct parameter worlds). Controls have14 logical candidates with12 or8 distinct worlds. CPU duration is reported but does not trigger a fallback.

The additive choice, once integrity is verified, preserves all10 singles while increasing paired response supervision. Initial loss averages over different context mixtures are reported, not treated as a generalization ranking. Full-objective weights are still set by40 frozen-initializer median gradient norms, not by these raw loss averages.

## Execution and approval boundary

The previous CPU40 source is preserved in `v2/revisions/phase4_c2_cpu_preflight_superseded_20261212.py.txt`. Active `preflight_phase4_C2_selected.py` now generates only `gpu_preflight_plan.json`; legacy CPU check/run/all calls return a held status and perform no updates.

Prepared GPU entry: `preflight_phase4_C2_gpu.py`. Its eligibility check currently returns HELD with CUDA uninitialized. It requires:

1. Head4 completion, including its final evaluation.
2. Completed, reported C1 comparison.
3. Explicit owner confirmation of the precision path, linked to the C1 decision checksum.
4. Completed matched pair evidence before applying the chosen pair configuration.

The owner explicitly confirmed the existing mixed path on12December2026. Approval is recorded in C1/owner_precision_confirmation.json with the decision checksum. The approved posterior guards are gradient relativeL2<=1e-3; loss absolute difference<=1e-4 OR relative difference<=1e-3 using abs(CPU loss), with no denominator floor. At CPU loss0 only the absolute branch permits a nonzero difference. All other guards stay unchanged; nonfinite values always stop.

The owner confirmation is recorded only after the chat approval in `C1/owner_precision_confirmation.json` (`confirmed`, `path`, `decision_sha256`, and any explicitly approved numerical-limit changes). `C1/reported.json` records `reported:true` and matching `decision_sha256`. Existing numerical limits remain defaults; the code never relaxes them itself. The confirmation file has now been created from that explicit chat approval.

Once eligible, the entry first performs a small representative CPU correctness check at the same confirmed path, including streamed-vs-existing history-gradient agreement, before any GPU computation. This is not the superseded40-update CPU preflight. GPU stages then:

- Check numerical agreement against those source-matched CPU fixtures. Save CPU/GPU losses, absolute/relative differences and gradient relativeL2 per component and basket size. Exit at REPORT_PRECISION_BEFORE_OPTIMIZER until these actual numbers are delivered to the owner and precision_reported.json records the precision-result checksum. Then resume automatically without another approval; reuse the matching completed precision check. No optimizer step, including LR0 timing, precedes this reporting boundary.
- Time three frozen-initializer updates for each basket size with8 and16 distinct posterior worlds (12 timing cases); learning rate0 measures Adam work without moving weights. Report per-component timing, memory and500/1,000/2,000-update cost projections. GPU sharing is prohibited; CPU data-job contention is disclosed in wall-clock estimates.
- Calibrate fixed global component weights from40 raw-gradient medians at checkpoint15,000, then run40 disposable GPU optimizer updates. Apply the independent5x past-median cap (window50 initialized by calibration), without global clipping. Log all cap events, raw/weighted distributions, gradient cosines and10 largest posterior losses with exact-reference uncertainty diagnostics.

History worlds are streamed, retaining the full parameter grid, full menus and uniform hidden-stock integration without loading16 compiled worlds at once. The float64 filter/adjoint stays on CPU and neural replay uses the confirmed GPU path. No AMP, horizon trimming or hidden state/candidate dropping is introduced. TheGPU5800MiB limit is a resource check, not a reason to silently reduce settings.

Every disposable update saves model/optimizer/RNG/cap state and source/config metadata. Production weights and main-run files are never written. The prepared GPU implementation has syntax/eligibility/sampler checks only so far; numerical GPU validation and all40 updates remain pending the explicit conditions above.

Full-objective production training remains unauthorized. Planned order remains head4final -> further policyKL on enlarged pool -> full-objective fine-tune from that later checkpoint. Timing/preflight copies do not launch either later training stage.
