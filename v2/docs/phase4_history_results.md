# History-training and runout-extension results, 9 December 2026

Both actor families remain active. No final calibration cohort was used in these new experiments and neither decoder is frozen.

## Small history-learning fixtures

Equal 20-update budgets per actor; four independent validation histories within each of two economic settings (one per basket size). These are learning demonstrations, not independent-world recovery certification.

| Products | Actor | K RMS displacement versus exact, before | After |
|---|---|---:|---:|
| 2 | Runout | 0.35034 | 0.08142 |
| 2 | Sequential | 0.33234 | 0.11003 |
| 3 | Runout | 0.17943 | 0.14744 |
| 3 | Sequential | 0.24427 | 0.12906 |

For the two-product fixture, mean signed K displacement shrank +0.30903 -> +0.02328 (runout) and +0.29636 -> +0.04705 (sequential). Both resulting average interval widths equal the exact 0.375, using the unchanged posterior/credible-interval rule. Four histories cannot certify coverage.

## Controlled fresh-world pilot

20 updates per actor across two fresh blocks; 32 policy worlds per update, eight explicitly paired, 32 state draws/world, exact 70/30 stationary/uniform weighting. Both use identical worlds, histories and sampled states. Full joint history grids and filtered beliefs are supervised. Four separate selection worlds have eight histories each. This is checkpoint selection, not the final primary-gate cohort.

| Actor | Products | Exact K RMSE | Selected neural K RMSE | Neural 90% coverage | Absolute added K MSE |
|---|---:|---:|---:|---:|---:|
| Runout | 2 | 1.14852 | 1.55652 | 50% | 1.10364 |
| Runout | 3 | 0.02843 | 0.99559 | 50% | 0.99039 |
| Sequential | 2 | 1.14852 | 1.79113 | 50% | 1.88905 |
| Sequential | 3 | 0.02843 | 0.29743 | 100% | 0.08765 |

Runout selected step 10; its displacement selection score improved 0.110503 -> 0.110073. Sequential selected step 0 because both trained checkpoints were worse (step20 score 0.083472 versus initial 0.082074). Training alone does not force selection of a worse model. Neither selected actor satisfies the joint MSE/coverage requirements on this small selection cohort. The near-zero exact MSE on the three-product selection settings makes percentage increases very large; absolute errors above retain the scale. This is not a reason to excuse the neural displacement. The pilot took 1136.3 seconds and 1752 MB peak CPU memory.

Evidence: `results/p4/history_stream_v1/selection_summary.json` retains all per-world signed displacements, widths, MSE and coverage, with selected best and latest/optimizer checkpoints. The small pilot does not establish that larger-budget history training is sufficient or ineffective.

## Requested per-product runout term

`phase4_runout_product.py` implements G(minimum cover) plus per-product phi(own cover, minimum cover), in sigma units. Zero phi reproduces the saved runout actor. It is separate from the objective-only pilot above.

Brute-force CPU checks on two/three products with two-break schedules and three pack listings passed: maximum normalization error 3.56e-15, independent-limit error 4.45e-16 and pack-odds error 1.43e-14. Finite gradients and sampler output shapes passed.

Free state-specific capacity projections on the original eight TRAINING fixtures give worst feasible mean TV 0.000136. On the formerly hardest fixture, earliest-only's certified minimum TV is 0.097658, versus a feasible product-phi projection TV of 0.00000832. This is a material representational improvement, not a trained-neural result. IPF residuals/cycle limits are reported; phi errors are feasible upper bounds, not certified minimum errors. Total normalizer work depends on threshold support and menu sizes; linear-in-products work per threshold is not an unconditional O(J) runtime claim.

The neural fitting path passed CPU and GPU preflights after correcting a collator device-boundary mismatch (failure retained). GPU probe: 4.85 seconds including setup/two updates, 716.6 MB allocated / 948 MB reserved. The full eight-world neural fit has not started at this checkpoint.

## Parameter response and input contract

Exact discounted-trip response was non-increasing in K on the fixed test grids. The saved sequential actor had one increase of 0.01225; saved runout had none. This does not justify constraining each state's immediate trip probability or a finite year's trip count. The discounted-trip loss's gradient matches finite differences to 1.25e-12 and NumPy reference to 8.78e-15; it is implemented but not yet used by the completed objective-only pilot.

A staged sequential input adapter converts the remaining K/mean-price coordinate before the learned layer so learned K inputs use K/sigma. It retains checkpoint shapes and passes K=0/30 equivalent-pack checks at errors <=2.34e-14. This staged variant is not used by the completed pilot.
