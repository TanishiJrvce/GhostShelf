# Distillation pilot — final update100

Update100 was fixed before evaluation. No intermediate pilot checkpoint was evaluated on the eight held-out worlds or canary, and none was selected using them. These worlds are held out from distillation; the original network had historical exposure to the eight original156 worlds. They are not untouched final-calibration worlds.

Three-product pooled K RMS displacement: **0.687785**, versus original400 **0.702875** (2.15% reduction). This is above0.50: the locked rule requires stopping and diagnosing; no32-world selection or extension ran. The0.25–0.50 extension condition is not met. No training objective, hyperparameter or threshold was changed after seeing the result.

Two-product mean-world K RMS displacement: **0.481113**, versus **0.505243** (-4.78%). It passes the owner no-regression ceiling0.56. This statistic matches the same four historical probe worlds, eight histories each; it is distinct from the pooled RMS used for the eight-world three-product primary metric.

Canary1740946: exact meanK **2.302665390**; neural meanK **1.64972512e-08**; signed displacement **-2.302665374**. No individual estimate is literally zero, so the specified literal-zero flag is false. Nevertheless the estimates remain extremely close to zero and fail to reproduce exact inference; a nonzero floating-point tail is not evidence of recovery. No new near-zero cutoff was added.

## Per-world three-product signed K displacement

| World | Original400 | Final100 | Final RMS displacement |
|---|---:|---:|---:|
| 1550934 | -0.312525 | -0.298578 | 0.567870 |
| 1551932 | -0.000000 | -0.000000 | 0.000000 |
| 1551933 | -0.000000 | +0.000077 | 0.000154 |
| 1550933 | +0.001590 | +0.001615 | 0.002635 |
| 1551934 | +0.024672 | +0.128198 | 0.159322 |
| 1550931 | -0.356837 | +0.277477 | 0.306760 |
| 1550932 | +0.554893 | +0.534821 | 0.895505 |
| 1551931 | +1.030244 | +1.026414 | 1.593890 |

Mean signed displacement: **+0.208753**, versus original400 **+0.117755**. The mean upward shift increased; the worst world1551931 is almost unchanged.

## Gauge-fixed supervised errors in sigma units

| Split | Current-stock ties | Accepted / attempted | G RMSE | phi RMSE |
|---|---|---:|---:|---:|
| training | tied | 480/512 | 12.9790 | 4.9667 |
| training | untied | 510/512 | 15.3904 | 1.4009 |
| heldout | tied | 123/128 | 15.8978 | 5.9582 |
| heldout | untied | 128/128 | 17.1221 | 2.7647 |

The same fixed diagnostic sampling protocol and gauge are used for training and held-out worlds. Rejected fits are counted, not replaced. Errors average state MSE within each world and weight represented worlds equally. These balanced reporting strata never changed training weights: one global supervised coefficient0.012883068269834128 and the same state coefficient apply to tied/untied training states.

Training-world errors remain large, as do held-out errors. This supports a remaining fitting/optimization problem rather than explaining the result solely as failed generalization. Held-out errors are also larger. Phi errors are higher at ties in both splits, but G errors remain substantial in untied states too: the residual is not confined to ties. These final errors alone cannot identify which optimization/input adjustment would solve it; no additional experiment or architecture change has been made.

## Recovery diagnostics on the evaluated probe sets

| Probe | Exact K RMSE | Neural K RMSE | Added MSE | Absolute added MSE | Neural coverage90 | Exact coverage90 |
|---|---:|---:|---:|---:|---:|---:|
| three_product_eight_world_probe | 0.823270 | 0.965078 | +37.42% | +0.253601 | 90.625% | 100.000% |
| two_product_four_world_probe | 0.877526 | 0.734960 | -29.85% | -0.229885 | 81.250% | 96.875% |

These are the designated pilot probe cohorts, not a new32-world selection or untouched final calibration. A lower truth-MSE on a small probe does not erase displacement from exact inference. No neural decoder is frozen or declared accepted.

All101 pilot checkpoints(update0 through100), optimizer and RNG states remain local. Exact/neural joint likelihood curves and complete per-history recovery results are retained under recovery/step_000100. pilot_train_manifest.json is the authoritative completion record. The report writer verified all13 durable world results before synchronizing the last-update progress label to COMPLETE and the evaluation counter to13/13. The former counter was only written during the first eight worlds. No evaluation metric was changed.

Sources: pilot_evaluation.json; potential_errors_step_000100.json; pilot_train_manifest.json; checkpoint and per-world recovery files. Code/text-report GitHub backup excludes local binary artifacts.
