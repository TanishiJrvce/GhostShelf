# Step400 seen bias and training distance — diagnostic, outside original design

CPU only. No training, architecture, objective, hyperparameter or gate change. Posterior means below average the separately inferred histories:4 histories for each of8 original156 worlds;8 histories for each of16 selection worlds. Positive-K means true simulated K>0; overestimation primarily means neural posterior mean greater than exact posterior mean, with1e-8 roundoff-only sign tolerance. Counts versus truth are supplied separately.

| Set | Worlds | Positive-K worlds overestimated vs exact | Mean signed neural−exact bias, all worlds | Mean signed bias, positive-K worlds |
|---|---:|---:|---:|---:|
| original156 seen | 8 | 4/7 | +0.117755 | +0.134577 |
| selection | 16 | 7/11 | +0.002585 | -0.016801 |

## Per-world K results — diagnostic, outside original design


### seen

| Seed | True K | Exact mean K | Neural mean K | Signed displacement |
|---|---:|---:|---:|---:|
| 1550931 | 4.0 | 2.763401 | 2.406564 | -0.356837 |
| 1550932 | 3.0 | 2.273719 | 2.828612 | +0.554893 |
| 1550933 | 1.0 | 1.000000 | 1.001591 | +0.001590 |
| 1550934 | 2.0 | 2.820472 | 2.507947 | -0.312525 |
| 1551931 | 1.5 | 2.112578 | 3.142822 | +1.030244 |
| 1551932 | 0.0 | 0.000000 | 0.000000 | -0.000000 |
| 1551933 | 0.5 | 0.500000 | 0.500000 | -0.000000 |
| 1551934 | 1.0 | 2.102414 | 2.127086 | +0.024672 |

### selection

| Seed | True K | Exact mean K | Neural mean K | Signed displacement |
|---|---:|---:|---:|---:|
| 1740931 | 3.0 | 2.749878 | 3.738311 | +0.988434 |
| 1740932 | 0.0 | 0.000000 | 0.000000 | -0.000000 |
| 1740933 | 3.0 | 2.819943 | 2.417522 | -0.402420 |
| 1740934 | 2.5 | 2.337843 | 2.239029 | -0.098814 |
| 1740935 | 0.0 | 0.000000 | 0.226179 | +0.226178 |
| 1740936 | 3.5 | 2.272929 | 2.211473 | -0.061455 |
| 1740937 | 0.0 | 0.000000 | 0.000000 | +0.000000 |
| 1740938 | 2.5 | 2.222252 | 2.301819 | +0.079567 |
| 1740939 | 0.0 | 0.000014 | 0.000000 | -0.000014 |
| 1740940 | 1.0 | 2.062015 | 2.158792 | +0.096776 |
| 1740941 | 2.0 | 2.582244 | 3.067301 | +0.485057 |
| 1740942 | 0.0 | 0.000000 | 0.000000 | +0.000000 |
| 1740943 | 2.0 | 2.271288 | 2.449333 | +0.178045 |
| 1740944 | 1.5 | 2.286594 | 2.937406 | +0.650812 |
| 1740945 | 3.5 | 2.441753 | 2.643606 | +0.201853 |
| 1740946 | 4.0 | 2.302665 | 0.000000 | -2.302665 |

## Training-distance results — diagnostic, outside original design

Primary reference:8 original156 worlds plus102 distinct economic worlds actually exposed in history supervision by checkpoint400 (110 total). Secondary reference:original8 only. This is history-supervision coverage, not all fresh policy-training worlds. Compact-cache primitive metadata was reconstructed from its deterministic generator and checked against the cached complete cash menus.

Continuous capacities, usages, line/holding/shortage costs, quantum/order multiple, three posted prices, complete tier/pack parameters, shared K, sigma, beta and all nine price-transition probabilities use training-only population standard deviations. Per-product statistics pool all training products. Menu-type one-hot coordinates retain unit scale. Constant continuous dimensions contribute zero only when matching; mismatches are flagged out of support. Tier/pack padding sets schema only; no selection values fit means or scales.

Pairwise Euclidean distance minimizes over all6 product permutations. The world score is the mean distance to its nearest5 training worlds. Rank1 means closest. Primary error is absolute world-mean signed K displacement; an RMS-per-history sensitivity is also reported. All scalings and five neighbor IDs/distances are in distances.json.

| Reference | Spearman rho, absolute mean displacement | p | Canary rank (closest=1) | Canary mean5NN distance |
|---|---:|---:|---:|---:|
| original156_plus_actually_exposed_history_worlds | 0.017647 | 0.948280 | 6.0/16 | 7.356648 |
| original156_only | -0.002941 | 0.991375 | 5.0/16 | 10.516052 |

RMS-per-history sensitivity: {"original156_plus_actually_exposed_history_worlds": {"spearman_rho_RMS": -0.22352941176470587, "p": 0.40529834728275926}, "original156_only": {"spearman_rho_RMS": -0.19117647058823528, "p": 0.47816401281702847}}

Interpretation: errors already exist on seen worlds, including a+1.030 K displacement. Parameter distance shows essentially no association with the magnitude of world-mean displacement in these16 selection worlds. The canary is not a parameter-distance outlier under either reference set. This does not support a simple far-from-training-primitives explanation. It does not establish the mechanism of failure or rule out poor coverage of particular stock states, basket compositions or histories. No model change follows automatically from this diagnostic.

### Selection-world distance table: original156_plus_actually_exposed_history_worlds

| Seed | Distance rank | Mean5NN distance | Absolute K displacement |
|---|---:|---:|---:|
| 1740938 | 1.0 | 6.820950 | 0.079567 |
| 1740943 | 2.0 | 6.824954 | 0.178045 |
| 1740932 | 3.0 | 7.230040 | 0.000000 |
| 1740944 | 4.0 | 7.298363 | 0.650812 |
| 1740931 | 5.0 | 7.306698 | 0.988434 |
| 1740946 | 6.0 | 7.356648 | 2.302665 |
| 1740939 | 7.0 | 7.416187 | 0.000014 |
| 1740936 | 8.0 | 7.646921 | 0.061455 |
| 1740945 | 9.0 | 7.806437 | 0.201853 |
| 1740942 | 10.0 | 8.391692 | 0.000000 |
| 1740934 | 11.0 | 9.237109 | 0.098814 |
| 1740941 | 12.0 | 9.422386 | 0.485057 |
| 1740937 | 13.0 | 9.545864 | 0.000000 |
| 1740940 | 14.0 | 9.934869 | 0.096776 |
| 1740933 | 15.0 | 10.781827 | 0.402420 |
| 1740935 | 16.0 | 17.208335 | 0.226178 |

### Selection-world distance table: original156_only

| Seed | Distance rank | Mean5NN distance | Absolute K displacement |
|---|---:|---:|---:|
| 1740938 | 1.0 | 9.996119 | 0.079567 |
| 1740945 | 2.0 | 10.154929 | 0.201853 |
| 1740932 | 3.0 | 10.281219 | 0.000000 |
| 1740931 | 4.0 | 10.455724 | 0.988434 |
| 1740946 | 5.0 | 10.516052 | 2.302665 |
| 1740943 | 6.0 | 10.727937 | 0.178045 |
| 1740939 | 7.0 | 10.865274 | 0.000014 |
| 1740936 | 8.0 | 11.294672 | 0.061455 |
| 1740941 | 9.0 | 13.900937 | 0.485057 |
| 1740944 | 10.0 | 14.444128 | 0.650812 |
| 1740937 | 11.0 | 16.053025 | 0.000000 |
| 1740942 | 12.0 | 17.268236 | 0.000000 |
| 1740940 | 13.0 | 18.440557 | 0.096776 |
| 1740934 | 14.0 | 18.804426 | 0.098814 |
| 1740933 | 15.0 | 22.192804 | 0.402420 |
| 1740935 | 16.0 | 29.339161 | 0.226178 |
