# Step400: diagnostic, outside original design

Raw curves were absent. This is the approved single-split fallback, not four-fold cross-fitting. Tune tau on24 worlds (12 per basket size); evaluate on8 excluded probe worlds (4 per size,8 histories each). Those probe worlds were used in earlier checkpoint selection, so they are held out only from tau fitting, not untouched final calibration.

Tempering applies to the consumption-marginal K likelihood, with the original uniform K prior unchanged. The hidden-starting-stock sum and full156-week histories are unchanged. Tau is selected only by closest mean interval width on the tuning worlds; ties favor the largest tau. No gate, decoder or training configuration is changed.

| Products | tau | Coverage before → after | Added MSE before → after | Absolute added MSE before → after | Width before → after | Exact width |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 0.8 | 78.12% → 93.75% | -34.06% → -31.68% | -0.262296 → -0.243957 | 1.234375 → 1.453125 | 1.718750 |
| 3 | 0.4 | 71.88% → 71.88% | 470.57% → 454.04% | 3.547100 → 3.422451 | 0.843750 → 1.156250 | 2.093750 |

## K=0 attraction — diagnostic, outside original design

Per-world posterior means and masses below are averages over8 separately inferred histories; per-history values are preserved in K0_attraction.json. Flag: mean neural mass atK0 >0.5 and exact mass <0.1. The four probe worlds are a subset of the sixteen selection worlds, not additional independent worlds. Net added-MSE shares retain negative contributions from worlds where the decoder improves error; positive-excess shares are reported separately.

- selection: 1/16 flagged; share of net added MSE 62.04%; share of positive world excess 60.96%.
- excluded_probe_subset: 1/4 flagged; share of net added MSE 92.19%; share of positive world excess 92.19%.

| World seed | Probe subset | Exact mean K | Neural mean K | Neural mass K0 | Exact mass K0 | Flag |
|---|---|---:|---:|---:|---:|---|
| 1740946 | True | 2.302665 | 0.000000 | 1.000000 | 0.000003 | True |
| 1740933 | True | 2.819943 | 2.417522 | 0.000000 | 0.000000 | False |
| 1740934 | False | 2.337843 | 2.239029 | 0.000000 | 0.000000 | False |
| 1740936 | False | 2.272929 | 2.211473 | 0.015387 | 0.000018 | False |
| 1740939 | False | 0.000014 | 0.000000 | 1.000000 | 0.999973 | False |
| 1740932 | True | 0.000000 | 0.000000 | 1.000000 | 1.000000 | False |
| 1740942 | False | 0.000000 | 0.000000 | 1.000000 | 1.000000 | False |
| 1740937 | False | 0.000000 | 0.000000 | 1.000000 | 1.000000 | False |
| 1740938 | False | 2.222252 | 2.301819 | 0.256901 | 0.011389 | False |
| 1740940 | False | 2.062015 | 2.158792 | 0.000000 | 0.000000 | False |
| 1740943 | False | 2.271288 | 2.449333 | 0.000000 | 0.000000 | False |
| 1740945 | False | 2.441753 | 2.643606 | 0.000000 | 0.000000 | False |
| 1740935 | False | 0.000000 | 0.226179 | 0.702746 | 1.000000 | False |
| 1740941 | False | 2.582244 | 3.067301 | 0.000000 | 0.000000 | False |
| 1740944 | False | 2.286594 | 2.937406 | 0.000007 | 0.000000 | False |
| 1740931 | True | 2.749878 | 3.738311 | 0.000000 | 0.000000 | False |

Baseline CPU re-evaluation versus saved GPU selection metrics:

- {"recomputed_coverage": 0.8515625, "saved_coverage": 0.8515625, "recomputed_neural_RMSE": 0.9042842109499275, "saved_neural_RMSE": 0.9042841615629819}
- {"recomputed_coverage": 0.8125, "saved_coverage": 0.8125, "recomputed_neural_RMSE": 1.3661994114920517, "saved_neural_RMSE": 1.366199431874549}
