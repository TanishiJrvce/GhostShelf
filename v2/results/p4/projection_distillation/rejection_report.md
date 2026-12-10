# Projection target rejection report

Completed fits: 840861.

Whole-state ties use pre-order cover. Post-order ties vary by basket and are reported as exact-policy-weighted fit equivalents; the two analyses are distinct.

| Breakdown | Fits | Rejected | Rejected fraction |
|---|---:|---:|---:|
| ['all'] | 840861 | 5894 | 0.70% |
| ['world', 3540664] | 21870 | 197 | 0.90% |
| ['K_bin', 'K=0'] | 93429 | 0 | 0.00% |
| ['current_tie', True] | 116424 | 4565 | 3.92% |
| ['price', 0] | 280287 | 1863 | 0.66% |
| ['current_tie', False] | 724437 | 1329 | 0.18% |
| ['price', 1] | 280287 | 1953 | 0.70% |
| ['price', 2] | 280287 | 2078 | 0.74% |
| ['K_bin', '1<K<=2'] | 186858 | 1329 | 0.71% |
| ['world', 3540694] | 9450 | 0 | 0.00% |
| ['K_bin', '0<K<=1'] | 186858 | 1043 | 0.56% |
| ['K_bin', 'K>2'] | 373716 | 3522 | 0.94% |
| ['world', 3540747] | 12150 | 233 | 1.92% |
| ['world', 3540708] | 6750 | 42 | 0.62% |
| ['world', 3540679] | 17010 | 96 | 0.56% |
| ['world', 3540659] | 17010 | 49 | 0.29% |
| ['world', 3540736] | 13230 | 285 | 2.15% |
| ['world', 3540720] | 17010 | 125 | 0.73% |
| ['world', 3540678] | 9450 | 97 | 1.03% |
| ['world', 3540643] | 78732 | 163 | 0.21% |
| ['world', 3540704] | 47628 | 137 | 0.29% |
| ['world', 3540677] | 13230 | 0 | 0.00% |
| ['world', 3540638] | 45927 | 57 | 0.12% |
| ['world', 3540652] | 61236 | 1900 | 3.10% |
| ['world', 3540737] | 45927 | 186 | 0.40% |
| ['world', 3540650] | 34020 | 196 | 0.58% |
| ['world', 3540680] | 34020 | 151 | 0.44% |
| ['world', 3540660] | 25515 | 0 | 0.00% |
| ['world', 3540683] | 27783 | 333 | 1.20% |
| ['world', 3540728] | 19845 | 117 | 0.59% |
| ['world', 3540705] | 24300 | 268 | 1.10% |
| ['world', 3540734] | 12150 | 27 | 0.22% |
| ['world', 3540645] | 25515 | 219 | 0.86% |
| ['world', 3540730] | 35721 | 8 | 0.02% |
| ['world', 3540653] | 14175 | 38 | 0.27% |
| ['world', 3540676] | 34020 | 235 | 0.69% |
| ['world', 3540712] | 45927 | 181 | 0.39% |
| ['world', 3540636] | 6750 | 61 | 0.90% |
| ['world', 3540689] | 6750 | 176 | 2.61% |
| ['world', 3540722] | 17010 | 0 | 0.00% |
| ['world', 3540707] | 43740 | 207 | 0.47% |
| ['world', 3540706] | 17010 | 110 | 0.65% |

Worlds above5% rejection: []

Rejected states receive zero supervised potential loss, but remain eligible for the unchanged policy-KL and posterior-KL samplers. This report is required before GPU training.
