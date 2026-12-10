# Free-projection recovery — diagnostic, outside original design

CPU only. Earlier eight fixtures differ from the eight original156 seen worlds. The earlier set uses dataset seeds107316(J2)/107317(J3), zero-based dataset indices1–4 each. The current worlds are1550931–1550934 and1551931–1551934, allJ3. Four identical156-week histories per world and the same joint K/consumption grid, prior and hidden-stock integration are used for all rows. No GPU run or decoder weights are changed.

| Seed | Exact mean K | Free G(m1)+phi displacement | Free G(m1,m2)+phi displacement | Network400 displacement |
|---|---:|---:|---:|---:|
| 1550931 | 2.763401 | +0.00052691 | -0.00000005 | -0.356837 |
| 1550932 | 2.273719 | +0.00000000 | +0.00000000 | +0.554893 |
| 1550933 | 1.000000 | -0.00000000 | +0.00000001 | +0.001590 |
| 1550934 | 2.820472 | -0.00018322 | -0.00000659 | -0.312525 |
| 1551931 | 2.112578 | -0.00045093 | -0.00046453 | +1.030244 |
| 1551932 | 0.000000 | +0.00000000 | +0.00000000 | -0.000000 |
| 1551933 | 0.500000 | +0.00000000 | +0.00000000 | -0.000000 |
| 1551934 | 2.102414 | +0.00291626 | +0.00023006 | +0.024672 |

Exact displacement relative to itself is zero. Per-history values, RMS displacement, action TVs, convergence residuals and cycle limits are in world JSONs.

The saved SQLite database stores every fitted state and the G/phi feature tables and logit potentials; their induced probabilities are reconstructed and checked before likelihood scoring. Every candidate K/consumption is fitted separately to exact action targets. G(m1,m2) retains phi(hj,m1), rather than silently allowing phi to depend onm2. K0 has zero coupling.

This is a permissive state-specific oracle capacity test. Small recovery displacement is constructive evidence that this fitted policy family can reproduce recovery on these histories. It does not prove an amortized conditioning network can predict those potentials. Conversely a failed recovery does not certify a representation lower bound: IPF may reach its cycle limit, and it optimizes action agreement rather than the downstream likelihood. Residuals and nonconvergence must be considered before assigning a cause.

## Aggregate displacement — diagnostic, outside original design

RMS below pools the32 histories, rather than cancelling opposite signed world biases.

| Decoder | K RMS displacement from exact |
|---|---:|
| runout_phi | 0.003493044 |
| second_runout_phi | 0.001610809 |
| network400 | 0.702875254 |

The concrete fitted free policies reproduce recovery much more closely than the trained network on these seen worlds. This supports an amortization/conditioning bottleneck, including insufficient inputs or optimization, rather than an unavoidable coupling-family limit on these histories. The free functions are state- and candidate-specific, so this is not proof that the current network inputs uniquely identify them. Some IPF fits reached their1000-cycle limit; feasible recovery accuracy is still constructive evidence, while residual errors cannot certify a representation lower bound. Canary world1740946 is NOT one of these eight worlds. No architecture, training or GPU changes follow automatically from this diagnostic.
