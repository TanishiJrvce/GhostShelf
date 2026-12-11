# Copy-only convergence, information and trunk experiments

No production change. SiLU is rejected. Earlier width tests changed only the heads; this study separately tests shared-trunk width. No32 selection worlds choose a run or checkpoint.

Common settings: same64 fixed states, exact-policy KL only, full batch, no clipping, fresh Adam(0.9,0.999;eps1e-8),10000 updates; cosine learning rate exactly0.001→0.00001. All-update best TV is tracked from training logits. See [protocol](phase4_information_convergence_protocol.md).

## Part B — convergence

| Copy | TV1000 | TV2000 | TV5000 | TV10000 | Best TV | Best step | Status |
|:---|---:|---:|---:|---:|---:|---:|:---|
| B2b | 0.05072675 | 0.03798609 | 0.02459026 | 0.01812337 | 0.01812334 | 9999 | COMPLETE |
| Bhead4 | 0.04531648 | 0.03527333 | — | — | 0.01636583 | 4392 | RUNNING/last saved 4400 |

## Part A — limiting factor

| Copy | TV1000 | TV2000 | TV5000 | TV10000 | Best TV | Best step | Status |
|:---|---:|---:|---:|---:|---:|---:|:---|
| A1 | — | — | — | — | — | — | NOT STARTED |
| A2 | — | — | — | — | — | — | NOT STARTED |
| A3 | — | — | — | — | — | — | NOT STARTED |
| A4 | — | — | — | — | — | — | NOT STARTED |

## Architecture and cost

| Copy | Parameters | Trunk width | G hidden | Phi hidden | Run seconds | Median update seconds |
|:---|---:|---:|---:|---:|---:|---:|
| B2b | 62066 | 64 | 64 | 64 | 1331.52 | 0.125293 |
| Bhead4 | 158066 | 64 | 256 | 256 | — | — |
| A1 | 68210 | 64 | 64 | 64 | — | — |
| A2 | 66162 | 64 | 64 | 64 | — | — |
| A3 | 66162 | 64 | 64 | 64 | — | — |
| A4 | 667250 | 256 | 64 | 64 | — | — |

First measured run: 22.19min. Pre-remaining estimate: 3.15h remaining, 3.52h total active training. External downtime excluded. This estimate was recorded before the remaining runs.

## Part C — information audit

See [full input, pair and economic-difference report](phase4_information_audit.md). Distances use fixed physical scaling and matched canonical potentials; native and known-gate controls are retained. Free potentials are not uniquely identified by policies.

| Head/comparison | Target weighted median | Target P90 | Target P99 | Target max | Network weighted median | Network P90 | Network P99 | Network max |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| G | 0.9350598 | 5.570118 | 22.4909 | 22.4909 | 0.6926169 | 3.032186 | 17.25194 | 25.66175 |
| phi same product index | 0.04248682 | 0.7185254 | 5.395573 | 8.64968 | 0.03016138 | 0.6082874 | 1.399536 | 8.344841 |
| phi cross-product control | 0.04514101 | 0.3818849 | 4.995152 | 8.64968 | 0.02995184 | 0.7054772 | 1.771657 | 8.344841 |

## Interpretation

The owner’s **optimisation pattern is observed**: at least one PartB copy reached TV≤0.02. Which copy passed and whether the final checkpoint also passed are reported above. This establishes the fixed64-state result; no production recovery pass is claimed.

All states remain simulation-only. State embeddings are diagnostic identities and cannot be deployed. Production weights, pilot artifacts and prior selection results are preserved.

![Copy-only convergence](../results/p4/projection_distillation/convergence_information/convergence.svg)
