# Copy-only convergence, information and trunk experiments

No production change. SiLU is rejected. Earlier width tests changed only the heads. No32 selection worlds choose a run or checkpoint. Shared-trunk A4 is excluded by the owner’s revised scope; no A4 training or latency benchmark will run.

Common settings: same64 fixed states, exact-policy KL only, full batch, no clipping, fresh Adam(0.9,0.999;eps1e-8),10000 updates; cosine learning rate exactly0.001→0.00001. All-update best TV is tracked from training logits. See [protocol](phase4_information_convergence_protocol.md).

## Part B — convergence

| Copy | TV1000 | TV2000 | TV5000 | TV10000 | Best TV | Best step | Status |
|:---|---:|---:|---:|---:|---:|---:|:---|
| B2b | 0.05072675 | 0.03798609 | 0.02459026 | 0.01812337 | 0.01812334 | 9999 | COMPLETE |
| Bhead4 | 0.04531648 | 0.03527333 | 0.01515619 | 0.01139928 | 0.01139928 | 10000 | COMPLETE |

## Part A — limiting factor

| Copy | TV1000 | TV2000 | TV5000 | TV10000 | Best TV | Best step | Status |
|:---|---:|---:|---:|---:|---:|---:|:---|
| A1 | 0.05718145 | 0.03270404 | 0.01945636 | 0.01357640 | 0.01357635 | 9998 | COMPLETE |
| A2 | 0.05184971 | 0.06781104 | 0.02371193 | 0.01667565 | 0.01667565 | 10000 | COMPLETE |
| A3 | 0.05033160 | 0.03630520 | 0.02430553 | 0.01784397 | 0.01784397 | 10000 | COMPLETE |

## Architecture and cost

| Copy | Parameters | Trunk width | G hidden | Phi hidden | Run seconds | Median update seconds |
|:---|---:|---:|---:|---:|---:|---:|
| B2b | 62066 | 64 | 64 | 64 | 1331.52 | 0.125293 |
| Bhead4 | 158066 | 64 | 256 | 256 | 3025.15 | 0.301014 |
| A1 | 68210 | 64 | 64 | 64 | 302.81 | 0.150196 |
| A2 | 66162 | 64 | 64 | 64 | 1372.16 | 0.136462 |
| A3 | 66162 | 64 | 64 | 64 | 1256.20 | 0.124535 |

Revised queue: A1 resume, A2, A3 only; 58.3min estimated before restricted launch. Resume preserves Adam, RNG and cosine position. After A3: report and wait for owner confirmation. A4 and its benchmark are excluded.

B2b timing limitation: Original measured segment plus resumed segment; excludes external downtime, includes replayed updates

A1 timing limitation: Seconds include this final recovery segment only; previous elapsed metadata was corrupted. TV reports retain the valid earlier checkpoints.

## Part C — information audit

See [full input, pair and economic-difference report](phase4_information_audit.md). Distances use fixed physical scaling and matched canonical potentials; native and known-gate controls are retained. Free potentials are not uniquely identified by policies.

| Head/comparison | Target weighted median | Target P90 | Target P99 | Target max | Network weighted median | Network P90 | Network P99 | Network max |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| G | 0.9350598 | 5.570118 | 22.4909 | 22.4909 | 0.6926169 | 3.032186 | 17.25194 | 25.66175 |
| phi same product index | 0.04248682 | 0.7185254 | 5.395573 | 8.64968 | 0.03016138 | 0.6082874 | 1.399536 | 8.344841 |
| phi cross-product control | 0.04514101 | 0.3818849 | 4.995152 | 8.64968 | 0.02995184 | 0.7054772 | 1.771657 | 8.344841 |

## Interpretation

The owner’s **optimisation pattern is observed**: at least one PartB copy reached TV≤0.02. Which copy passed and whether the final checkpoint also passed are reported above. This establishes the fixed64-state result; no production recovery pass is claimed.
A1 bestTV=0.01357635; A2 bestTV=0.01667565; A3 bestTV=0.01784397.
All three embedding copies reached the working0.02 TV target, but A1 did not reach0.005. The prescribed missing-information pattern is therefore not established. A1 improves more than either single-head embedding; G-only improves more than phi-only. These comparisons alone do not isolate a uniquely missing economic input. Head4 remains best among the completed copies, without per-state identity embeddings. The PartB optimisation pattern already holds for2b.
A4 was not run. Shared-trunk capacity is therefore untested. C has local target/reference outliers and gauge dependence; these alone do not prove missing economic information. No next experiment or production change is authorized.

All states remain simulation-only. State embeddings are diagnostic identities and cannot be deployed. Production weights, pilot artifacts and prior selection results are preserved.

![Copy-only convergence](../results/p4/projection_distillation/convergence_information/convergence.svg)
