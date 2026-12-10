# Mechanical diagnostics of the stopped distillation pilot

Four checks requested by the owner. Saved production checkpoints, decoder, objective and optimizer are unchanged. Only the separately authorized64-state copy is trained. No candidate is promoted, no recovery gate is changed, and no fix is adopted.

## 1. Gradient routing, parameter movement and optimizer

Ten three-product updates were chosen evenly across the48 such updates, before group measurements: 5, 14, 23, 37, 46, 55, 64, 78, 87, 96. Each uses the actual PRE-update weights, recorded batches/RNG and the previous validated Adam-moment reconstruction. Policy+pair and weighted supervised gradients are recomputed on CPU; posterior is total reconstructed pre-clip gradient minus those components. No selected update has the scheduled monotonicity term.

| Group | Median supervised norm | Median policy+pair norm | Median posterior norm | Absolute parameter change0→100 | Relative change |
|---|---:|---:|---:|---:|---:|
| shared_trunk | 1.9443598 | 0.9866325 | 33.8426569 | 0.1637512 | 1.01776% |
| conditioning_inputs | 0.2614331 | 0.1366870 | 4.7650790 | 0.1802556 | 2.74531% |
| G_head | 0.2439939 | 0.1134719 | 4.3226254 | 0.0656503 | 0.38249% |
| phi_head | 0.0328354 | 0.0225928 | 0.4600526 | 0.1219897 | 1.82710% |

Shared trunk=menu/item/pool; conditioning inputs=condition_item/condition_pool/phi_condition; G=head; phi=phi. The complete per-update group norms, including unweighted supervised norms, are in gradient_groups_10_updates.csv and gradient_groups.json. Moment-inversion roundoff bounds are retained; these are reconstructed gradients, not logs that were originally recorded.

One actual Adam parameter group covers all29 parameters. LR=1e-4 in every checkpoint0–100; betas=(0.9,0.999), eps=1e-8, weight decay0. No scheduler is constructed in the matching trainer source or saved in any checkpoint. No model parameter has requires_grad=False and none is omitted from the optimizer. Flags are checked against the identical model definition and matching no-freeze trainer code, because state_dict itself does not serialize requires_grad. Only head.2.bias is exactly unchanged; it cancels in the G(m)-G(0) anchor and is not evidence of a frozen G head.

## 2. Saturation and output ranges

Phi: gate*Linear(Tanh(Linear(Tanh(Linear(x)+phi_condition(exact_inputs))))). There is NO final output activation, clamp or permanent finite output bound. G: gate*(Linear(Tanh(Linear(features,cover_features(m)))) minus that same head evaluated at m=0). Gate=(K/sigma)/(1+K/sigma). Both are energy potentials in sigma units; there is no extra money or1/(1-beta) scale. G uses float64 head layers; phi uses FP32 layers then converts the energy to float64.

There are no scalar-output bounds to hit. Hidden tanh saturation is therefore reported separately. The descriptive near-bound criterion is|tanh(z)|>=0.99, not a scientific gate. All percentages below use only relevant product/category evaluations on990 accepted fixed training states, excluding dummy product-cover outputs.

| Update | phi hidden1 near-bound | phi hidden2 near-bound | G hidden near-bound | Exact numerical tanh-bound shares |
|---|---:|---:|---:|---:|
| 0 | 0.00000% | 0.00000% | 47.18656% | 0.00000%, 0.00000%, 0.00000% |
| 100 | 0.00000% | 0.00000% | 50.71155% | 0.00000%, 0.00000%, 0.00000% |

Output linear values BEFORE the gate (there is no subsequent scalar activation):

| Update / scalar | Min | p01 | p05 | Median | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0/phi | -0.162596 | -0.085215 | -0.038365 | 0.068792 | 0.167677 | 0.195838 | 0.233359 |
| 0/G at m | -41.787350 | -30.767209 | -19.171478 | 3.785356 | 20.722044 | 23.188687 | 29.486870 |
| 100/phi | -0.174369 | -0.071022 | -0.017075 | 0.107857 | 0.213563 | 0.244939 | 0.285606 |
| 100/G at m | -41.972059 | -31.318973 | -19.109153 | 6.358516 | 21.564796 | 23.421594 | 27.992871 |

Hidden pre-tanh distributions and gated coupling values are fully retained in output_ranges_*.json. Target distributions in the SAME canonical gauge as the supervised loss:

| Target | Min | p01 | p05 | Median | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| phi | -103.821621 | -9.828680 | -1.100518 | 0.000000 | 1.429749 | 11.154231 | 58.704383 |
| G | -143.550357 | -29.915869 | -1.708637 | 0.000000 | 29.590195 | 66.973819 | 147.526601 |

With trainable final linear weights, the architecture-wide output range is unbounded:0% of finite targets are outside a permanent architectural output range. K0 coupling/targets are identically zero. Current fixed weights nevertheless impose conservative canonical envelopes: |phi-centred|<=2*gate*||w_phi||1; |Gcanonical|<=2*gate*(||w_G||1+3||w_phi||1), including the phi mean shifts absorbed into G. The target shares outside these current-weight envelopes are:

| Update | phi outside current-weight envelope | G outside current-weight envelope |
|---|---:|---:|
| 0 | 8.76653% | 0.59920% |
| 100 | 8.41954% | 0.59920% |

These are not hard output clamps or permanent capacity claims: weights may grow. A target inside the envelope is not guaranteed attainable for its particular input.

## 3. Stored oracle potentials through the trainer decoder

Fifty accepted training states(25 tied/25 untied) from the fixed64-state diagnostic set are used. Only the coupling/phi output methods of a diagnostic actor are replaced by table lookups. The inherited RunoutProductPolicy.distribution and log_prob are unchanged and called through phase4_history_batches.log_probabilities, the actual policy-loss batch path. The original supervised loss is also called directly. This is not a separate reconstruction of decoder probabilities.

- Mean injected/exact TV: **0.002731077788**.
- Mean stored free/exact TV on these SAME states: **0.002731077788**.
- Maximum injected/free TV: **1.27518e-14**.
- Maximum supervised oracle loss: **2.88564e-31**.
- Maximum native probability mass residual: **3.9968e-15**.

The0.002731 mean is higher than the previously quoted~0.0006 full-sample average because this is a different50-state sample; injection matches its actual per-state reference rather than forcing the earlier average. All per-state comparisons are retained. Both sides use phi centring per minimum/product, its shifts absorbed into G, G(largest feasible minimum)=0, sigma-unit energies, identical physical m and product indices. Network outputs are already gated before comparison; oracle labels are realized energies and are not gated again. Unreachable internal witness/action queries receive finite placeholders but never alter a feasible basket; all feasible indices are checked.

## 4. Supervised-only overfit on a copy

Fresh copy of saved update0;64 fixed accepted training states(32 tied/32 untied), same original supervised loss and its fixed global coefficient0.012883068269834128, fresh normal Adam at1e-4 with the same betas/epsilon. No other losses, gradient clipping, architecture change, data refresh or learning-rate change. Full64-state batches for300 steps on CPU after the timed three-step CPU dry run. Copy checkpoints remain separate and are not promoted. TV uses enumerated normalized energies only as a diagnostic and records the native mass residual.

| Copy step | G RMSE sigma | phi RMSE sigma | Mean network/free TV |
|---|---:|---:|---:|
| 0 | 12.701654 | 3.467073 | 0.256414 |
| 50 | 10.581607 | 3.464133 | 0.225429 |
| 100 | 9.857517 | 3.459587 | 0.229157 |
| 300 | 8.743403 | 3.417321 | 0.222244 |

## What these results support — no fix adopted

No-gradient-to-phi is not supported: supervised gradients reach that head and conditioning layers. Frozen or omitted parameters are ruled out by optimizer/source audit and nonzero parameter movement. Coordinate mismatch is ruled out by the direct trainer-path insertion and near-zero oracle loss. Phi tanh saturation is not supported: neither hidden phi layer is near0.99 on the measured states, and its scalar output is not clamped. G hidden saturation is present(47.19% at0;50.71% at100), so G responsiveness/optimization is a plausible contributor, not an established sole cause.

The supervised-only copy does NOT fit easily after300 normal-optimizer steps: G remains8.743 sigma RMSE, phi3.417, and mean TV0.222. Therefore the conditional premise for concluding posterior imbalance alone is NOT met. Previously measured posterior dominance still exists, but a fitting/optimization limitation in the existing G/phi parameterization under this setup persists without posterior loss. This test is not a proof of a mathematical representation limit;300 steps at the fixed normal learning rate do not establish that.

No production fix, objective change, architecture redesign, additional training run or threshold revision is made. All diagnostic measurements and the isolated copy are preserved for the owner to decide the next action.
