# Copy-only input-scaling and capacity experiments

## Result

All12 prescribed copy experiments are complete. Noise-calibrated target: TV0.02. Best final: **0.0257906**, wide4_lr1e-03.

**No tested change met the target.** The conditional32-world full-pool training, held-out state evaluation and passing-model latency comparison were not triggered. No production decoder was adopted. This establishes failure under the specified2000-step settings, not a mathematical inability to fit these states.

No production weights, decoder source, pilot checkpoints or selection settings were changed. No selection worlds are used to choose these experiments. Update0 is used only as the expressly requested initialization/identity reference.

## Step 0 — accuracy needed for recovery

Eight named worlds, eight exact-policy histories per world, 156 weeks; full discrete joint K/consumption prior and uniform hidden starting stock. Older source caches have four histories, so these are newly simulated eight-history cohorts using the established exact simulator, seed world+100000.

| Mean basket TV | K RMS displacement | Signed mean bias | Coverage90 | Meets d≤0.25 |
|---:|---:|---:|---:|:---|
| 0.0050000 | 0.1040062 | +0.0208249 | 1.000000 | True |
| 0.0100000 | 0.1368576 | +0.0308306 | 1.000000 | True |
| 0.0200002 | 0.2215390 | +0.0526618 | 0.953125 | True |
| 0.0500002 | 0.4373516 | +0.1000494 | 0.812500 | False |

**Success target for the following fitting tests: TV 0.02.**
This is one fixed seeded Gaussian field, shared across histories and levels; K=0 is unperturbed. Per-world amplitudes are selected using policy TV only, before recovery. TV weights grid candidates and distinct queried physical stock/price states equally. It is not a bound for arbitrary neural error patterns, nor a replacement production recovery gate.
All noisy and free-fit likelihoods marginalize equivalent pack identities. No history path is pruned by probability. The compact terminal calculation was checked against the existing exact hidden-stock filter for all candidates (finite-mask agreement and absolute error ≤1e-9).
Unperturbed free fitting on the new histories is not uniformly exact: world1551934 has d=0.2338056; its d at TV0.005 is0.2736944. This baseline is retained in each per-world report, rather than attributing all displacement to noise.

## Step 1 — current network

Total trainable parameters: **62066**.

### menu

```text
Sequential(
  (0): Linear(in_features=5, out_features=16, bias=True)
  (1): Tanh()
  (2): Linear(in_features=16, out_features=16, bias=True)
  (3): Tanh()
)
```

### item

```text
Sequential(
  (0): Linear(in_features=92, out_features=64, bias=True)
  (1): Tanh()
  (2): Linear(in_features=64, out_features=64, bias=True)
  (3): Tanh()
)
```

### pool

```text
Sequential(
  (0): Linear(in_features=202, out_features=64, bias=True)
  (1): Tanh()
  (2): Linear(in_features=64, out_features=64, bias=True)
  (3): Tanh()
)
```

### head

```text
Sequential(
  (0): Linear(in_features=68, out_features=64, bias=True)
  (1): Tanh()
  (2): Linear(in_features=64, out_features=1, bias=True)
)
```

### phi

```text
Sequential(
  (0): Linear(in_features=104, out_features=64, bias=True)
  (1): Tanh()
  (2): Linear(in_features=64, out_features=64, bias=True)
  (3): Tanh()
  (4): Linear(in_features=64, out_features=1, bias=True)
)
```

### condition_item

```text
Sequential(
  (0): Linear(in_features=35, out_features=64, bias=True)
  (1): Tanh()
  (2): Linear(in_features=64, out_features=64, bias=True)
  (3): Tanh()
)
```

### condition_pool

```text
Linear(in_features=192, out_features=64, bias=True)
```

### phi_condition

```text
Linear(in_features=3, out_features=64, bias=False)
```

All coordinate statistics (minimum, median, maximum, population SD) are in `results/p4/projection_distillation/scaling_copies/input_scales.csv` and `results/p4/projection_distillation/scaling_copies/physical_inputs/step1_architecture_inputs.json`. The additive exact-condition coordinates are reported separately.

## Step 2 — fixed physical units

Bounds come from the small-world design: K0–4, sigma0.05–0.3, product money0.8–1.2, capacity2–4, usage0.5–2, and the complete menu generator. Context sigma is sigma/product-money. No observed input statistics set a scale or clamp.
The head cover support includes infeasible menu-event queries: (stock_max+quantity_max)/usage_min=16 (feasible baskets ≤8). Scalar cover transforms retain their original meaning. Scale units are powers of two; first-layer columns are multiplied by the same units to preserve the initial function. Bounds include a fixed FP32 endpoint-rounding allowance.
Combined learned trunk plus linear conditioning residual has no fixed finite design range. Latent coordinates retain unit scale and are not physically clamped. An initial implementation incorrectly clamped these learned features to[-1,1]; those runs were stopped, preserved and excluded from every choice (`INVALID_LATENT_CLAMP.json`). Corrected experiments live under `physical_inputs/`. Exact-condition waiting times are not capped at stock depletion: their conservative log-time bound follows the soft Bellman cost span; their scale unit4 follows log1p(maximum physical depletion horizon).
2a folds units into existing first-layer weights. 2b uses the same scaling and resets both heads. Both keep the shared trunk and exact-conditioning architecture. Objective: exact-policy KL only; full64-state batch; fresh Adam beta(.9,.999), eps1e-8; learning rates0.001/0.003; 2000 steps; no clipping.
Step3 is authorized only after all four Step2 final results miss the fixed target: keep the better scaling initialization, replace G/phi tanh with SiLU. Step4 is authorized only if both Step3 final results miss: double width, quadruple width, or add one hidden layer to each head. Width changes keep the existing blocks and zero new output connections; the extra-depth linear layer starts as the identity before its additional SiLU. Shared trunk width remains64.
Initialization scheme and architecture choices use final2000 training-state exact TV only. All pre-specified snapshots are reported. Held-out worlds are not used for choosing a variant. SiLU tail fractions mean preactivation magnitude>6, not a vanishing-gradient guarantee on its positive side.

## Copy fitting measurements (steps2–4)

| Variant | LR | Step | Exact TV | Free TV | G RMSE | phi RMSE | G weighted RMSE | phi weighted RMSE |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2a | 0.001 | 0 | 0.2566192 | 0.2564139 | 12.70165 | 3.46707 | 11.65512 | 4.68718 |
| 2a | 0.001 | 500 | 0.1103905 | 0.1101713 | 9.03642 | 2.68702 | 3.04636 | 2.44679 |
| 2a | 0.001 | 1000 | 0.0763248 | 0.0759904 | 11.74513 | 2.95077 | 8.91186 | 1.58123 |
| 2a | 0.001 | 2000 | 0.0690328 | 0.0686998 | 10.21775 | 2.87623 | 5.46743 | 1.65565 |
| 2a | 0.003 | 0 | 0.2566192 | 0.2564139 | 12.70165 | 3.46707 | 11.65512 | 4.68718 |
| 2a | 0.003 | 500 | 0.0779802 | 0.0776660 | 10.03288 | 2.41862 | 4.98299 | 1.58916 |
| 2a | 0.003 | 1000 | 0.0695541 | 0.0692885 | 9.51828 | 2.57793 | 4.16881 | 1.60802 |
| 2a | 0.003 | 2000 | 0.0619973 | 0.0611498 | 8.80384 | 2.36349 | 3.36256 | 1.62083 |
| 2b | 0.001 | 0 | 0.2836703 | 0.2829736 | 13.87338 | 3.46833 | 10.87941 | 4.68983 |
| 2b | 0.001 | 500 | 0.0814777 | 0.0812736 | 13.33535 | 2.46739 | 13.79079 | 1.66383 |
| 2b | 0.001 | 1000 | 0.0476464 | 0.0470979 | 16.26029 | 2.85660 | 15.79182 | 1.89209 |
| 2b | 0.001 | 2000 | 0.0360915 | 0.0353981 | 14.11644 | 2.92408 | 12.34476 | 1.91183 |
| 2b | 0.003 | 0 | 0.2836703 | 0.2829736 | 13.87338 | 3.46833 | 10.87941 | 4.68983 |
| 2b | 0.003 | 500 | 0.0469723 | 0.0467036 | 11.20082 | 2.71110 | 8.79871 | 1.66870 |
| 2b | 0.003 | 1000 | 0.0398055 | 0.0394434 | 10.78532 | 2.81514 | 8.06141 | 1.86756 |
| 2b | 0.003 | 2000 | 0.0438865 | 0.0432508 | 9.79074 | 2.88478 | 8.47932 | 1.68903 |
| 3 | 0.001 | 0 | 0.2838679 | 0.2831755 | 13.87042 | 3.46961 | 10.87982 | 4.69057 |
| 3 | 0.001 | 500 | 0.0626588 | 0.0620766 | 14.50894 | 3.22313 | 14.92341 | 2.15971 |
| 3 | 0.001 | 1000 | 0.0465535 | 0.0459533 | 15.01173 | 3.32570 | 15.56747 | 2.18328 |
| 3 | 0.001 | 2000 | 0.0474652 | 0.0470574 | 13.82309 | 3.26732 | 11.40823 | 1.76692 |
| 3 | 0.003 | 0 | 0.2838679 | 0.2831755 | 13.87042 | 3.46961 | 10.87982 | 4.69057 |
| 3 | 0.003 | 500 | 0.0439807 | 0.0434583 | 12.65270 | 3.21120 | 10.52116 | 1.78434 |
| 3 | 0.003 | 1000 | 0.0330897 | 0.0326721 | 11.70236 | 3.19216 | 7.99569 | 1.47379 |
| 3 | 0.003 | 2000 | 0.0723913 | 0.0721759 | 11.06171 | 4.21335 | 8.99892 | 4.40610 |
| deep | 0.001 | 0 | 0.2839708 | 0.2832793 | 13.86936 | 3.46984 | 10.87818 | 4.69068 |
| deep | 0.001 | 500 | 0.0755886 | 0.0749624 | 12.27606 | 2.45025 | 11.89511 | 1.81129 |
| deep | 0.001 | 1000 | 0.0635614 | 0.0631328 | 15.18465 | 3.16092 | 18.61165 | 3.11089 |
| deep | 0.001 | 2000 | 0.0331873 | 0.0327403 | 13.59128 | 2.89431 | 14.63761 | 2.30564 |
| deep | 0.003 | 0 | 0.2839708 | 0.2832793 | 13.86936 | 3.46984 | 10.87818 | 4.69068 |
| deep | 0.003 | 500 | 0.0446190 | 0.0446020 | 13.77997 | 2.67594 | 13.63399 | 2.10164 |
| deep | 0.003 | 1000 | 0.0363261 | 0.0363148 | 12.54286 | 2.61620 | 12.48248 | 2.06822 |
| deep | 0.003 | 2000 | 0.0552964 | 0.0548809 | 13.50573 | 5.15765 | 13.02720 | 5.68434 |
| wide2 | 0.001 | 0 | 0.2838679 | 0.2831755 | 13.87042 | 3.46961 | 10.87982 | 4.69057 |
| wide2 | 0.001 | 500 | 0.0831193 | 0.0824994 | 11.96476 | 2.71300 | 10.42922 | 1.81643 |
| wide2 | 0.001 | 1000 | 0.0517741 | 0.0515941 | 12.72344 | 2.60876 | 8.96150 | 1.58539 |
| wide2 | 0.001 | 2000 | 0.0354435 | 0.0349890 | 10.77814 | 2.34022 | 7.14086 | 1.04369 |
| wide2 | 0.003 | 0 | 0.2838679 | 0.2831755 | 13.87042 | 3.46961 | 10.87982 | 4.69057 |
| wide2 | 0.003 | 500 | 0.0545019 | 0.0540170 | 14.90601 | 3.14400 | 12.93518 | 1.53331 |
| wide2 | 0.003 | 1000 | 0.0364004 | 0.0360335 | 15.34260 | 3.41523 | 12.15527 | 1.60646 |
| wide2 | 0.003 | 2000 | 0.0442904 | 0.0440107 | 14.31058 | 2.92035 | 8.56211 | 1.99143 |
| wide4 | 0.001 | 0 | 0.2838679 | 0.2831755 | 13.87042 | 3.46961 | 10.87982 | 4.69057 |
| wide4 | 0.001 | 500 | 0.0465843 | 0.0462170 | 16.28889 | 3.04089 | 18.15159 | 2.12693 |
| wide4 | 0.001 | 1000 | 0.0372086 | 0.0368826 | 15.04547 | 2.79089 | 16.02583 | 1.64939 |
| wide4 | 0.001 | 2000 | 0.0257906 | 0.0254853 | 15.62339 | 2.81925 | 16.04901 | 1.53149 |
| wide4 | 0.003 | 0 | 0.2838679 | 0.2831755 | 13.87042 | 3.46961 | 10.87982 | 4.69057 |
| wide4 | 0.003 | 500 | 0.0746700 | 0.0745016 | 12.57811 | 2.27101 | 10.35593 | 1.83553 |
| wide4 | 0.003 | 1000 | 0.0331096 | 0.0326285 | 12.87955 | 2.34415 | 7.61664 | 0.96587 |
| wide4 | 0.003 | 2000 | 0.0499447 | 0.0497484 | 8.65630 | 3.25688 | 2.89253 | 3.44396 |

Native probability-mass residuals and hidden saturation are retained in every metric JSON. TV diagnostics normalize enumerated native logits, as in the prior accepted sweep; they do not alter the production normalizer. All intermediate and final saved checkpoints remain copies.

## Completed run costs

Wall clock includes interruptions during the capacity track; median update time is reported separately. The tool connection failed twice. Windows Kernel-Power events506/507 separately confirm Modern Standby from01:31:47 (Idle Timeout) to06:08:31 (Input Keyboard) on11December2026, affecting deep_lr3e-03. Training resumed in the same process and completed2000 updates; none of these pauses restarted training. See `interruption.json`.

| Run | Parameters | Wall seconds | Median update seconds | Final exact TV |
|:---|---:|---:|---:|---:|
| 2a_lr1e-03 | 62066 | 239.01 | 0.11883 | 0.0690328 |
| 2a_lr3e-03 | 62066 | 247.67 | 0.12385 | 0.0619973 |
| 2b_lr1e-03 | 62066 | 240.74 | 0.11973 | 0.0360915 |
| 2b_lr3e-03 | 62066 | 241.52 | 0.11994 | 0.0438865 |
| 3_lr1e-03 | 62066 | 241.34 | 0.12057 | 0.0474652 |
| 3_lr3e-03 | 62066 | 241.90 | 0.12058 | 0.0723913 |
| deep_lr1e-03 | 70386 | 331.91 | 0.16456 | 0.0331873 |
| deep_lr3e-03 | 70386 | 16929.22 | 0.16353 | 0.0552964 |
| wide2_lr1e-03 | 85874 | 353.75 | 0.17657 | 0.0354435 |
| wide2_lr3e-03 | 85874 | 1430.70 | 0.17701 | 0.0442904 |
| wide4_lr1e-03 | 158066 | 876.30 | 0.30233 | 0.0257906 |
| wide4_lr3e-03 | 158066 | 635.14 | 0.31523 | 0.0499447 |

## SiLU edge stress test

Physical transformed head-input box edges; learned latent and independent-policy conditioning retained from fixed training states. This is a computational head stress test, not a feasible-world extrapolation validation.

| Model | Beyond physical box | max abs G | max abs phi |
|:---|---:|---:|---:|
| tanh_baseline | 0% | 7.351805 | 48.074661 |
| tanh_baseline | 10% | 6.673748 | 48.075042 |
| SiLU_lr1e-03 | 0% | 3.315577 | 138.239219 |
| SiLU_lr1e-03 | 10% | 3.387162 | 140.037299 |
| SiLU_lr3e-03 | 0% | 5.485769 | 2033.882861 |
| SiLU_lr3e-03 | 10% | 5.631451 | 2106.697531 |

## Required before any production change

A fixed64-state fit is a capacity test, not a recovery pass. A passing change must first train on the accepted32-world pool and meet the same TV target on the eight excluded worlds; otherwise it is memorization. The size and full-batch cost of that larger run must be measured before launch.
Before a production run: verify warm-start/checkpoint loading; full-menu normalizer against enumerated2/3-product probabilities (including tied runouts); K=0 independent identity; same-quantity pack cash odds; money/sigma scaling; finite and precision-consistent gradients; CPU/GPU history-filter and likelihood precision; memory/runtime at intended batch and basket sizes.
Then restore and validate the full-history posterior-KL/policy/matched-pair training path with its fixed data separation and optimizer/RNG saves. Recheck K-response diagnostics against the exact reference, two-product no-regression, excluded-world recovery and canary, the unchanged32-world selection, untouched final recovery, SequenceV1, and explicit large-basket extrapolation limitations. Existing primary coverage/MSE criteria are unchanged. No decoder is frozen by this copy experiment.
Measure old/new3-product basket-evaluation latency with identical menus/stock/precision, then project Phase5 decoder-call cost. A constant-factor timing at3 products does not establish accuracy or runtime at44–96 products.
