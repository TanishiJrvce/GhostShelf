# Phase 4 — simulation decoder

The exact inventory reference, neural single-product warm start and whole-trip maximum-entropy policy are built. Action-probability and purchase-sequence V1 gates pass **for the hybrid decoder in its tested domain**. No real purchase rows trained the decoder.

## What is frozen and what is supported

Single-product inference uses a 96-unit smooth value network trained on 4,096 exact synthetic settings, followed by three differentiable soft policy-evaluation layers. Its untouched 512-setting test has mean action-distribution TV 0.01252 and setting 95th percentile 0.08103. Every schedule class passes the same 0.03/0.10 criteria. The network alone fails, with mean TV 0.10998; refinement is part of the deployed decoder, not an omitted detail.

The whole-trip policy pays one shared K, per-product line costs and exact menu cash costs. Its joint mixture distribution is normalized over whole baskets, so sigma rewards joint action entropy rather than entropy of a latent mixture label. Model-based maximum-entropy RL uses simulated transitions and its own soft policy improvements; no independent joint-oracle policy is a training label. Joint refinement is adaptive: stop at maximum per-state policy TV change ≤1e-7, with a failure after 100 iterations. Fixed-depth diagnostics are shown in the gallery, while the deployed small-basket planner uses its own convergence criterion. The earlier fixed-depth test failure is preserved under `revisions/basket_replay_v2`.

On 32 untouched two-product worlds, refined mean TV is 0.000000 (p95 0.000000); on 32 three-product worlds it is 0.000000 (p95 0.000000). The scalable neural actor alone fails V1. **Joint refinement enumerates small baskets and does not establish scalable large-basket accuracy.** The frozen API flags raw-actor predictions and basket sizes outside the tested domain. Do not fit full Iowa or retail baskets through the raw actor as if V1 had passed for them. No conditional-on-observed-trip fallback was introduced.

## Sequence validation

Each setting uses 512 independent 156-week paths, discards 52 burn-in weeks, and shares random numbers between exact and decoder simulations. The checks retain joint purchase patterns across consecutive weeks, each product's order gaps, quantities and trip frequency. Identity and deliberately wrong-policy controls are recorded.

| Setting | Mean joint pattern TV | Mean gap TV | Mean quantity TV | Absolute trip-frequency error |
|---|---:|---:|---:|---:|
| Single product | 0.00007 | 0.00034 | 0.00011 | 0.00003 |
| Two products | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| Three products | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

The sequence gate is mean TV ≤0.05, setting p95 ≤0.15 for each distribution, and mean absolute trip-frequency error ≤0.03; two- and three-product groups must each pass. This is additional to action-probability V1 and does not rely on average cost alone.

## Economic and numerical conventions

Purchases arrive before weekly potential usage. Fulfilled consumption is min(potential usage, stock plus purchases); unfulfilled usage incurs shortage cost and is lost. Stock therefore always satisfies next stock = current stock + purchases − fulfilled consumption. Capacity applies immediately after delivery. Holding cost is a weekly rate times current base unit price times end stock. Beta is 0.999. Price expectations are an explicit three-state transition matrix, including constant, persistent Markov and announced temporary-cut regimes.

Menus include flat units, case multiples, all-unit breaks, incremental discounts and distinct pack compositions. Two pack combinations with equal physical content remain separate economic alternatives. Whole units/cases/packs supply focal quantities; no unestimated round-number preference is inserted. Money is normalized by a product's base unit price, and all cash costs and sigma must be rescaled together. The exact reference uses a 0.5-unit physical stock grid. Tensor policy evaluation interpolates off-grid successor stocks, retaining consumption gradients. Feasible-action boundaries remain economic discontinuities.

The exact solver reproduces square-root order-size scaling, weekly fast-product ordering, bunching at a discounted tier and shared-cost bundling. Full evidence is in `reference_theory.json`.

## Training ranges and limitations

Single-product capacity 4–12, potential usage 0.5–4 (at most half capacity in sampled worlds), K 0–4, line cost 0–1, weekly holding rate 0.02–0.2, shortage cost 4–30, sigma 0.02–0.5, relative prices 0.7–1.3, five menu types, three price states and beta 0.999. Exact small-basket tests use 2–3 products, capacity 2–4, usage 0.5–2, common K 0–4, sigma 0.05–0.3 and base product prices 0.8–1.2. Baseline single-product capacity below four is an extrapolation explicitly covered only through these small-basket tests. A range flag is not a guarantee that every in-range combination is accurate.

Model parameters remain frozen during future inference. Out-of-range predictions carry flags; impossible stock and invalid prices/costs raise errors. Joint reference workspaces have a declared memory budget instead of silently removing feasible actions. Large-basket actor accuracy remains a substantive limitation of this build. Phase 5 and real-data inference have not started.

## Reproducibility

Run `python v2/scripts/run_phase4.py --stage finalize --resume` to repeat CPU checks, held-out sequence validation, provenance checks, report generation and freezing using the saved simulation-trained weights. The isolated PyTorch/CUDA dependency was installed with owner approval. CPU checks precede GPU work, and the training probes record runtime and memory in the linked JSON artifacts. Reference recovery data must always come from `phase4_exact.solve`, never the neural decoder.
