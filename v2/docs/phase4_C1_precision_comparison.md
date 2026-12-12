# C1: full-history CPU/GPU posterior precision comparison

Completed and reported 2026-12-12T17:38:27.827070+00:00. Fixed head4 checkpoint15,000,16 fresh histories (8two-product,8three-product),156weeks each, full K x usage candidate grids and uniform hidden-starting-stock integration. Identical checkpoint weights/economics. CPU uses the FP64 neural-reference wrapper; GPU uses the existing mixed neural path with float64 likelihood/filter. No optimizer steps and no guard changes.

| Products | World / history (zero-based) | GPU minus CPU mean K | KL(CPU K posterior || GPU) | Max joint-grid loglik difference | Max K-marginal loglik difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | 830000001 / 0 | -2.0502913e-05 | 4.3851765e-09 | 0.0009819893 | 0.00025265377 |
| 2 | 830000002 / 1 | -2.0186271e-05 | 3.5532882e-08 | 0.00056120344 | 0.00056120344 |
| 2 | 830000003 / 2 | +5.7754844e-05 | 3.4002526e-08 | 0.00065145111 | 0.00065145111 |
| 2 | 830000004 / 3 | -6.9335036e-05 | 2.4747736e-08 | 0.0011777167 | 0.00053249618 |
| 2 | 830000005 / 4 | +2.4946698e-05 | 3.4759688e-08 | 0.00076724442 | 0.00055961399 |
| 2 | 830000006 / 5 | +2.0313714e-10 | 8.5434537e-15 | 0.00043123702 | 0.00023600908 |
| 2 | 830000007 / 6 | +2.1887724e-05 | 4.9730227e-09 | 0.00090101366 | 0.00025295617 |
| 2 | 830000008 / 7 | +2.4800644e-05 | 8.6507014e-09 | 0.00036815892 | 0.00036815892 |
| 3 | 840000001 / 0 | +0.0001134356 | 2.204519e-08 | 0.00054003143 | 0.00054003143 |
| 3 | 840000002 / 1 | +0.00017290569 | 1.8654336e-08 | 0.0005658701 | 0.0005658701 |
| 3 | 840000003 / 2 | +7.802845e-07 | 3.9085349e-11 | 0.00070129206 | 0.00023418934 |
| 3 | 840000004 / 3 | -3.2822072e-07 | 8.974327e-11 | 0.00044110268 | 0.00044110268 |
| 3 | 840000005 / 4 | +5.7092312e-05 | 1.2966659e-07 | 0.0010281787 | 0.0010281787 |
| 3 | 840000006 / 5 | -5.1914623e-37 | 1.0383823e-36 | 0.00066394243 | 0.00036968961 |
| 3 | 840000007 / 6 | -9.7816105e-09 | 1.2409384e-12 | 0.00060849503 | 0.00036367414 |
| 3 | 840000014 / 5 | -1.2357023e-08 | 7.0267448e-12 | 0.00099182307 | 0.00048434699 |

All16 satisfy the predeclared |mean-K difference|<=0.01 and posteriorKL<=0.001. Maxima: |deltaK|0.000172906, KL1.29667e-7, joint-grid loglikelihood difference0.001177717; K-marginal loglikelihood difference0.001028179. Combined observed GPU memory peaked5426MiB, below5800. CPU reference checks passed and checkpoint-value identity error was0.

Proposal only: retain existing mixed neural path and relax the posterior-gradient relative-L2 guard from1e-4 to1e-3, as the owner requested testing. Keep other precision guards unchanged, including posterior-loss absolute tolerance1e-5. This evidence measures posterior values on16fixed histories; it does not prove gradient/optimizer equivalence or universal precision. The old first-update failure remains retained. No guard has been changed and no full-objective training has begun. The future GPU preflight still must test its actual gradients/losses and stop on any remaining guard failure. Explicit owner confirmation is required before using the proposed path/limit.

The FP64 GPU fallback was not run because all16histories passed the conditional decision rule. Near-zero numerical differences on histories already concentrated at K=0 do not establish that the decoder recovers the true K; precision agreement is separate from scientific recovery accuracy.

| Products | CPU median timed neural-query seconds/history | Shared GPU median timed neural-query seconds/history |
| --- | ---: | ---: |
| 2 | 8.909 | 18.101 |
| 3 | 31.974 | 57.763 |

These shared-GPU timings are provisional and paced. They sum timed neural-query chunks, exclude intentional pacing between chunks, and are not full optimizer/update timings. Native suspension inside a timed chunk can remain; do not infer an unshared speed ratio. Unshared full-objective timing remains pending head4 completion and owner precision-path confirmation.

Source evidence: followup_ABC/C1/GPU_float32_summary.json,decision.json,cpu_check.json,manifest.json plus per-history candidate archives. Full K posterior vectors are retained in the summary.

## Subsequent owner confirmation — 2026-12-12T17:48:36.911521+00:00

Owner accepted C1 and explicitly approved existing_mixed with posterior-gradient relativeL2limit1e-3 and posterior-loss abs<=1e-4 OR rel<=1e-3 againstabsCPUloss. Other guards unchanged; all nonfinite values stop. Confirmation JSON is linked to decision SHA347fa17f00840bb1df9f1536209f1492c58d7a128483e8351be9f4f5fdeffedd. The original proposal and failure evidence above remain historical. No actual newCPU/GPUcomparison has run yet. Head4 final evaluation still gates preflight start; actual source-matched precision results will be reported before optimizer steps. No full-objective training authorized.
