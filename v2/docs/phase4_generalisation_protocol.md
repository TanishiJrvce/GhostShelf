# Phase4 generalisation copies — fixed protocol and preparation

Recorded 2026-12-11T07:46:53.200740+00:00. No actor training has started. No6-hour cap; owner removed it. The owner authorized rebuilding missing exact policies, and requires time estimates and an explicit go-ahead before training.

## Data and exclusions

Training: 152 two-product / 145 three-product worlds; 7938 parameter candidates. Full policies are reconstructed on the existing unchanged K/usage grids. Four full-policy grids per basket size are reused from retained tables. Likelihood-query targets are never treated as full-state policy labels.

State/price/candidate cells: J2 626,832; J3 4,020,948. Exact source paths and hashes, all seeds and exclusions are fixed in results/p4/generalisation_copies/inventory.json.

Training overlap with eight historical evaluation worlds,32 selection worlds and canary1740946: ZERO. Fresh seeds: J2 830000001–830000016; J3 840000001–840000016, fixed independently of results and disjoint from recorded existing seed metadata. Historical1550931–1550934/1551931–1551934 are excluded from training and labelled seen by the step400 trunk.

## Models and sampling

2b and head4 only. Fixed physical scaling, tanh, requested update0 shared trunk and reinitialised G/phi heads. No later pilot checkpoint is an initializer or a choice signal. The explicitly requested step400 production network is a frozen reporting baseline only. It supplies no training target. No production module or weights are modified.

Production-volume batches:16 world draws per basket size ×32 state/price draws, uniform world and candidate selection, 70/30 exact stationary/uniform state weighting. Exact-policy KL only; equal weighting of basket sizes, no pair/posterior/supervised/monotonicity losses, no clipping. Fresh Adam1e-3 with cosine to1e-5. Checkpoints at25/50/75/100percent retain actor/Adam/RNG. Final100percent checkpoint is the result, fixed before training; intermediate evaluations select nothing.

Pure-uniform and pure-occupancy fixed evaluation draws:32 per candidate per measure, all candidates represented, fixed seed20261231 combined with world/candidate. No sample balancing by ties or K. Report both means, K bins0/(0,1]/(1,2]/(2,4], tied/untied current stock/usage (atol1e-10), per-world means and world P90/max, plus training/fresh gaps. Empty sampled strata are reported as absent, not zero. Groups: trainingJ3, freshJ3, freshJ2, trainingJ2, historical8 separately.

## Fixed criteria

Primary freshJ3 occupancy meanTV<=0.02 and no freshJ3 world meanTV>0.05. FreshJ2 meanTV no worse than step400 on the identical draws; show uniform and occupancy measures separately. Prefer2b if both pass. Training passes/fresh fails: report memorisation and stop. No K recovery, full-objective training or selection run without owner confirmation.

## Preflights and literal repetition estimate

CPU exact batched/scalar maxTV6.50e-12. GPU/CPU exact maxTV5.97e-12. Actor gradient relative error<=1.60e-5, loss absolute error<=2.10e-8. Full reports retain measured values. Timing uses disposable copied actors,1024 states/update, chunk32,3 timed updates; actors are discarded.

| Configuration | Median update seconds | Updates for requested repetition | Compute-only hours |
|:---|---:|---:|---:|
| B2b | 0.800431 | 78,534,144 | 17,461.4 |
| Bhead4 | 0.962942 | 78,534,144 | 21,006.6 |

Derivation: the64-state runs saw every state10000times. With512 states per basket size/update, ceil(10000×4,020,948/512), rounded to a multiple of4, is78,534,144 updates. This yields mean10000visits/J3 cell and64147/J2 cell because production allocates equal basket-size quotas. This is an average exposure count; individual occupancy-weighted exposures vary. Data loading and periodic evaluation are excluded from these compute-only projections; heterogeneous menus can change runtime. No new cap, shortened horizon or alternative repetition budget has been adopted. Report and wait before training.

## Running data-only rebuild

PID31096, scripts/rebuild_phase4_generalisation_data.py. Fresh32 first, interleaved basket sizes, then historical8 and training297:337 total worlds. Explicit Windows SystemRequired/ExecutionRequired power requests. Completed policy tensors and fixed sample indices are fsynced and each world gets a provenance record. After interruption, completed worlds are reused. The worker never instantiates an actor and exits after data preparation. Fresh-generation reporting times exact-policy solving/occupancy/sample materialisation; earlier grid compilation was not separately timed and is not included.
