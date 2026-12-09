# Requested Phase 4 sigma-unit / policy-only test

**PASS on all eight fixed training worlds.** A single shared critic reaches mean action-distribution TV 0.00944809 versus the independent exact solver; the worst world is 0.02714282. Every world is below the owner's 0.03 threshold. This is a training-fit test, not held-out validation or a completed Phase 4 decoder.

| Fixed world | Products | Mean TV versus exact solver |
|---|---:|---:|
| 0 | 2 | 0.00625362 |
| 1 | 2 | 0.00317734 |
| 2 | 2 | 0.00376813 |
| 3 | 2 | 0.00706647 |
| 4 | 3 | 0.00636633 |
| 5 | 3 | 0.01184978 |
| 6 | 3 | 0.02714282 |
| 7 | 3 | 0.00996023 |

The model passed after 2,300 optimizer updates. Training took 434.19 seconds (7.24 minutes); total fit elapsed time was 438.37 seconds and peak CPU working set was 832.71 MB. No GPU training or 512-world training was performed.

## What was tested

- The critic predicts the K-induced continuation effect directly in sigma units: `V = V0 + sigma * g`. There is no K/sigma learned-output amplification. Subtracting the same network's K=0 output enforces the independent-product limit continuously; price-specific zero-stock centering removes irrelevant offsets.
- Every learned head is free of `1/(1-beta)` output multipliers. The phase head is added directly. The count head uses a bounded trip-frequency difference rather than a horizon-sized discounted count. Economic discounting remains in the simulator and known continuation calculation.
- Training uses only policy agreement (KL/cross-entropy) with the known-model maximum-entropy planner. There is no value-level loss or pretraining. Planner labels agree with the independently implemented exact solver within the explicit reference check.
- Each update covers 32 balanced draws from the eight fixed worlds: four copies of every world. Since all states/actions are evaluated, repeated draws are coalesced into the mathematically identical full-eight-world mean gradient. There are **eight unique worlds**, not 32 independent worlds, in this fitting test. A larger-world training run must use 32 actual world draws per update.
- All eight worlds share one width-96 network, with Adam learning rate 0.001 for all heads and seed 97314. The worlds are indices 1–4 from each of the two-/three-product training generators (seeds 107316/107317), use the original capacity 2–4 domain, include all five menu types, and have nonzero shared K. There is no world-specific network, embedding or lookup-table parameter.

Known immediate menu costs, feasible actions, shared trip charges, physical transitions, beta and economic sigma were retained. Prediction evaluates learned continuation effects once; it performs no joint policy iteration. Model features derived from fixed independent baselines and grid physics are cached; learned computations and gradients remain live.

Sigma units do not force numerical outputs to magnitude one: the exact stock-centered effects in these worlds have per-world maxima ranging from 6.25 to 53.36 sigma units. Outputs were not clipped to [-1,1]. The test removes artificial output gain without imposing a false bound on the economic value effect.

## Verification and saved state

The successful checkpoint is [best_critic.pt](../results/p4/sigma_policy_test/best_critic.pt). It was reloaded and all eight exact-reference scores reproduced with maximum difference 0.0. [Fit evidence](../results/p4/sigma_policy_test/eight_world_fit.json), [history](../results/p4/sigma_policy_test/fit_history.json), [world definitions](../results/p4/sigma_policy_test/fixed_worlds.json), [reload evidence](../results/p4/sigma_policy_test/checkpoint_verification.json).

The code executed during training is preserved under `results/p4/sigma_policy_test/training_source`, matching the recorded experiment hashes. A post-run API guard now rejects the legacy K-scaled table evaluator, which would otherwise multiply sigma-unit outputs by the wrong scale. The guard changes no learned calculation or parameter; the reload verification confirms unchanged results with the current code. Use the critic's `forward` or `phase4_sigma_critic.value_table` API.

All 31 Phase 4 CPU fixture tests passed after this change, including cached/direct value-and-gradient agreement, money-scale invariance, the exact K=0 limit, unamplified unit head output and rejection of the incompatible legacy evaluator. These fixtures do not establish unseen-world accuracy. [Captured test summary](../results/p4/sigma_policy_test/cpu_tests.log).

From the repository root, reproduce this test with the existing isolated environment:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase4_sigma_test.py --stage dry
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase4_sigma_test.py --stage fit --steps 3000
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/verify_phase4_sigma_checkpoint.py
```

The original failed broad critic and historical hybrid artifacts remain unchanged. This combined test shows that the revised parameterization/training can fit a shared set of eight worlds; it does not isolate which individual change caused the improvement. The next test is generalization under broader shared training, followed by the compressed actor's independent probability/sequence V1. Conditioning on observed trip weeks was not used in this experiment.
