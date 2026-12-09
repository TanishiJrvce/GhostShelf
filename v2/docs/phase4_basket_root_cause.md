# Why the basket actor fails V1

CPU diagnosis, 8 December 2026. Production implementation, weights, simulation settings and numerical validation outputs were preserved. Disposable fits below are diagnostic experiments and were never saved as the decoder.

The principal measured failure is **underfitting the shared-cost joint policy during compression into the reusable neural actor**. The simulator and small joint planner can solve the problems. The reusable network has not learned their answers accurately, including on worlds used during training. Current evidence does not establish a fundamental impossibility of the four-plan policy family or the project's whole-trip economic model.

## What fails

The untouched raw-actor gate reports mean action-distribution total variation 0.13882 for two products and 0.20152 for three, versus a 0.03 limit. These are distribution errors, not percentage errors in average cost. Source: [basket_v1.json](../results/p4/basket_v1.json).

In eight sampled training worlds per basket size, mean TV is 0.14592 and 0.20567. These diagnostic samples are small and purposively selected, not estimates over all training worlds. They nevertheless establish substantial training error. The problem cannot be explained solely by overfitting or failure to generalize to new parameter settings.

## Controlled localization

The following are two difficult held-out worlds, not the average test buyer:

| Experiment | Two products, world8 | Three products, world23 |
|---|---:|---:|
| Deployed raw actor | 0.29620 | 0.44050 |
| Same world, shared K set to zero | 0.000000034 | 0.00237 |
| Actor supplied exact independent-product baseline values | 0.29620 | 0.44024 |
| Oracle corrects only trip/no-trip probability | 0.22625 | 0.34845 |
| Known equal-quantity pack-price identity enforced | 0.29619 | 0.44042 |
| Immediate K added to independent continuation values, no learned correction | 0.38188 | 0.51652 |

Removing shared K while holding the remaining primitives fixed almost removes the error. The main missing behavior is joint coordination induced by a shared trip cost. A buyer changes not only whether to visit this week but which products and quantities to include to alter future visits. The price regime and potential shortages also affect that timing. Charging current K correctly is insufficient if future inventory choices are valued independently.

Exact independent baselines do not repair the main failures. There is a smaller baseline issue on some K=0 three-product settings because basket capacities extend below the single-product training range. That is real, but its magnitude is much smaller than the dominant positive-K failure.

Correcting the trip gate alone leaves large errors. The missing behavior also concerns basket contents and quantities conditional on a visit. Increasing a scalar trip penalty alone would therefore leave the policy inaccurate.

An illustrative three-product state has stock [2.5,1,2], potential weekly usage [1.5,1.5,1.5] and an announced price cycle. The exact model assigns skipping probability 0.9999899; the actor assigns 0.0059768. The exact model permits costly lost usage when stock is insufficient; this example must not be described as a buyer with ample stock of every product. It is a specific failure to reproduce the model's joint timing/cost tradeoff, not an observed claim about market buyers. Its population incidence is unknown.

## Representation versus learning

For the worst four individual states in each difficult world, free state-specific mixture parameters fit the target nearly exactly. More importantly, a separate experiment selected six states per world with target action entropy above 0.2 nats, avoiding only deterministic examples. With the trip probability supplied exactly, four freely fitted plans achieve mean TV 0.000283 for the two-product states and 0.003238 for the three-product states. Both are far below the gate's mean tolerance. One plan also fits these examples reasonably well. These tests do not prove universal representational sufficiency, and they do not prove that the shared neural feature map can express every state-to-policy mapping. They do reject a gross four-plan capacity ceiling as the explanation for these tested failures.

Fitting a disposable copy of the actual neural actor to one full world for 200 CPU updates reduces TV from 0.29620 to 0.00629 for the two-product world and from 0.44050 to 0.15424 for the three-product world. The latter is still falling at the endpoint and remains a failure. This supports underfitting/optimization difficulty and shows that simply copying the current training schedule is inadequate. It does not establish that longer training alone solves the three-product problem.

The latest 6,000-update training pass samples 512 worlds. A world receives 11.72 updates on average, with 1–22 updates in that pass. Earlier warm-start training adds exposure; these are not lifetime update counts. Each update averages all price/stock states of a single world, and sequential worlds have different targets. The code does not report complete training-distribution V1, stop when that fit converges, or select the best raw actor using its own validation accuracy. It saves the last actor. The reported loss snapshots also include world-specific target entropy, so large differences between those losses alone do not prove unstable optimization.

## Where the implementation places the burden

In [phase4_basket.py](../scripts/phase4_basket.py), `local_economics` computes continuation values from independent products at K=0. `TripPolicy` adds a learned per-item score residual and a learned trip correction, scaled by K/sigma. All shared-cost future coordination must be absorbed by these residuals and their pooled current-state features. It does not directly evaluate a learned joint value at the whole basket's successor stocks.

The `BasketValue` class exists but is unused by [phase4_train_basket.py](../scripts/phase4_train_basket.py). That trainer computes joint values through a dense simulated planner and compresses the resulting policy into the actor. A joint critic is therefore not currently being trained. A policy can in principle learn joint behavior without one; the diagnostic result is that this implementation has not learned it accurately.

The residual's K/sigma scaling makes calibration demanding. At K/sigma=50, an error of 0.02 in a dimensionless residual changes a logit by 1, multiplying corresponding odds by about 2.72. Economic sigma is part of the buyer model, so increasing it to make the gate easier would change the model rather than resolve the fitting failure. The evidence establishes sensitivity and underfit; it does not identify one optimizer hyperparameter as the sole cause.

## A separate economic-structure defect

Two pack compositions that deliver the same physical basket have the same successor stocks, holding, shortages and trip/line costs. Their log odds must depend only on the cash-price difference divided by sigma. The action residual currently also takes immediate-cost features, allowing it to alter this known price relationship.

This identity is violated in the difficult worlds: mean absolute implied cash errors are about 0.104 and 0.070 in the global money units, while the planner's corresponding numerical errors are below 3e-8. Correcting this identity while preserving total probability for each physical basket reduces overall TV only from 0.296196 to 0.296191 and from 0.440495 to 0.440424. Thus this is a genuine structural defect, but it explains very little of the measured gate failure in these examples. It should not be presented as the sole root cause. All projections respect feasible-action masks and preserve probability mass.

The mixture plans are unequally used, but the examined worlds show roughly 2.3–3.0 effective plans. Complete collapse to one plan is not supported by these measurements. The previously corrected normalization issue should not continue to be blamed for all remaining error.

## Why the hybrid passes

Starting from independent-product values plus current K, with no learned shared-cost correction, the small-basket planner converges to the same final policy in 6 and 8 iterations in the two difficult worlds. Its TV relative to the learned-start converged solution is about 3e-13 and 2e-12. The learned actor is unnecessary for those final small-basket answers.

The hybrid pass therefore verifies the small planning implementation; it does not validate scalable RL-policy accuracy. Dense joint planning performs the computation missing from the reusable actor. Phase 4's whole-trip scalable component remains unfinished despite the valid `PASS_VALIDATED_DOMAIN` status of the explicitly limited hybrid artifact. Phase 5 full-market inference must not assume the actor has passed V1.

## Implication for repair

Keep the agreed whole-trip architecture and economic sigma. Preserve known cash costs and equivalent-successor-stock identities in the parameterization. Make the shared-cost joint continuation effect a learnable, reusable object rather than relying on loosely constrained corrections to independent choices. Establish that the raw actor fits representative training worlds, including small CPU examples with shared costs, pack choices and anticipated prices, before scaling training. Evaluate raw-actor validation separately from any planner-assisted result. The present evidence does not justify changing the gate, increasing mixture count by default, or assuming more GPU time alone will solve the problem.

Evidence and reproduction:

- [Root-cause diagnostic records](../results/p4/diagnostics/root_cause.json)
- [Controlled mechanism and capacity experiments](../results/p4/diagnostics/mechanisms.json)
- [CPU probe](../results/p4/diagnostics/cpu_probe.json)
- `python v2/scripts/diagnose_phase4_basket.py --dry-run`, then `python v2/scripts/diagnose_phase4_basket.py`
- `python v2/scripts/diagnose_phase4_basket_mechanisms.py`

All diagnosis uses CPU and bounded small-basket workspaces. Exact policy targets in disposable fitting experiments are diagnostic evidence only. No production training was performed and no production weights were replaced.
