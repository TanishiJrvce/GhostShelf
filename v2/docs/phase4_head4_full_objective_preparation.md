# Prepared head4 full-objective contract

Current head4 run is unchanged: exact-policy KL only, final30000 is the result. This separate prototype has no production training launch entry point. CPU/GPU preflights are disposable20-update copies, not model-selection candidates. Preflight initialization is fixed checkpoint15000; a future launch requires owner confirmation and calibration at the approved initialization.

## Exact production definitions

Policy KL is exact || network. In phase4_head4_engine.backward:

```python
loss=(target*(target.clamp(min=torch.finfo(target.dtype).tiny).log()-clean)).sum()/count
```

Impossible actions contribute zero because teacher mass is zero. Native network probabilities are used, not post-hoc renormalized probabilities. The policy sampler uses32 logical worlds (16 each basket size),32 states/world,1024 examples,70/30 exact stationary/uniform states.

The prior full-objective production implementation in phase4_posterior_policy.policy_loss_logged computes matched-member conditional KL:

```python
mass=p.sum(0)
truth=torch.where(mass[None]>0,p/mass[None].clamp(min=torch.finfo(p.dtype).tiny),0)
predicted=safe-torch.logsumexp(safe,0,keepdim=True)
ratio=(mass*.5*(truth*(truth.clamp(min=torch.finfo(p.dtype).tiny).log()-predicted)).sum(0)).sum(-1).mean()
loss=(kl+ratio)/2
```

Here p and q are the two members' exact probabilities and neural log probabilities on the SAME physical stock/price states and complete labelled basket actions. Normalizing q across members compares log probability differences, equivalently pair odds. This is not two unrelated action-KL terms. Pairs differ by K+0.5 or product1 usage+0.5. Four pairs total, eight matched logical worlds. States are sampled from the mean of both members'70/30 occupancy mixtures. Ordinary policy KL uses each member's importance ratio occupancy_member/mixture; pair KL uses the symmetric state mixture directly and action mass0.5*(pA+pB). Pair losses average across pairs, policy losses across logical worlds. The original code sums(kl_J+ratio_J)/2 over J2/J3, giving equal policy/pair component weights before history is added.

Posterior KL is exact joint posterior || neural joint posterior over product1 usage x K, with identical uniform candidate prior and uniform hidden starting-stock integration, full156-week histories. phase4_posterior_supervision.posterior_kl:

```python
per_history=(e.exp()*difference).sum(-1)
return per_history.mean(),per_history
```

The full-history cache has8 histories/world. Original training draws one history/world/update, alternates basket sizes, draws one J2 history world or two J3 worlds, averaging the two J3 worlds at aggregate2x weight. Every history is156 weeks; no52-week windows are substituted. The prototype preserves this schedule and uses the existing256 full-history worlds plus the existing297 policy worlds. It adds no newly generated worlds to this preflight. Original periodic monotonicity checks are not an implicit fourth term in the owner's requested three-term prototype.

## Prepared prototype

The policy pool retains every candidate/action/stock state. Matched candidates come from the same existing world grid: adjacent K cells or adjacent usage cells. Each basket size has one pair of each kind plus12 unpaired logical worlds per update. Candidate/stock selections use fixed recorded seeds; validation, fresh, historical evaluation and selection worlds are excluded. Ragged exact-conditioning stock tables are padded consistently with the independent-value grids; valid physical lookups and menu masks are unchanged.

Initial global component weights are set from the RMS parameter-gradient norm over two fixed initial batches (one history update of each basket size). Policy coefficient is1; pair and posterior coefficients are initial_policy_RMS_norm / their own initial_RMS_norm. Thus all three weighted aggregate initial norms agree. Weights are frozen thereafter, not adapted to losses or fresh-world outcomes. Numeric weights are reported only after calibration actually passes.

No clipping is applied to individual components or their sum. Raw/weighted component norms, parameter-group norms and pairwise gradient cosines are logged before combination. Their weighted sum is passed directly to Adam. Intrinsic cancellation is visible; clipping cannot hide or rescale away one component. No PCGrad, per-tie weighting or other objective is added.

The float64 likelihood/filter adjoint is evaluated on CPU. Query-logit vector-Jacobian replay runs on CPU/GPU as selected, retaining gradients through posterior normalization. This keeps the full hidden-stock inference while bounding shared GPU memory. Prototype microbatch4 preserves32 worlds x32 states; it is an accumulation choice, not a reduced batch.

Shared GPU preflight is authorized only for gradients, numerical agreement and memory, combined memory <=5800MiB. Its time is provisional. GPU work is paced to a low duty cycle and remains subject to the owner's5percent training-time guard. Unshared timing must be remeasured after head4 finishes before any launch decision.

## Current preflight status

The initial5percent guard paused background work at a6.58percent slowdown. The owner then authorized a10percent target and15percent lowest-priority-first emergency rule. A is complete. The disposable one-updateCPU check passed, and the full20-updateCPU preflight is now running; GPU agreement and20-update summaries are not claimed before completion. Initial raw RMS gradient norms: policy1.1135868494, matched pair0.7192657092, posterior33.525132068. Fixed coefficients: policy1, matched pair1.5482273591, posterior0.03321647912; weighted initial RMS norms all1.1135868494. Other workers remain intentionally paused in the owner order A -> C -> B. Current head4 continues unchanged. Prepared code: phase4_head4_full_objective.py and preflight_phase4_head4_full_objective.py. No production training was launched.
