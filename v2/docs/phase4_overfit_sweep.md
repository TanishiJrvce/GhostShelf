# Owner-authorized isolated overfit sweep

Production remains stopped. No sweep copy is promoted and no production
architecture, objective, checkpoint, recovery gate or menu is changed.

## Earlier capacity result: what actually ran

The8.322259016e-6 TV result is from
`scripts/check_phase4_runout_product_capacity.py`, stored in
`results/p4/history_training/runout_product_capacity_cpu.json`. It is a FREE
state-specific iterative-proportional-fitting projection, not Adam training.
There is no learning rate or neural step count. It evaluates all stock/price
states of eight fixed training fixtures, with up to100 IPF cycles per
state/minimum and an early-stop absolute conditional-marginal residual1e-10.
It matches exact conditional per-product-cover marginals, with G supplying
the exact group mass at each minimum. The8.322e-6 is the mean TV for the
formerly hardest three-product fixture. The worst mean across all eight
fixtures is1.35869e-4. Residual/cycle-limit limitations are retained.

The separate neural-fit script `fit_phase4_runout_product.py` specifies Adam
LR5e-4, up to2000 updates,32 sampled states per each of eight worlds, policy
KL equally weighted across basket sizes, and gradient clipping at10. It did
not produce the quoted8.322e-6 projection result. No completed fit manifest
for that separate script was found in the active result directory.

## Frozen sweep design

Nine fresh copies of the SAME saved distillation update0. All use the same
64 fixed accepted training states from
`projection_distillation/mechanics_diagnostics/fixed_states.json`,32 tied
and32 untied, full batches,2000 Adam steps, betas(0.9,0.999),epsilon1e-8,
no other losses, no gradient clipping and no scheduler. LR takes1e-4,1e-3,
3e-3 independently. Record every requested metric at0/250/500/1000/2000.

Loss(a) is the unchanged gauge-fixed per-state/per-product squared G/phi
loss, including its existing global coefficient0.012883068269834128.
Loss(b) changes only each squared residual penalty: d² for|d|<=10sigma;
20|d|-100 otherwise. This preserves the quadratic branch and gives linear
tails, rather than killing the gradient by clipping the residual value.
It retains the same global coefficient and state/category weighting.
Loss(c) is exact-policy KL only, coefficient1, on every feasible labelled
basket in each state. No G/phi target enters its training loss; those targets
are used only to report the requested diagnostic errors.

All worlds retain complete menus, independent values and shared trip cost.
Padded ragged target slots carry zero loss weight; no real target/category,
state or feasible basket is dropped. Plain and probability-weighted G/phi
errors use the same fixed gauge as before. For phi, exact probability weights
are the joint-policy masses of each (minimum,own-cover) category, separately
per product. Average squared errors equally over states, then take the root.
TV is reported against both the free-fit and exact policies, with the
achieved free/exact reference on THESE64 states separately recorded; this
is not a certified minimum-TV lower bound. Native probability
mass residuals are exposed; normalized energies are used for diagnostic TV.
G hidden near-saturation means|tanh|>=0.99 on valid target-minimum queries.

## Timing and precision before scaling

CPU validation compares the batched squared loss and full gradient to the
original64-state loop. A derivative control verifies the requested Huber
tails. GPU use follows CPU/GPU loss/gradient precision checks for all three
objectives, highest FP32 matmul precision, float64 potentials/reductions and
no AMP. Memory and update timings are measured before scaling. The initial
GPU eight-state chunk was measured and preserved; sufficient headroom permits
the full64-state GPU pass, which is revalidated against the CPU reference.

The first FULL timed2000-step run is squared loss at LR1e-3. Report its
elapsed time and a nine-run projection BEFORE starting the remaining cases.
If the projection exceeds3hours, complete LR1e-3 for all three losses first,
as directed by the owner. Otherwise complete all nine; the planned order is
central LR first, then3e-3, then1e-4. Each case keeps its final2000-step
result and every requested intermediate; no best-checkpoint selection.

Interpret the patterns using the owner's diagnostic guides(near-free fit at
higher LR; Huber/policy-only success; or all high-LR runs above about0.05 TV).
These guides are not a change to Phase4 scientific acceptance criteria.
Finite-budget failure is reported as a fitting limit under this setup,
not a proof that no weights in the architecture can ever represent a policy.
