# Sequential likelihood repair

This candidate addresses two distinct measured weaknesses: joint-policy representation and parameter-likelihood ratios. It preserves the agreed single-product DP / whole-trip maximum-entropy decoder architecture, and trains only in simulation. Historical actor/checkpoint results remain unchanged. No success or decoder freeze is implied by this implementation note.

## Joint policy

`phase4_sequential_actor.py` factors the complete basket probability by the probability chain rule. Each product choice depends on the current whole-basket stock/economics and the physical quantities selected earlier. Full joint action enumeration is unnecessary when sampling or scoring an observed basket. This removes the four-component conditional-independence restriction and retains more information than a function of earliest runout alone. It does not establish that this finite network will fit the required domain; measured fit and recovery are still required.

Start from normalized independent-product probabilities b_j derived from their exact known Q costs. Before any positive purchase, the remaining independent products have partition `Z_suffix = P(all zero) + exp(-K/sigma)*P(any positive)`. The baseline conditional weight for zero is `b_j(0)*Z_next`; the weight for a positive choice is `b_j(a)*exp(-K/sigma)`. After any earlier positive purchase, the baseline conditional is simply b_j. Normalize each conditional and add learned dimensionless scores that subtract the same network at K=0. These scores contain no learned horizon multiplier. Monetary units enter only through the exact costs divided by sigma and normalized physical/economic features.

Prefix features use physical quantities and successor stock, never chosen pack cash or composition identity. Thus two compositions with identical quantities have identical future conditionals and score corrections; their joint odds retain the known cash difference divided by sigma. At K=0 all learned corrections cancel exactly.

The current prototype recomputes prefix embeddings and suffix charges during sequential scoring, so its observed-basket implementation has polynomial prefix overhead (quadratic in J), despite avoiding exponential basket enumeration. Cache these summaries before claiming linear large-basket runtime. No large-basket accuracy or runtime claim is currently made.

## Policy training

`train_phase4_sequential.py` implements full enumerated-policy agreement for the fixed small reference worlds, with 32 balanced fixed-world draws coalesced into eight distinct worlds. Best/latest checkpoints are retained. `train_phase4_sequential_conditional.py` continues from that checkpoint using an unbiased chain-rule equivalent objective: sample the preceding choices from the teacher, then use its exact conditional distribution over the next choice. The network no longer evaluates every full basket in each update, allowing 128 state draws per world instead of 16. The initial eight-world run is preserved with an explicit stopped-for-optimization status; it is not labelled successful.

CPU economic checks reproduce the independent limit and pack odds to errors below 4e-14, with finite gradients. The full-menu adapter `phase4_complete_world.py` integrates arbitrary compiled breaks and variable pack counts, regime-specific validity and the complete differentiable independent DP. Its representative two-break/three-pack CPU fixture passes normalization, finite gradients and 22 exact pack-odds checks. This is input integration evidence, not full-menu V1 generalization.

## Parameter explanations

`phase4_likelihood_agreement.py` compares both policy probabilities and the posterior probability of each setting in a balanced pair of simulated worlds. For action a, target marginal probability is `(p0(a)+p1(a))/2` and target parameter posterior is `p0(a)/(p0(a)+p1(a))`. Its posterior KL explicitly penalizes wrong likelihood ratios, including the case where aggregate purchase frequencies agree. The sum of policy KL and this posterior KL emphasizes inference while keeping proper scoring objectives. No probability floor or arbitrary log-ratio clipping is applied to learned predictions; removing positive target support raises an error.

`train_phase4_matched.py` creates matched worlds with varying K and consumption, keeping state/action identities aligned. It uses 16 pairs (32 distinct worlds) per update. Fresh shards have new seeds, separate selection seeds, and atomic data/checkpoint writes. Old worlds are not reused thousands of times. CPU preflight measures target generation and updates; a dedicated GPU probe measures memory and runtime. Broader training is gated on the CPU/GPU probes and the fixed-world fit. It does not read final V1 worlds.

The parameter-posterior loss is conditional on a common observed state. It cannot replace the hidden-stock history recovery experiment: different consumption values induce different latent trajectories. `calibrate_phase4_sequential.py` runs the same downstream recovery experiment on an immutable checkpoint snapshot, retaining the previous actor calibration. Full encoder recovery and inferred-economic counterfactuals remain separate required work.

## Worktree and preservation

The new worktree initially contained LFS pointers for trained weights. Only the required existing checkpoints were copied from the original checkout, after checking their SHA-256 against their LFS object IDs. The existing local PyTorch installation is reused through PYTHONPATH; no second installation was made. Existing Phase 3 CSV modifications and the untracked runout implementation were present before this repair and are left untouched. A separate runout job was discovered active; it was not stopped or modified by this work.

Repair branch: `codex/phase4-likelihood-repair`. `save_sequential_progress.py` produces immutable load-verified checkpoints while training continues. Check current JSON manifests and history for numerical progress; RUNNING is not PASS.
