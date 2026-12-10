# Isolated64-state overfit sweep

All nine copies start from the same saved production update0, with fresh Adam and the identical64 fixed training states(32 tied/32 untied). Each completes2000 steps. No production objective, weights, menu, recovery gate or decoder is changed. Every requested snapshot is retained, with no best-checkpoint selection.

## Historical capacity-test settings

The8.322259016e-6 result was a free state-specific IPF projection, not neural training. Learning rate/Adam steps: N/A. Batch: every stock/price state of eight fixed fixtures, no minibatching. Up to100 IPF cycles per state/minimum, conditional-marginal residual early-stop1e-10. It matches exact conditional product-cover marginals and supplies exact minimum group mass through G. The quoted TV belongs to the formerly hardest fixture; worst across the eight was1.35869e-4. The separate neural script specified Adam5e-4,32 sampled states/world and up to2000 policy-KL updates, but did not produce that projection result.

## Fixed objectives and precision

Adam betas(0.9,0.999), epsilon1e-8, no scheduler, no gradient clipping, full64-state batch. (a) uses the unchanged gauge-fixed squared loss and global coefficient0.012883068269834128. (b) keeps that coefficient and replaces each d² by d² when|d|<=10sigma, otherwise20|d|-100; the derivative is2*clip(d,-10,10). (c) uses exact-policy KL alone, coefficient1; no G/phi target participates in its training. Those targets are used only to evaluate its potential errors.

Ragged masks exclude only padded slots. CPU batching matches the original64-state squared loss to2.87e-9 and its gradient to3.92e-7 relative error. The Huber derivative control passes. GPU checks pass for all three losses; maximum measured gradient relative difference4.57e-7. GPU full-batch policy scoring uses measured headroom(619MiB allocated /810MiB reserved in preflight); complete menus and all1331 padded labelled-basket columns are retained. Highest FP32 matmul precision, float64 energies/reductions, no AMP.

## Timing reported before continuing

The first full run((a),LR1e-3) took49.493s. The reported nine-case projection was15.93 minutes, with planning upper19.91 minutes, below3hours. Remaining runs were started only after that report. Sum of measured run times:13.08 minutes(excludes Python/data startup and report work).

The policy-KL1e-3 case was interrupted at1050 by WinError5 replacing a progress JSON. It resumed its saved1000-step actor, Adam and used RNG state after a CPU resume check, preserving earlier metrics. Only metadata replacement got retry handling; the validated numerical/update functions remained byte-for-byte unchanged. Fifty uncheckpointed steps were replayed. Recorded run times exclude the interruption/recovery pause. Original failure records and resume metadata are retained.

The achieved free-fit/exact TV reference on THESE64 states is **0.002134000**, rather than assuming a universal1e-3. This is not a certified minimum-TV bound. Network/free and network/exact TV are both reported. G/phi errors share the original gauge and sigma units. Exact-weighted G uses minimum mass; exact-weighted phi uses each product(minimum,own-cover) category mass. Means are equal-state, with phi averaged equally over products.

## Final2000-step results

| Loss | LR | G RMSE | phi RMSE | Weighted G RMSE | Weighted phi RMSE | Network/free TV | Network/exact TV | G hidden near-bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) Squared | 1e-04 | 4.622738 | 3.066476 | 1.538115 | 3.801549 | 0.177666 | 0.177945 | 61.896% |
| (b) Huber10 | 1e-04 | 4.572012 | 3.111003 | 0.736482 | 4.015057 | 0.171565 | 0.171681 | 57.234% |
| (c) Exact-policy KL | 1e-04 | 10.515384 | 2.892716 | 3.863721 | 3.291641 | 0.112763 | 0.112947 | 58.797% |
| (a) Squared | 1e-03 | 1.310826 | 2.115021 | 0.329451 | 1.689031 | 0.154302 | 0.154484 | 74.128% |
| (b) Huber10 | 1e-03 | 1.279412 | 2.110451 | 0.282179 | 1.268729 | 0.145601 | 0.145993 | 73.999% |
| (c) Exact-policy KL | 1e-03 | 10.624750 | 2.985866 | 4.257838 | 1.604089 | 0.069812 | 0.070006 | 56.768% |
| (a) Squared | 3e-03 | 6.722057 | 3.470073 | 8.713312 | 4.690794 | 0.175420 | 0.175603 | 87.448% |
| (b) Huber10 | 3e-03 | 2.413879 | 1.746402 | 0.788758 | 1.964808 | 0.178954 | 0.179654 | 77.866% |
| (c) Exact-policy KL | 3e-03 | 9.006060 | 2.428813 | 3.669654 | 1.621924 | 0.065566 | 0.065815 | 59.125% |

## Owner pattern assessment

**The third pattern holds in this sweep:** every3e-3 run remains above0.05 mean network/free TV. The best final result is0.065566 from(c) Exact-policy KL at LR3e-03. None of the nine reaches the~1e-3 scale. Policy KL is better than the potential-coordinate losses, but neither it nor Huber eliminates the fitting gap.

This supports a fitting limitation of the current conditioned G/phi network under the tested budget and learning rates. It does not show a mere learning-rate rescaling solves the problem, nor that squared extreme-target residuals alone explain it. The free state-specific potential family remains much closer to exact policy; this result concerns the shared neural prediction of its potentials. Finite2000-step optimization cannot certify that no possible network weights could ever fit. No production fix follows automatically.

## Every requested snapshot

| Loss | LR | Step | G RMSE | phi RMSE | Weighted G | Weighted phi | Network/free TV | G hidden near-bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) Squared | 1e-04 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (a) Squared | 1e-04 | 250 | 8.947762 | 3.431729 | 8.376186 | 4.631258 | 0.226994 | 55.913% |
| (a) Squared | 1e-04 | 500 | 7.757331 | 3.341940 | 6.883539 | 4.463917 | 0.226289 | 58.408% |
| (a) Squared | 1e-04 | 1000 | 5.996292 | 3.306423 | 3.651498 | 4.368077 | 0.199892 | 60.946% |
| (a) Squared | 1e-04 | 2000 | 4.622738 | 3.066476 | 1.538115 | 3.801549 | 0.177666 | 61.896% |
| (b) Huber10 | 1e-04 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (b) Huber10 | 1e-04 | 250 | 9.028355 | 3.436053 | 8.376680 | 4.638126 | 0.220640 | 57.882% |
| (b) Huber10 | 1e-04 | 500 | 7.983986 | 3.346677 | 7.051176 | 4.471695 | 0.221104 | 55.663% |
| (b) Huber10 | 1e-04 | 1000 | 5.990020 | 3.316356 | 3.456384 | 4.414030 | 0.200423 | 58.063% |
| (b) Huber10 | 1e-04 | 2000 | 4.572012 | 3.111003 | 0.736482 | 4.015057 | 0.171565 | 57.234% |
| (c) Exact-policy KL | 1e-04 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (c) Exact-policy KL | 1e-04 | 250 | 11.055537 | 3.433593 | 9.706584 | 4.630048 | 0.182036 | 59.539% |
| (c) Exact-policy KL | 1e-04 | 500 | 10.257910 | 3.327388 | 8.222438 | 4.419929 | 0.166246 | 57.735% |
| (c) Exact-policy KL | 1e-04 | 1000 | 9.666621 | 3.141988 | 5.076973 | 3.968420 | 0.137279 | 57.795% |
| (c) Exact-policy KL | 1e-04 | 2000 | 10.515384 | 2.892716 | 3.863721 | 3.291641 | 0.112763 | 58.797% |
| (a) Squared | 1e-03 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (a) Squared | 1e-03 | 250 | 4.404629 | 2.900469 | 1.469944 | 3.551664 | 0.173316 | 65.806% |
| (a) Squared | 1e-03 | 500 | 3.032960 | 2.623955 | 1.019567 | 2.992612 | 0.168814 | 67.869% |
| (a) Squared | 1e-03 | 1000 | 1.980264 | 2.383387 | 0.625656 | 2.359953 | 0.160226 | 70.917% |
| (a) Squared | 1e-03 | 2000 | 1.310826 | 2.115021 | 0.329451 | 1.689031 | 0.154302 | 74.128% |
| (b) Huber10 | 1e-03 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (b) Huber10 | 1e-03 | 250 | 4.695427 | 2.980955 | 1.745621 | 3.801478 | 0.176125 | 64.650% |
| (b) Huber10 | 1e-03 | 500 | 3.071511 | 2.618594 | 0.931064 | 2.946168 | 0.168433 | 67.153% |
| (b) Huber10 | 1e-03 | 1000 | 1.947976 | 2.333999 | 0.550919 | 2.167996 | 0.153683 | 70.692% |
| (b) Huber10 | 1e-03 | 2000 | 1.279412 | 2.110451 | 0.282179 | 1.268729 | 0.145601 | 73.999% |
| (c) Exact-policy KL | 1e-03 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (c) Exact-policy KL | 1e-03 | 250 | 11.642740 | 3.084074 | 5.386246 | 3.107785 | 0.124691 | 54.731% |
| (c) Exact-policy KL | 1e-03 | 500 | 11.836696 | 3.103991 | 7.362764 | 2.489134 | 0.126596 | 56.474% |
| (c) Exact-policy KL | 1e-03 | 1000 | 11.709453 | 2.875616 | 6.337108 | 1.512010 | 0.082763 | 56.535% |
| (c) Exact-policy KL | 1e-03 | 2000 | 10.624750 | 2.985866 | 4.257838 | 1.604089 | 0.069812 | 56.768% |
| (a) Squared | 3e-03 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (a) Squared | 3e-03 | 250 | 2.561334 | 2.473600 | 1.131610 | 2.603903 | 0.169663 | 71.702% |
| (a) Squared | 3e-03 | 500 | 1.936141 | 2.248590 | 0.935567 | 1.860888 | 0.156073 | 74.974% |
| (a) Squared | 3e-03 | 1000 | 6.846821 | 3.470073 | 8.842355 | 4.690794 | 0.190018 | 86.041% |
| (a) Squared | 3e-03 | 2000 | 6.722057 | 3.470073 | 8.713312 | 4.690794 | 0.175420 | 87.448% |
| (b) Huber10 | 3e-03 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (b) Huber10 | 3e-03 | 250 | 3.496307 | 2.475566 | 0.481542 | 2.451211 | 0.166939 | 69.743% |
| (b) Huber10 | 3e-03 | 500 | 2.672501 | 2.313217 | 0.461557 | 1.712457 | 0.163384 | 72.324% |
| (b) Huber10 | 3e-03 | 1000 | 0.523763 | 2.187075 | 0.228653 | 0.971995 | 0.135665 | 75.259% |
| (b) Huber10 | 3e-03 | 2000 | 2.413879 | 1.746402 | 0.788758 | 1.964808 | 0.178954 | 77.866% |
| (c) Exact-policy KL | 3e-03 | 0 | 12.701654 | 3.467073 | 11.655115 | 4.687184 | 0.256414 | 46.884% |
| (c) Exact-policy KL | 3e-03 | 250 | 11.235458 | 2.408463 | 6.640684 | 1.802396 | 0.137098 | 52.253% |
| (c) Exact-policy KL | 3e-03 | 500 | 10.075285 | 2.580400 | 5.041025 | 1.622621 | 0.089318 | 54.662% |
| (c) Exact-policy KL | 3e-03 | 1000 | 9.148533 | 2.561714 | 3.875559 | 1.609614 | 0.070332 | 57.139% |
| (c) Exact-policy KL | 3e-03 | 2000 | 9.006060 | 2.428813 | 3.669654 | 1.621924 | 0.065566 | 59.125% |

The hidden-unit share counts valid target-minimum queries only, with|tanh|>=0.99. Outputs remain linear and unbounded after hidden tanh. Native probability-mass residuals are recorded for every snapshot; TV normalizes the enumerated native energies ONLY as a diagnostic, without changing the production decoder. The raw residual bounds the TV correction by residual/2 and must be considered when judging very small distances.

Maximum native mass residual across all snapshots:2.2396637e-05. All45 snapshots and raw residuals are in all45_snapshots.csv and case metrics JSON files.

These are known-state training overfit diagnostics, not fresh-world recovery, final calibration or permission to freeze a decoder. Pattern interpretation uses the owner’s stated guides; no production fix or scientific acceptance-threshold change is made.
