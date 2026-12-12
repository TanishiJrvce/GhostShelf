# Head4 final: identical-product scale diagnostic (queued)

Owner-authorized CPU diagnostic after head4 completes update30,000 and its final evaluation. This is independent of checkpoint selection, training and all acceptance decisions. It is not a K-recovery authorization for other checkpoints or heterogeneous fresh-world sweeps. Repeat on the eventual final decoder later.

- Frozen head4 checkpoint30,000, exact SHA256 recorded before any evaluation.
- Capacity2, quantum0.5, flat menu, three price regimes and fixed remaining primitives from the verified symmetric scenario.
- Product counts3,5,10,15; four new recorded worlds per count, eight exact-simulated156-week histories per world.
- True K ~ Uniform(0,4); sigma ~ Uniform(0.05,0.30); identical per-product usage drawn from{0.5,1}, the capacity2 design support. World/history seeds and actual values are pinned in protocol.json before final weights exist; zero overlap against the retained training/evaluation and expanded-world registries.
- Full joint candidate grid: K={0,0.5,...,4} x usage={0.5,1}; uniform joint prior, usage marginalized when reporting K. Here usage is COMMON to every identical product; changing focal usage alone destroys exact exchangeability and is a different diagnostic. No candidate-grid reduction.
- Starting stocks are recorded and known to inference. For EACH candidate usage, reconstruct the stock path from the same recorded initial stocks and purchases. Capacity-infeasible paths have exactly zero likelihood. No hidden-stock filter or true-usage stock-path substitution.
- Labelled observed-basket likelihood uses macro probability / labelled multiplicity. Work stays in log space. Exact and neural inference share histories, known stock, price sequences and prior.
- TV is evaluated at the true world's parameters, weighted by exact stationary macro stock/price occupancy (sparse transition, stationary residual checked). Macro neural scoring relies on exchangeability; simultaneous product relabelling and total probability are checked. All macro actions are retained.

Report each world and equal-world pooled occupancy TV; RMS K displacement from exact, signed neural-minus-exact K bias, exact/neural nominal90 coverage and interval width. Save every candidate likelihood curve, histories, known initial stocks, exact solve, occupancy weights, TV by state, scenario and checkpoint checksum incrementally. Numerical failures are errors, never passing records. Four worlds/32 histories per size are an early-warning sample, not a precise population-coverage claim. The 0.5 K grid limits interval resolution; true K is continuous.

Identical products produce frequent ties in the earliest runout, especially during synchronized cycles. This deliberately stresses tie handling; it is not a representative store. J>3 extrapolates beyond head4's trained basket sizes. It supplies no arbitrary heterogeneous-basket guarantee.

## Execution and timing boundary

Entry: `scripts/diagnose_phase4_head4_identical_scale.py`. Preparation and the small CPU correctness dry run are complete; no scale inference has started and no GPU is used.

After the main manifest is COMPLETE (including final evaluation), the existing scheduled checker starts ONE hidden, IDLE-priority CPU worker `--stage first`, with BLAS/Torch threads1 and CUDA disabled. It runs J3,5,10 in order and checkpoints each world/candidate. Report each finished size when available. At the first-block boundary it exits with AWAITING_PRE15_TIMING_REPORT. Report measured per-size wall times before writing a checksum-linked pre15_timing_reported.json and launching `--stage 15`. No further owner approval is implied by this reporting boundary. Never overlap duplicate scale workers. Inspect errors before operational resume; reuse closed per-world and per-candidate results. No change to either current training or C1/C2 precision gates.

For future interruptions, per-world `seconds_this_invocation` excludes earlier interrupted work; report that caveat and count saved candidates. Do not silently call a cached resume a cold-run runtime. Larger-J projections must distinguish prior standalone exact-solver timings from measured full decoder/inference times.

## CPU correctness evidence

- J2: aggregated/labelled policy max TV 2.61801648069e-12; full candidate-specific known-stock likelihood max absolute difference 3.00133251585e-11; stationary residual 9.5559563973e-13.
- J3: aggregated/labelled policy max TV 9.22198840729e-13; full candidate-specific known-stock likelihood max absolute difference 3.7175595935e-10; stationary residual 9.55641053416e-13.

True-usage stock replay and an impossible-capacity path check also passed. These checks validate the diagnostic mechanics, not head4's uncomputed scale accuracy.
