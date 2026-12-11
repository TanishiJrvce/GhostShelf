# Copy-only information, convergence and trunk experiments

Owner instructions of 11 December 2026 govern this study. Working diagnostic target: mean exact-policy TV 0.02 from the noise experiment; systematic errors may need tighter agreement. This is not a replacement for production recovery validation.

The earlier width tests widened only the G/phi heads. Item, pool, condition_item and condition_pool stayed width 64, with trainable weights. They did not test enlarged trunk capacity. SiLU is rejected for this study. No production decoder, pilot checkpoint or selection setting is modified.

## Part C — CPU information audit

See [the input and nearest-neighbour report](phase4_information_audit.md). It uses the same 64 fixed training states and the saved best 2b run (LR 0.001, update 2000). No selection worlds enter. Fixed physical scaling, the separate phi condition route, probability weights, common query support and potential gauge are explicit. A cross-product neighbour control is included because phi shares weights across products; its input is not tied to a product index.

Canonical potential slopes are not information-theoretic evidence on their own: canonicalization moves phi means into G and depends on feasible supports, and equivalent policies can have non-unique potentials. The report provides matched canonical network slopes, native network slopes and known-gate controls. All pair details and economic differences are retained.

## Parts B and A — controlled copies

All start from the same update-0-based 2b initialization, with freshly reset tanh heads and fresh Adam. They do not continue from an old constant-learning-rate optimizer. In particular, Bhead4 uses tanh; the old SiLU wide-head weights are not reused.

| Copy | Change | Parameters | Trunk width | G/phi hidden width |
|:---|:---|---:|---:|---:|
| B2b | 2b convergence control | 62,066 | 64 | 64 |
| Bhead4 | 4x wider tanh heads | 158,066 | 64 | 256 |
| A1 | Same learnable 32-dimensional state code to both heads | 68,210 | 64 | 64 |
| A2 | State code to G only | 66,162 | 64 | 64 |
| A3 | State code to phi only | 66,162 | 64 | 64 |
| A4 | Item, pool, condition_item, condition_pool widened to 256 | 667,250 | 256 | 64 |

New head-input columns initially have zero weights. The state codes use identical seeded nonzero Gaussian initializations in A1/A2/A3; zero codes and zero outgoing weights together would block their learning, so that initialization is deliberately avoided. CPU checks confirm nonzero code gradients on the second update. State codes require private fixed-state IDs and are explicitly invalid for production inference.

A4 retains the original 64-coordinate blocks and initializes additional hidden units independently; extra head-input connections start at zero. Heads remain 64-wide, with input dimensions expanded to 260 (G) and 296 (phi) to accept the 256-coordinate trunk. The initial potential discrepancy is below 1.06e-7 sigma units from FP32 matrix-shape rounding, not a claim of bit identity. CPU checks confirm gradients reach the added trunk units.

Common training: same 64 states (32 tied, 32 untied); exact-policy KL only; full batch; no gradient clipping; Adam betas (0.9, 0.999), epsilon 1e-8. All ten thousand optimizer updates use

`lr(k) = 1e-5 + 0.5*(1e-3 - 1e-5)*(1 + cos(pi*(k-1)/9999))`.

Thus updates 1 and 10,000 use exactly the requested endpoints. Exact-policy TV is read from the same logits as each training forward, so the best TV and step are tracked over every step 0–10,000 without an extra decoder pass. Reports are saved at 1,000, 2,000, 5,000 and 10,000. The native probability-mass residual remains reported; normalized TV alone does not certify likelihood precision.

Checkpoint latest/best contains actor, Adam, cosine position and RNG state. Durable latest/best files are written every 500 updates; report-step checkpoints are retained separately. Selection worlds, held-out worlds and production inference results choose no copy or checkpoint.

## Execution and recovery

CPU checks and CPU/GPU precision checks for all six copies passed. Only the full B2b timing run starts first. Its measured runtime and the projected total must be reported before the remaining five full runs.

The first command-session worker was externally terminated after logged step 2100, without a Python/CUDA traceback. Its durable checkpoint 2000 and best checkpoint 1992 were retained. CPU replay at 2001/2002 passed; the restored GPU forward matched the old log exactly (KL and TV differences zero). Adam was not reset. The recovered worker runs as a hidden native Windows process with separate resume logs; original logs remain preserved. Timing reports distinguish active segments, replay and external downtime.

The worker holds scoped Windows power requests and changes no power-plan settings. A label correction was identified: the original frozen helper requests type0(DisplayRequired), not type1(SystemRequired), plus type3(ExecutionRequired). The requested explicit SystemRequired protection is now provided by `hold_phase4_system_awake.py`, bound to the live worker handle with a zero-polling kernel wait; it releases requests automatically when that worker exits. Its explicit SystemRequired=1 and ExecutionRequired=3 API calls and cleanup passed. Numerical sources, weights, optimizer and schedules were not changed or restarted for this correction. See [Microsoft’s request types](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-powersetrequest). The administrator-only `powercfg /requests` listing was unavailable. AC was subsequently confirmed connected/battery100%.

## A4 latency and interpretation

After both B2b and A4 finish, compare their native basket-distribution forward times on one independent synthetic basket each at 3, 10 and 50 products, with identical menus/stocks/price and precomputed independent conditioning. CPU timing precedes GPU timing. No joint basket enumeration is used. J greater than 3 is runtime extrapolation, not accuracy validation. The ratio concerns the decoder component, not full Phase 5 filtering cost.

Report the owner's four diagnostic patterns using measured best and final TV, with A2/A3 locating which head benefits from state identity. The C steepness distributions and pair differences accompany the interpretation. No numeric definition of "extreme" steepness is invented after seeing results; report target/reference ratios and any judgement explicitly. These diagnostic patterns may overlap and are not a production acceptance gate.

All outputs: `results/p4/projection_distillation/convergence_information/`. Entry points: `audit_phase4_head_information.py`, `run_phase4_information_convergence.py`, its checkpoint-preserving `resume_phase4_information_convergence.py`, and `benchmark_phase4_wide_trunk.py`.
