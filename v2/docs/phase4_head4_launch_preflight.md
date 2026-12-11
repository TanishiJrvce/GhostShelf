# Head4 launch preflight and durable-run contract

The owner approved exceeding24hours and authorized automatic launch after correctness checks. No model,batch,pool,menu,precision or30000-update reduction.

## Timing

GPU-resident policy/occupancy/world and required fixed-sample payload:3399.5MiB. Preload:55.0s. All training policies and occupancy weights are resident; nontraining evaluation rows are the already pinned64 samples/candidate, with unused full tables retained unchanged on disk. No downcast. Current inputs/metadata are packed into typed buffers rather than thousands of separate GPU allocations.

| Update component | Optimised median seconds |
|:---|---:|
| CPU sampling (separate measured draws) | 0.000988 |
| CPU->GPU index transfer | 0.000397 |
| GPU batch assembly | 0.019303 |
| Forward/backward | 3.148161 |
| Norm telemetry | 0.001866 |
| Adam step | 0.001071 |
| Full update | 3.172144 |

Twenty identical update pairs against the CPU-policy reference path: loss relative error0; float64 gradient relative error0; float32 relative/max-absolute errors0. Identical RNG draws and target values. Parameter/architecture/batch unchanged. The older unoptimised real loader had median1.6841s/update in loading/collation. Resident/reference comparisons reuse CPU metadata while establishing the same mathematical path; do not mistake their cached reference timings for cold disk loading.

Per scheduled full evaluation compute estimate:head4 460.2s (~7.7min); baseline 263.0s (~4.4min). New mandatory lossless state/potential archives add compression/I-O overhead. The measured30000-update +4 evaluation +baseline projection is 27.0hours; allow additional time for archiving,thermal variation and checkpoints. Above24hours is explicitly approved. Peak allocated4789.2MiB,reserved5124.0MiB; no resource shrinking. Driver allocations may add overhead, logged separately by nvidia-smi.

## Durability and system protection

Every1000updates plus7500/15000/22500/30000 is kept, including all weights,Adam,numpy/CPU/CUDA RNG,schedule/source and visitation counts. CPU save/resume test has zero loss and parameter difference on the next update. File writes fsync before atomic replacement. Automatic recovery is event-driven and duplicate-protected; a Windows per-user scheduled task handles login/recovery triggers. No continuously running agent polling. Explicit system/execution power requests and a cooperative shutdown-request veto operate while training. Forced restarts/power loss cannot be blocked; saved-state recovery covers them. Windows API sources: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-shutdownblockreasoncreate and https://learn.microsoft.com/en-us/windows/win32/shutdown/wm-queryendsession . No global update policy is changed.

Every update logs loss by basket size,total loss,group/overall gradient and parameter norms,LR,time. Every100 logs computed G/phi maxima,head saturation,NaN/inf counts. Structural masked -inf is counted separately; nonfinite feasible probabilities/learned potentials/parameters stop and preserve the last good checkpoint. No restart on numerical/resource stop. System metrics every5minutes:temperature,SM clock,power,utilization,memory; OS pause/resume events are recorded. NaN/inf stop has priority over automatic recovery.

All scheduled evaluations and the frozen step400 baseline save every sample's exact/native network basket probabilities,feasibility masks,G/phi,cover/thresholds and identities in losslessly compressed archives. TV uses native decoder probabilities; normalized TV is diagnostic and never silently substitutes for them. Full32/1024 minibatch retains production70/30 weights and equal basket-size quotas. Final30000 is the result; fresh metrics never select,stop,or change training.

The IDLE-priority CPU job first completes32 exact references (8x156,uniform hidden-stock prior,same joint candidate grid),then all16 freshJ3 free-projection grids with unchanged IPF/gauge/acceptance and all rejections reported. Both paths passed CPU checks,including full156 references on two worlds. Fresh parameters/menus are saved for every candidate. Training world/candidate/state counts are retained in checkpoints and at completion. No neural K recovery,full-objective training or selection follows.
