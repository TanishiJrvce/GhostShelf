# Emergency save — 10 December2026,08:46 IST

Original posterior-KL run COMPLETE at400, probe40/40 and selection32/32 saved. Selected original best is400. Neither basket size passes the unchanged gate. Second run reached325; full actor/Adam/RNG checkpoints are saved after every update, including325. Resume its latest checkpoint, not200. Completed probe/selection worlds are journaled independently and reusable.

CPU free-projection diagnostic:15/16 world/family results complete. Final pending cell is1551934, second_runout_phi (36 K/consumption candidates). Every fitted query state is committed in the SQLite database under results/p4/free_projection_recovery400; restart reuses completed states and skips completed world JSONs. First two priority worlds:1551931 free bias−0.000450935 (earliest) /−0.000464529 (second), network+1.030244;1550932 both free biases≈1.81e−10, network+0.554893. These are diagnostic, outside original design. Free fitting is an optimistic state-specific oracle, not a deployable decoder. Convergence residuals retained; do not certify representation failure from an unconverged IPF fit.

After power is restored, from this repository in PowerShell:

```powershell
cd 'C:\Users\jtani\.codex\worktrees\7b3c\POME_EL_v2'
$env:PYTHONPATH='C:\Users\jtani\Downloads\POME_EL_v2\v2\.deps-phase4'
$env:OPENBLAS_NUM_THREADS='1'
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/diagnose_phase4_free_projection_recovery.py
```

That command finishes only missing CPU projection work and writes report.md/summary.json. Second GPU training may be resumed separately with `v2/scripts/resume_phase4_second_interruption.py` after verifying no trainer process is already active. It preserves optimizer/RNG, enables per-world evaluation saving and per-update checkpoints, and retains owner RAM/GPU/error guards. Do not repeat preflight or restart training from scratch.

Other saved diagnostics: results/p4/diagnostics_original400 (tempering/K0 attraction); diagnostics_original400_seen_distance (seen bias and distance). Known-stock sweep is under symmetric_known_stock_fast with original200/original375/second275 frozen snapshots, first four-world capacity2-flat block before expansion. Its remaining work resumes using run_phase4_known_stock.py; check its manifest/error first. Do not silently replace those snapshots with later selections.

Binary training checkpoints remain locally durable; code-backup excludes LFS binaries. The emergency SQLite copy, if present, is a consistent backup independent of its live WAL. Verify what was actually pushed rather than claiming LFS transfer succeeded.
