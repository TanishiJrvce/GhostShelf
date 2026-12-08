# GhostShelf

Research on quantity menus, hidden consumption, and purchase timing across Iowa liquor wholesale, Online Retail II, Amazon household purchases, and Austin procurement. The active fresh implementation is in [`v2`](v2/README.md). Earlier attempts remain available as reference and are not inputs to the active build.

The repository saves code, working principles, project briefs, phase reports, numerical evidence, raw and derived datasets, and model checkpoints. Large datasets and checkpoints use **Git LFS**. Installed environments and temporary database/spill files are excluded.

```powershell
git lfs install
git clone https://github.com/TanishiJrvce/GhostShelf.git
cd GhostShelf
git lfs pull
python -m pip install -r requirements.txt
```

For the owner's CUDA environment, install `requirements-gpu.txt` instead. The existing project-isolated dependencies are optional local installations; they are not vendored into the repository. Original raw checksums are in [`v2/docs/raw_checksums.txt`](v2/docs/raw_checksums.txt).

Read the [owner's working principles](v2/docs/working_principles.md), [agreed tasks](v2/docs/agent_tasks.md), and [current continuation](v2/ACTIVE_BUILD.md) before changing the project. CPU dry runs precede substantial/GPU work. Raw data stay unchanged. The owner explicitly authorized the Git LFS backup of raw datasets.

Phases 0–2 have completed artifacts. Phase 3 has a qualified placebo pass. Phase 4 has a validated exact/small-basket hybrid, but its reusable whole-trip policy still fails the required accuracy gate. The current work is fixing that decoder; Phase 5 has not started. See the [cross-phase root-cause evidence](v2/docs/phase0_4_root_cause_audit.md). Saved historical PASS labels have the limited scopes stated in their reports.

Run phase entry points from this repository root, for example `python v2/scripts/run_phase0.py --resume`. The [v2 README](v2/README.md) provides phase-specific commands and links. Do not interpret a failed or running manifest as a successful build.
