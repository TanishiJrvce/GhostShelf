# POME_EL v2 — quantity schedules and purchase timing

Current work: **repairing the reusable Phase 4 whole-trip decoder**. The [cross-phase audit](docs/phase0_4_root_cause_audit.md) records the confirmed value-contract defect, shared-model fitting failure and menu-interface gap. See [current continuation](ACTIVE_BUILD.md). The historical hybrid is validated only in its stated small-basket domain; its planner-assisted pass does not complete the reusable actor. No real purchase rows train Phase 4.

The GitHub backup includes raw and derived datasets through Git LFS, plus model checkpoints. Install dependencies from the root `requirements.txt` or `requirements-gpu.txt`; installed dependency folders are excluded. Raw contents and their checksums remain unchanged.

Historical limited-hybrid reproduction:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase4.py --resume
```

The [Phase 3 correction](docs/phase3_report.md) is PASS. It separates buyers used to measure menus from buyers used to measure responses and verifies local price support. Eight identified placebos do not reject zero; two are unavailable. The all-unit retail placebo remains unidentified and causal-use flags remain false. Earlier failed designs remain preserved. See [current build](ACTIVE_BUILD.md).

Build Phase 3 from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase3.py --resume
```

Outputs are under `results/p3`. The command returns exit code 2 when estimation completed but the research placebo gate failed; unexpected execution failures have a FAILED manifest. See [Phase 3 methods](docs/phase3_methods.md). Six- and twelve-month actual posted-price effects are explicitly unavailable in the short Iowa quote window.

Phase 2 is built and its validated schedules are frozen: [gallery](results/p2/index.html), [report](docs/phase2_report.md), [checkpoint](PHASE2_CHECKPOINT.md). Unresolved menus remain flagged and unavailable for price queries.

Build Phase 2 from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase2.py --resume
```

Outputs are in `data/processed/phase2` and `results/p2`. See [Phase 2 methods](docs/phase2_methods.md) and the frozen cost API in `scripts/phase2_schedule.py`. The implementation reuses completed entity/sequence aggregates when their inputs and code match; buyer partitions bound sequence workspace. GPU use is authorized whenever it benefits the workload.

Phase 1 is also complete: [exhibit gallery](results/p1/index.html), [findings](docs/phase1_report.md), [checkpoint](PHASE1_CHECKPOINT.md).

Build Phase 1 from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase1.py
```

Use `--exhibit X1` to rebuild an individual exhibit. The build reuses shared aggregates when inputs and core code are unchanged. See [methods and commands](docs/phase1_methods.md). All work in this phase runs on CPU, using the completed Phase 0 data.

The active Phase 0 implementation was written from scratch in this chat. Earlier code and results are preserved separately and are not inputs. Raw files are never edited.

Read [the working principles](docs/working_principles.md), [the project brief](docs/project_prompt.md), and [the active plan](docs/phase0_restart.md). Novelty review is scoped to 2020 onward; additive novelty and the agreed architecture are retained.

From the repository root, using a Python installation with the pinned dependency:

```powershell
python v2/scripts/run_phase0.py
```

The available interpreter on this machine is `C:\Users\jtani\miniconda3\python.exe`. DuckDB is installed locally in `v2/.deps` from `requirements-phase0.txt`; the scripts load it directly. This audit uses CPU only. It starts with small domain fixtures, then performs the full run with bounded memory. It makes no network requests or dataset downloads.

To reuse completed raw conversions after checking every raw hash and conversion row count, add `--resume`. The [data contract](docs/phase0_data_contract.md) explains source lineage, units, prices, repeated rows and sample eligibility.

Current evidence: [audit report](results/p0/restart/REPORT.md), [run manifest](results/p0/restart/run_manifest.json), and [data cards](docs/data_cards/restart). A successful current manifest is required before using the report. Failed stages are explicit; no old results are used as a fallback.

Outputs live under `data/interim/restart`, `data/lines/restart`, and `results/p0/restart`. All non-purchase and problematic records remain traceable. The title audit is AI-assisted and explicitly labelled; only reviewed, eligible families enter its usable subset.

Phases are 0 audit, 1 exhibits, 2 schedules/order cycles, 3 model-free estimates, 4 decoder, 5 inference, 6 economics/write-up. The current authorization covers the Phase 3 correction and Phase 4. Phase 5 is not started.
