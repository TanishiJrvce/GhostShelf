# Phase 1 checkpoint

Saved 8 December 2026. Phase 1 is complete; Phase 2 has not started.

All twelve exhibits were built from the fresh Phase 0 outputs. The [gallery](results/p1/index.html) links each standalone SVG, its underlying CSV tables, a one-sentence finding, a claim level and the alternative-explanation check. The [short report](docs/phase1_report.md) includes the updated Q1–Q6 ranking. Implementation and interpretation are described in [the methods](docs/phase1_methods.md).

The [production manifest](results/p1/run_manifest.json) is PASS. Eight representative CPU fixture tests passed before the full-data build. The first full build took about two minutes; the final build reused unchanged aggregates and took about 47 seconds, including the fixture. No GPU or new dependency download was used. Raw data and Phase 0 outputs were unchanged.

To rebuild from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase1.py
```

Use `--exhibit X1` for a single exhibit, or the corresponding script under `v2/scripts/p1`. The shared DuckDB cache is bounded to two GB and one thread. Figures use the existing bundled ReportLab runtime.

The principal descriptive leads are inventory scaling, pack prices and packaging. The actual Iowa price-event placebos move substantially, so X8 and X9 do not establish a causal demand response or stockpiling. Those outcomes are reported directly; no result was imposed. The agreed architecture is unchanged.

The owner wants continued implementation from domain understanding, minimal necessary checks, representative CPU dry runs before substantial runs, and no silent failures. Continue only within the next authorized phase.
