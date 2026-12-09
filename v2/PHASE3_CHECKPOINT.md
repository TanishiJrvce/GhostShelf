# Phase 3 checkpoint

Saved 8 December 2026. Corrected design version 3 is **PASS**. The owner authorized Phase 4 after this correction; current progress is in [ACTIVE_BUILD.md](ACTIVE_BUILD.md).

The [run manifest](results/p3/run_manifest.json) has `status=PASS`. All computational stages and 22 representative CPU checks passed. [Artifact checks](results/p3/build_smoke.json) passed for source hashes, unchanged inputs, figure/table links, finite intervals and the research-gate result. Presentation-only refreshes are separately journaled and do not claim to rerun estimation.

Open the [gallery](results/p3/index.html), [generated report](docs/phase3_report.md), and [methods](docs/phase3_methods.md). Tables include retail tier mass, Iowa packaging mass, Austin thresholds and conditional dollar costs, mutually exclusive avoidance candidates, the threshold-date contrast, price-horizon and temporary-cut responses, matched-cohort fade, inventory OLS/IV targets, first stages, order-size/gap slopes, the empirical transition and an EOQ-implied cost ratio. Unsupported estimates and horizons have explicit statuses.

The original shuffled-menu test retained a real break in about 70% of local all-unit comparisons, making zero raw density mass an invalid null. Its results remain under `results/p3/revisions/v1`; the intermediate independent-buyer design remains under `revisions/v2`. Current retail menus are measured on training buyers and evaluated on separate registered buyers, comparing fixed quantities within recurring buyer/product pairs. Inactive months require replicated training-price support on both sides and no unexplained local price gradient. These eligibility rules do not use held-out responses.

The [gate](results/p3/placebo_gate.json) records eight identifiable placebos without rejection and two unavailable tests. Required families have estimable representatives. The incremental retail placebo has 16 evaluated pairs and 68 buyers: difference −0.04365, interval [−0.11727, 0.02241]. The all-unit retail placebo has no eligible transitions and is **unidentified**, rather than a measured zero. The actual all-unit contrast has only three evaluated transitions and 15 buyers, with a wide interval. Causal-use flags remain false. The gate permits the authorized decoder build but does not establish causal identification.

Actual Iowa posted prices only support short horizons in July–October 2025. Six- and twelve-month effects are unavailable. Retail September 2011 estimates are labelled inferred-price diagnostics, and Amazon posted-price event effects are not identified. The bootstrap refits Phase 3 estimators but holds measured menus fixed, including independent-fold menus for the corrected retail contrasts; complete learned-pipeline uncertainty remains a later requirement.

Rebuild from the repository root:

```powershell
& 'C:\Users\jtani\miniconda3\python.exe' v2/scripts/run_phase3.py --resume
```

The default is 399 buyer-bootstrap repetitions. Completed sufficient statistics are reused when their inputs and preparation code match. The estimator took about 89 seconds with peak working set below one GB; see [runtime measurements](results/p3/estimation_runtime.json). A long wall-clock gap during menu-fold training is unexplained and is not a reliable estimate of active CPU time. Computation uses existing local DuckDB and bundled NumPy/ReportLab. A failed research gate exits with code 2; an unexpected execution error produces a FAILED manifest.

The machine-readable [model-free targets](results/p3/model_free_targets.csv) retain evidence, intervals and claim levels. They are descriptive targets for later model checking, not authorized causal elasticities or an identified consumption decomposition. All source data and prior phase artifacts are unchanged.

The owner prioritizes building, domain understanding, CPU dry runs, efficient execution, no silent failures and GPU use whenever beneficial. The agreed architecture remains fixed.
