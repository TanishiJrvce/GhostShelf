# Full-objective CPU preflight:20 disposable updates

CPU preflightPASS. This is not a production-training or recovery pass. Fixed checkpoint15000, existing training data only. Head4 remains unchanged to30000.

Median139.004s/update; max535.110s; peakRAM1019.973MiB. No clipping. GPU precision/memory checks are pending and shared timing will be provisional.

| Component | Weight | Raw gradient norm min / max | Weighted min / max |
|---|---:|---:|---:|
| policy | 1 | 0.697734163 / 10.4201488 | 0.697734163 / 10.4201488 |
| matched_pair | 1.54822736 | 0.0410531821 / 23.6547026 | 0.0635596597 / 36.6228578 |
| posterior | 0.0332164791 | 7.17922424e-68 / 6417.84697 | 2.38468552e-69 / 213.17828 |

Weights equalized initial two-batch RMS norms only; later norms can vary substantially. The weighted posterior gradient reached213.178, so initial equalization does not imply persistent balance. No adaptive coefficient or clipping change was made. Every update logs parameter-group norms, component cosines and raw losses.

Full20-update details: followup_ABC/C/cpu_preflight.json.
