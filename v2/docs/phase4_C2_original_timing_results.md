# Original C2 timing sweep: completed30 cases

CPU only, checkpoint15000, no optimizer movement. Five batches per basket size and history count. This is the original replacement-pair option:14 logical policy candidates/size,896 policy-state examples total. J2 uses one history world; J3 uses one world forH1 and two worlds splittingH4/H8. Histories are all156 weeks. The new distinct-world/additive-pair measurements are separate and still pending.

| Products | Total histories/update | Active seconds median | Active seconds P90 | Active seconds max | Posterior-gradient norm median | Norm P90 | Norm max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 109.58 | 140.37 | 158.46 | 4.427919 | 25.599582 | 37.777354 |
| 2 | 4 | 111.85 | 153.14 | 179.09 | 8.216147 | 21.493426 | 25.435751 |
| 2 | 8 | 124.15 | 166.10 | 190.61 | 12.134174 | 24.712856 | 29.071246 |
| 3 | 1 | 160.70 | 234.48 | 280.18 | 9.945900 | 181.255352 | 273.633530 |
| 3 | 4 | 432.25 | 714.69 | 901.77 | 13.662358 | 86.846251 | 118.407312 |
| 3 | 8 | 535.46 | 952.19 | 1221.04 | 10.638019 | 43.786718 | 46.038435 |

Active elapsed time excludes only documented native suspensions. Raw files are preserved. The J3/H1/repeat2 raw6368.84seconds includes6243.44seconds of suspension; active125.40seconds. File-write endpoint uncertainty is disclosed in the JSON; future selected checks use direct clock endpoints.

All five J2 cases fit600seconds atH1/H4/H8. J3 H1 fits after removing the intentional pause; H4/H8 have genuinely slow cases above600seconds. The old raw summary is retained as NO_HISTORY_COUNT_UNDER_TEN_MINUTES; this is not a numerical failure or evidence about decoder accuracy. No old performance result is relabelled PASS.

Norm summaries are not an estimate of gradient-vector averaging error. The owner-approved unbiased B/W variance-components analysis governs grouping; these five batches do not choose it. Final settings wait for the added distinct-world and additive-pair costs and their full combined CPU check.

The event-driven handoff verified all30 cases and no optimizer updates. The superseded frozen worker was then released to free resources; all artifacts and original checkpoint remain intact. The old pair-cost loop was not reached after its raw cutoff; the new three-variant matched comparisons remain authorized and will supply that comparison.

Evidence: results/p4/head4_generalisation_30000/followup_ABC/C2/old_sweep_active_summary.json, raw timing_summary.json, timing_*.json, additions/old_sweep_boundary.json and old_sweep_worker_released.json.
