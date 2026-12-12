# C2 matched-pair measurements and choice

Recorded 2026-12-12T15:08:01.291696+00:00. Three matched repeats per variant at checkpoint15,000; no optimizer movement. CPU shared-machine times are diagnostic only, with documented native pauses subtracted. State draws and exact importance weights remain identical for the shared candidates; all measured losses are finite. These timings cover policy+pair gradients, not a full posterior update.

| Variant | Logical candidates / size | Distinct parameter worlds / size | CPU median / max seconds | Median policy KL | Median pair loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| small | 14 | 12 | 80.156 / 80.442 | 0.071007 | 0.010416 |
| replacement | 14 | 8 | 78.905 / 81.737 | 0.053114 | 0.011441 |
| additive | 22 | 16 | 128.973 / 155.411 | 0.062210 | 0.011441 |

Choice: **additive:4K-pairs+2usage-pairs+10singles per basket size**, 22logical candidates,16distinct parameter worlds per size,1408state examples total. This keeps all10singles while adding response supervision. It costs about1.61x the small variant in this CPU measurement. Matched-pair loss agrees exactly between replacement/additive in all3repeats; their shared pair examples are unchanged. Raw policy losses average different context mixtures and do not establish which generalizes better.

History choice remains16distinct posterior worlds per selected basket-size update from both unbiased B/W analyses. CPU time does not reduce either choice. Full distinct-world timing sweep is still running (19/24 cases at this report); these matched pair measurements are complete.

GPU40 remains held until head4 final evaluation completes, C1 comparison is reported, and the owner confirms its precision path. No full-objective training is authorized.
