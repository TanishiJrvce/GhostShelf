# C2 history grouping: completed CPU timing measurements

Recorded 2026-12-12T16:38:07.858292+00:00. All24 history timing cases and9 matched-pair cases complete, with no optimizer movement. Fixed checkpoint15,000; each history is156weeks and all parameter candidates are retained. Three repeats per grouping/count/size. These are posterior-component measurements, not full-objective updates.

| Products | Histories | Grouping | Active CPU median / max seconds | Raw gradient norms, repeats0/1/2 |
| --- | ---: | --- | ---: | --- |
| 2 | 4 | one_world | 15.648 / 55.787 | 9.1440, 33.2716, 0.9579 |
| 2 | 4 | distinct_worlds | 56.876 / 79.763 | 16.5891, 14.0601, 67.0180 |
| 2 | 8 | one_world | 16.993 / 52.627 | 8.7239, 34.7642, 1.4222 |
| 2 | 8 | distinct_worlds | 110.871 / 155.113 | 11.8329, 36.1292, 34.6995 |
| 3 | 4 | one_world | 182.351 / 200.595 | 4.6470, 13.4256, 9.0290 |
| 3 | 4 | distinct_worlds | 349.950 / 474.697 | 34.5421, 56.5778, 9.8184 |
| 3 | 8 | one_world | 262.977 / 321.459 | 15.4156, 35.0268, 6.5605 |
| 3 | 8 | distinct_worlds | 543.726 / 549.083 | 23.6897, 16.5928, 39.0351 |

The last J3/H8/distinct measurement was2798.134s raw elapsed, including2249.051s of documented native suspension. Its active wall time was549.083s. Raw timing files remain unchanged; timing_summary_active.json keeps the separate correction, interval endpoints and raw checksums. File modification time is the retrospective endpoint and may include a small write lag. Contention/loading remain in active wall time.

The unbiased variance-component analysis, not these three timing batches or the finite-population bootstrap, chooses16distinct worlds per posterior update for both sizes. No600-second CPU cutoff is applied. The additive pair variant remains selected from its completed matched integrity measurements. GPU timing with8and16distinct worlds is still pending head4 completion, C1 reporting and explicit owner precision-path confirmation. CPU40 and production full-objective training remain unlaunched.

Head4 healthy28,300/30,000, checkpoint28,000 saved. The policy-builder process alone was resumed from351completed worlds when the rolling slowdown was3.84%; compact-history consumer remains paused with2456histories preserved. C1 remains active without a precision decision.
