# Head4 generalisation learning curve

Monitoring is not selection. The final30000 checkpoint is the sole result. No K recovery or new training is launched by this report. All native/exact probabilities, feasibility masks and potentials are saved in losslessly compressed per-state archives.

| Update | TrainingJ3 occupancyTV | FreshJ3 occupancyTV | FreshJ3 world maximum | FreshJ2 occupancyTV |
|:---|---:|---:|---:|---:|
| 7500 | 0.04407503 | 0.05606202 | 0.14357911 | 0.03822203 |
| 15000 | 0.03253534 | 0.05105817 | 0.13282986 | 0.03323964 |
| 22500 | 0.02713193 | 0.04692621 | 0.14265780 | 0.03233658 |
| 30000 | 0.02434081 | 0.05108495 | 0.16647950 | 0.03099148 |

## Criteria and complete strata

Latest scheduled update:30000; final result:True. Primary freshJ3 pass:False; target gap:0.04108495. Two-product guards:{'occupancy': True, 'uniform': True}. All uniform/occupancy,K-bin,tie and per-world results are in result_metrics.json and each evaluation summary.

Final-quarter changes: fresh+0.00415874,training-0.00279112. Fresh did not improve while training improved: consistent with memorisation. These finite point changes do not prove a unique cause.

Distinct state coverage:{'2': {'total': 626832, 'distinct': 621385, 'fraction': 0.9913102713326697}, '3': {'total': 4020948, 'distinct': 2535077, 'fraction': 0.6304674917457276}, 'all': {'total': 4647780, 'distinct': 3156462, 'fraction': 0.6791332636226327}}

Stop after reporting. No K recovery,full-objective training or selection run.

CPU per-decoder timing is in decoder_latency.json; it is diagnostic only.
