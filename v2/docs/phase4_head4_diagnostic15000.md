# Head4 update15000 saved-output diagnostic

Diagnostic only. No fitting, decoder forward pass, training change, checkpoint choice, or K recovery was performed. CPU IDLE priority. Final30000 remains the result.

## Background

Exact references: 32 fresh worlds x8 histories x156 weeks. Free fits: 16 J3 worlds; 439776 fits, 435800 accepted / 3976 rejected. Achieved full-grid occupancy TV mean 0.00077099, max 0.00562942. All fits, including rejected, enter the free error diagnostic. These are achieved errors, not certified mathematical lower bounds.

## Each fresh J3 world

Network and same-sample free TV use identical saved occupancy samples. Full-grid free TV integrates all stock/price states exactly. Tied error share is the fraction of total TV contributed by tied current-cover states, including their occupancy frequency.

| Seed | Network TV | Free full / sampled TV | Tied / untied error % | Network >.05 | Free >.02 |
|---|---:|---:|---:|---|---|
| 840000001 | 0.053822 | 0.000536 / 0.000506 | 80.6 / 19.4 | True | False |
| 840000002 | 0.068024 | 0.000005 / 0.000006 | 99.7 / 0.3 | True | False |
| 840000003 | 0.073297 | 0.002362 / 0.002167 | 68.2 / 31.8 | True | False |
| 840000004 | 0.060073 | 0.000000 / 0.000000 | 65.9 / 34.1 | True | False |
| 840000005 | 0.014524 | 0.000000 / 0.000000 | 91.7 / 8.3 | False | False |
| 840000006 | 0.044309 | 0.001312 / 0.001495 | 79.9 / 20.1 | False | False |
| 840000007 | 0.060858 | 0.002001 / 0.002178 | 72.2 / 27.8 | True | False |
| 840000008 | 0.010041 | 0.000015 / 0.000021 | 87.1 / 12.9 | False | False |
| 840000009 | 0.069487 | 0.000045 / 0.000042 | 83.0 / 17.0 | True | False |
| 840000010 | 0.065843 | 0.000001 / 0.000000 | 98.0 / 2.0 | True | False |
| 840000011 | 0.032120 | 0.000234 / 0.000220 | 79.7 / 20.3 | False | False |
| 840000012 | 0.014330 | 0.000082 / 0.000106 | 94.9 / 5.1 | False | False |
| 840000013 | 0.066108 | 0.000014 / 0.000002 | 53.3 / 46.7 | True | False |
| 840000014 | 0.132830 | 0.005629 / 0.005044 | 69.2 / 30.8 | True | False |
| 840000015 | 0.040772 | 0.000099 / 0.000093 | 80.7 / 19.3 | False | False |
| 840000016 | 0.010492 | 0.000000 / 0.000000 | 82.6 / 17.4 | False | False |

## K and tie strata

Group means equal-weight worlds. Conditional K/tie means reproduce the existing pooled sample aggregation; they are conditional means, not error shares.

| Step | Group | Measure | All | K=0 | (0,1] | (1,2] | (2,4] | Tied | Untied |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7500 | training_J3 | occupancy | 0.044075 | 3.65683e-09 | 0.0553206 | 0.0495507 | 0.0490868 | 0.0446728 | 0.0465277 |
| 7500 | training_J3 | uniform | 0.122609 | 2.91159e-09 | 0.134733 | 0.144381 | 0.141833 | 0.0830856 | 0.132685 |
| 7500 | fresh_J3 | occupancy | 0.056062 | 3.30951e-09 | 0.0591875 | 0.0626224 | 0.0659059 | 0.0580902 | 0.0514776 |
| 7500 | fresh_J3 | uniform | 0.139855 | 2.47417e-09 | 0.144606 | 0.167345 | 0.158122 | 0.101159 | 0.146594 |
| 15000 | training_J3 | occupancy | 0.0325353 | 3.65683e-09 | 0.0464706 | 0.0354692 | 0.0344815 | 0.0331539 | 0.0347265 |
| 15000 | training_J3 | uniform | 0.103675 | 2.91159e-09 | 0.116574 | 0.120446 | 0.120329 | 0.0710334 | 0.112527 |
| 15000 | fresh_J3 | occupancy | 0.0510582 | 3.30951e-09 | 0.0591411 | 0.0577371 | 0.0586702 | 0.0540153 | 0.0464974 |
| 15000 | fresh_J3 | uniform | 0.13016 | 2.47417e-09 | 0.138459 | 0.158267 | 0.148603 | 0.0981279 | 0.138146 |

## Training-world distribution

| Measure | Worlds | Median | P90 | Max | Count >.05 |
|---|---:|---:|---:|---:|---:|
| occupancy | 145 | 0.028167 | 0.057488 | 0.105364 | 23 |
| uniform | 145 | 0.103195 | 0.136237 | 0.183652 | 145 |

## World parameters and worst five

All TV averages span each world's full K/consumption grid. K spans0Ã¢â‚¬â€œ4; product1 usage varies over its candidate grid. The table below gives the parameter cell used for the separately saved exact histories, explicitly not a single K attached to the TV mean. Full candidate menus, transitions, capacities and usage are in details.json; compact values for all16 worlds are in fresh_worlds.csv.

Three-product training marginal ranges: {"capacity": [2.0, 4.0], "usage": [0.5, 2.0], "K": [0.0, 4.0], "sigma": [0.054817043244838715, 0.29752761125564575], "menu_types": ["all_units", "case", "flat", "incremental", "pack"]}.

| Seed | Capacity vector | History-truth usage | History-truth K | Sigma | Menu types per product |
|---|---|---|---:|---:|---|
| 840000001 | [4.0, 2.0, 4.0] | [2.0, 0.5, 0.5] | 2.5 | 0.171167 | flat/all_units/flat |
| 840000002 | [2.0, 4.0, 4.0] | [1.0, 1.0, 0.5] | 0.5 | 0.072463 | incremental/flat/incremental |
| 840000003 | [3.0, 4.0, 3.0] | [0.5, 1.0, 0.5] | 2.5 | 0.268309 | all_units/case/pack |
| 840000004 | [3.0, 4.0, 3.0] | [1.5, 2.0, 1.0] | 3 | 0.121661 | pack/case/all_units |
| 840000005 | [2.0, 4.0, 3.0] | [1.0, 2.0, 0.5] | 1.5 | 0.063268 | case/flat/incremental |
| 840000006 | [3.0, 3.0, 2.0] | [0.5, 1.0, 0.5] | 0 | 0.209689 | pack/incremental/flat |
| 840000007 | [3.0, 4.0, 3.0] | [1.0, 2.0, 1.0] | 3 | 0.159661 | case/pack/incremental |
| 840000008 | [2.0, 4.0, 2.0] | [0.5, 2.0, 0.5] | 0.5 | 0.183517 | pack/incremental/all_units |
| 840000009 | [4.0, 2.0, 4.0] | [1.5, 1.0, 1.0] | 4 | 0.099439 | pack/all_units/case |
| 840000010 | [2.0, 4.0, 2.0] | [1.0, 0.5, 0.5] | 1.5 | 0.107987 | pack/flat/pack |
| 840000011 | [4.0, 4.0, 3.0] | [1.0, 1.5, 1.5] | 2 | 0.288817 | all_units/pack/all_units |
| 840000012 | [2.0, 2.0, 2.0] | [0.5, 1.0, 1.0] | 1.5 | 0.278806 | flat/incremental/case |
| 840000013 | [3.0, 4.0, 4.0] | [1.0, 0.5, 1.5] | 2.5 | 0.167877 | case/incremental/incremental |
| 840000014 | [2.0, 4.0, 3.0] | [0.5, 2.0, 1.0] | 1.5 | 0.121538 | incremental/pack/case |
| 840000015 | [3.0, 2.0, 2.0] | [1.0, 0.5, 1.0] | 3.5 | 0.169592 | incremental/case/pack |
| 840000016 | [2.0, 3.0, 4.0] | [1.0, 0.5, 2.0] | 0 | 0.103299 | case/incremental/flat |

Five worst seeds: 840000014, 840000003, 840000009, 840000002, 840000013.

Range overlap is descriptive, not proof that the training pool densely covers those joint economics. Worst-world comparisons and parameter-bin contrasts are saved in the companion JSON/CSV; any shared pattern is diagnostic, not a causal attribution.

Saved inputs only. No run change or checkpoint selection.

## Comparison of the worst five with the pool

All five have heterogeneous capacities and at least one capacity4 product; training has heterogeneous capacities in130/145 worlds and capacity4 in96/145, so these features are common in training too. Four/five have different fixed usage rates across products2â€“3 (training93/145). Three/five contain packs and three/five incremental menus (training67/145 and69/145). There is no single shared menu family. Sigma spans0.07246â€“0.26831, median0.12154, inside the training0.05482â€“0.29753 range (median0.18167). One of the five has sigma0.26831, so low sigma is not a common requirement. All their capacity/usage/K values lie inside the training marginal ranges; every TV average spans K0â€“4, so a world mean cannot be attributed to the history truth K. These comparisons do not establish dense joint coverage or a unique cause.

In the worst five, tied states contribute53.3%â€“99.7% of occupancy TV, but tied states also dominate visited occupancy in some worlds. This is not the earlier metric for actions changing runout tie membership. Conditional tied/untied TV and their occupancy shares are retained in details.json.

Menu-label clarification: case-constrained orders use a flat cash schedule, so the original background menu dictionaries call that cash function flat. The parameter table above now uses the saved economic menu type case, with its order-unit constraint; cash dictionaries remain intact. This is a reporting distinction, not a model or data change.
