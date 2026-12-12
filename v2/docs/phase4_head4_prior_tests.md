# Prior tests and conditional tied-TV follow-up

CPU IDLE priority. Saved results only. No decoder evaluation, new worlds or training change.

## Case labels and sampling code

`KINDS=(flat,case,all_units,incremental,pack)`; `independent_world` calls `sample_single(rng,KINDS[int(rng.integers(len(KINDS)))])`: each economic kind has probability1/5. Window training, extended-history training, fresh and selection all call that generator; legacy stream caches use the older deterministic first pattern.

The fresh call is `scenario=independent_world(seed+j,j); menus=full_menus(scenario,0,rng)`. Selection uses `cohort(...) -> history_group(...) -> independent_world(seed+j,j)`, with the same full_menus(index0) path. Window training calls window_world -> independent_world(seed+products,products).

In scenario_menus: `elif item.schedule in (flat,case): product.append(dict(model=flat,...))`. In context_from_menus: `if kind==flat and c[0,item,10]>1: kind=case`. Thus case is relabelled flat in the cash-function dictionary, but is not excluded and its order-unit constraint remains in the decoded physical menu and context. Counts below use the economic context flag.

| Group | Worlds | Product slots | Flat | Case | All-unit | Incremental | Pack |
|---|---:|---:|---:|---:|---:|---:|---:|
| history_training/stream_J2 | 4 | 8 | 4 | 4 | 0 | 0 | 0 |
| extended_runout_history/training_history_J2 | 20 | 40 | 12 | 8 | 7 | 9 | 4 |
| history_windows_two_v2_J2 | 128 | 256 | 62 | 47 | 44 | 44 | 59 |
| history_training/stream_J3 | 4 | 12 | 4 | 4 | 4 | 0 | 0 |
| extended_runout_history/training_history_J3 | 12 | 36 | 9 | 6 | 6 | 7 | 8 |
| history_windows_v2_J3 | 129 | 387 | 78 | 89 | 71 | 80 | 69 |
| fresh_J2 | 16 | 32 | 10 | 4 | 5 | 4 | 9 |
| fresh_J3 | 16 | 48 | 8 | 10 | 7 | 12 | 11 |
| selection32_J3 | 16 | 48 | 8 | 8 | 12 | 9 | 11 |
| selection32_J2 | 16 | 32 | 7 | 5 | 4 | 10 | 6 |

## Distribution tests

Shared sigma prior is uniform0.05–0.30 in every group. Baseline single-product log-uniform sigma is overwritten. Tests cluster observations by world; product and candidate cells are not treated as independent worlds. J3 comparisons use145/141 training vs16 selection, not145 vs32. J2 uses152/148 vs16. K is the evaluated candidate distribution, not history-truth K.

| Comparison | Parameter | Median world mean A / selection | Marginal KS D | Cluster p | Holm p | World-mean KS p |
|---|---|---:|---:|---:|---:|---:|
| training_vs_selection_J2 | sigma | 0.179758 / 0.177565 | 0.20395 | 0.5344 | 1.0000 | 0.52323 |
| training_vs_selection_J2 | capacity | 3 / 3 | 0.13816 | 0.2782 | 1.0000 | 0.83204 |
| training_vs_selection_J2 | usage | 1 / 1 | 0.06483 | 0.5444 | 1.0000 | 0.98873 |
| training_vs_selection_J2 | K | 2 / 2 | 0.00000 | 1.0000 | 1.0000 | 1 |
| nonlegacy_training_vs_selection_J2 | sigma | 0.187957 / 0.177565 | 0.20270 | 0.5340 | 1.0000 | 0.52736 |
| nonlegacy_training_vs_selection_J2 | capacity | 3 / 3 | 0.13345 | 0.2882 | 1.0000 | 0.85073 |
| nonlegacy_training_vs_selection_J2 | usage | 1 / 1 | 0.06623 | 0.5423 | 1.0000 | 0.98624 |
| nonlegacy_training_vs_selection_J2 | K | 2 / 2 | 0.00000 | 1.0000 | 1.0000 | 1 |
| fresh_vs_selection_J2 | sigma | 0.189377 / 0.177565 | 0.18750 | 0.9531 | 1.0000 | 0.95226 |
| fresh_vs_selection_J2 | capacity | 3 / 3 | 0.09375 | 0.7556 | 1.0000 | 0.95226 |
| fresh_vs_selection_J2 | usage | 1.125 / 1 | 0.03385 | 0.9613 | 1.0000 | 0.99989 |
| fresh_vs_selection_J2 | K | 2 / 2 | 0.00000 | 1.0000 | 1.0000 | 1 |
| training_vs_selection_J3 | sigma | 0.181675 / 0.115721 | 0.43362 | 0.0050 | 0.1150 | 0.0054812 |
| training_vs_selection_J3 | capacity | 3 / 2.66667 | 0.11135 | 0.2049 | 1.0000 | 0.39679 |
| training_vs_selection_J3 | usage | 0.916667 / 0.875 | 0.09114 | 0.2413 | 1.0000 | 0.64242 |
| training_vs_selection_J3 | K | 2 / 2 | 0.00000 | 1.0000 | 1.0000 | 1 |
| nonlegacy_training_vs_selection_J3 | sigma | 0.183508 / 0.115721 | 0.44947 | 0.0042 | 0.1008 | 0.003684 |
| nonlegacy_training_vs_selection_J3 | capacity | 3 / 2.66667 | 0.11274 | 0.1979 | 1.0000 | 0.3826 |
| nonlegacy_training_vs_selection_J3 | usage | 1 / 0.875 | 0.09550 | 0.2214 | 1.0000 | 0.60082 |
| nonlegacy_training_vs_selection_J3 | K | 2 / 2 | 0.00000 | 1.0000 | 1.0000 | 1 |
| fresh_vs_selection_J3 | sigma | 0.163769 / 0.115721 | 0.37500 | 0.2177 | 1.0000 | 0.21453 |
| fresh_vs_selection_J3 | capacity | 3.16667 / 2.66667 | 0.18750 | 0.0889 | 1.0000 | 0.21453 |
| fresh_vs_selection_J3 | usage | 1.04167 / 0.875 | 0.11979 | 0.2421 | 1.0000 | 0.71641 |
| fresh_vs_selection_J3 | K | 2 / 2 | 0.00000 | 1.0000 | 1.0000 | 1 |

Permutation p-values have resolution0.0001; at p=.05 Monte Carlo SE is about.0022. The world-mean KS is a separate test that can miss changes in within-world product mixtures; marginal cluster permutation is primary. Holm adjustment spans all24 tests. These are diagnostic associations, not a reason to alter this run.

## Conditional ties per world

conditional_tied_TV_by_world.csv and .json contain all16 fresh and145 training J3 worlds, with tied/untied conditional occupancy TV at7500 and15000, their signed changes, and tied-minus-untied gaps. Empty strata are null, not zero. Long form is also retained. The values are read directly from completed evaluation archives.

## Actual history-truth K and usage, separately

The all-candidate K distribution is fixed by design, so its p1 does not test the simulated truth distribution. This table separately tests each saved history cohort's true K and true consumption vector. This includes the original training history truth and the fresh background reference truth. No new histories were generated.

| Comparison | Parameter | Median world mean A / selection | Cluster p | World-mean KS p | Holm p12 |
|---|---|---:|---:|---:|---:|
| training_vs_selection_J2 | history_K | 2 / 1.5 | 0.4253 | 0.64884 | 1.0000 |
| training_vs_selection_J2 | history_usage | 1 / 1 | 0.6073 | 0.60633 | 1.0000 |
| nonlegacy_training_vs_selection_J2 | history_K | 2 / 1.5 | 0.4761 | 0.72139 | 1.0000 |
| nonlegacy_training_vs_selection_J2 | history_usage | 1 / 1 | 0.6715 | 0.61292 | 1.0000 |
| fresh_vs_selection_J2 | history_K | 1.5 / 1.5 | 0.9780 | 0.99989 | 1.0000 |
| fresh_vs_selection_J2 | history_usage | 0.875 / 1 | 0.6792 | 0.71641 | 1.0000 |
| training_vs_selection_J3 | history_K | 1.5 / 2 | 0.3001 | 0.48975 | 1.0000 |
| training_vs_selection_J3 | history_usage | 1 / 0.833333 | 0.3692 | 0.94516 | 1.0000 |
| nonlegacy_training_vs_selection_J3 | history_K | 1.5 / 2 | 0.2520 | 0.46327 | 1.0000 |
| nonlegacy_training_vs_selection_J3 | history_usage | 1 / 0.833333 | 0.3659 | 0.93915 | 1.0000 |
| fresh_vs_selection_J3 | history_K | 1.75 / 2 | 0.8514 | 0.95226 | 1.0000 |
| fresh_vs_selection_J3 | history_usage | 1 / 0.833333 | 0.2498 | 0.95226 | 1.0000 |
