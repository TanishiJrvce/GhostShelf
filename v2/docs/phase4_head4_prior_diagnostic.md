# Retained training, fresh and selection prior diagnostic

No world generation, model evaluation or training change. Values describe saved world tensors, not a regenerated approximation.

## Generating design and candidate prior

The current independent_world generator draws each product's menu kind independently and uniformly from flat/case/all_units/incremental/pack. Capacity is uniform on{2,3,4}; usage is uniform over0.5-step values from0.5 to capacity/2. Sigma is uniform0.05â€“0.30. Per-product monetary multiplier is uniform0.8â€“1.2; primitive line cost is uniform0â€“1, holding rate log-uniform0.02â€“0.20, shortage cost uniform4â€“30, and discounts uniform0.05â€“0.30. Normalized cost contexts and actual monetary multipliers are separately reported.

Price process is selected by product1: probability0.2 deterministic three-state temporary-discount cycle, probability0.3 constant prices/identity transition, probability0.5 symmetric persistent Markov chain with diagonal uniform0.5â€“0.95. Each product samples its own price-vector mode while sharing product1's transition. This distinction matters: constant item prices and the shared transition need not have the same mode.

History grids replace the base continuous K draw with all nine K values0,0.5,...,4, and replace product1 usage with every allowed half-unit value. These are uniform discrete inference/training candidate grids, not continuous K draws. Other products' usage and sigma are fixed within a world. full_menus(index0) adds a second all-unit/incremental breakpoint or a third pack option. Fresh worlds and selection32 use this history_group-style design. Window worlds use the same independent-world economic generator, even though their original history starts/lengths differ.

Historical retained caches are reported as their own source groups rather than asserting identical generating laws from current source alone. Their saved menu-pattern and price-process frequencies below expose any earlier deterministic-pattern design. No source group is silently pooled away.

| Source | Worlds | Sigma min / median / max | Usage min / median / max | Price modes |
|---|---:|---|---|---|
| history_training/stream_J2 | 4 | 0.08519 / 0.13602 / 0.13663 | 0.5 / 1 / 2 | {'constant': 1, 'persistent_markov': 2, 'deterministic_cycle': 1} |
| extended_runout_history/training_history_J2 | 20 | 0.06302 / 0.15195 / 0.27316 | 0.5 / 1 / 2 | {'deterministic_cycle': 7, 'persistent_markov': 8, 'constant': 5} |
| history_windows_two_v2_J2 | 128 | 0.05129 / 0.18804 / 0.29756 | 0.5 / 1 / 2 | {'constant': 40, 'persistent_markov': 71, 'deterministic_cycle': 17} |
| history_training/stream_J3 | 4 | 0.07629 / 0.10862 / 0.15340 | 0.5 / 1 / 2 | {'persistent_markov': 4} |
| extended_runout_history/training_history_J3 | 12 | 0.07125 / 0.15570 / 0.27689 | 0.5 / 1 / 2 | {'constant': 6, 'deterministic_cycle': 3, 'persistent_markov': 3} |
| history_windows_v2_J3 | 129 | 0.05482 / 0.19173 / 0.29753 | 0.5 / 1 / 2 | {'persistent_markov': 69, 'constant': 33, 'deterministic_cycle': 27} |
| fresh_J2 | 16 | 0.11947 / 0.20260 / 0.29461 | 0.5 / 1 / 2 | {'deterministic_cycle': 2, 'constant': 2, 'persistent_markov': 12} |
| fresh_J3 | 16 | 0.06327 / 0.15966 / 0.28882 | 0.5 / 1 / 2 | {'constant': 5, 'persistent_markov': 9, 'deterministic_cycle': 2} |
| selection32_J3 | 16 | 0.05192 / 0.10995 / 0.28783 | 0.5 / 1 / 2 | {'persistent_markov': 8, 'constant': 4, 'deterministic_cycle': 4} |
| selection32_J2 | 16 | 0.10055 / 0.17655 / 0.27888 | 0.5 / 1 / 2 | {'constant': 4, 'persistent_markov': 9, 'deterministic_cycle': 3} |

All source-specific capacity vectors, usage/K/sigma/cost quantiles, menu patterns, transition matrices, stay probabilities and per-world records are in prior_diagnostic/distributions.json. Analytic source laws and empirical retained draws are distinct: matching ranges do not establish one identical prior.

## Conclusion from historical source and retained draws

The complete pool is a mixture, not one identical prior. Four J2 and four J3 legacy stream worlds come from git commit1ed16df history_group, which calls scenarios(1,...)[0]; its deterministic first menu pattern is flat/case forJ2 and flat/case/all_units forJ3. All four saved worlds of each size have exactly that pattern. Their capacity/cost/price-process/sigma laws otherwise use the same declared small-world ranges. Their base K=0 is overwritten by the full0–4 candidate grid, so these grids are not K=0-only.

The remaining148 J2 and141 J3 training worlds, fresh worlds and selection32 use the independent-menu history design. They share the design law, with different finite draws and source history protocols. For J3, saved window sigma median0.19173, extended0.15570, fresh0.15966 and selection0.10995; this is a finite-cohort difference, not evidence that sigma was selected on results. Full source-specific cost and price distributions are reported in the JSON.

Menu terminology: case orders have a flat per-unit cash schedule plus a physical order-unit constraint; the context-derived menu labels retain case rather than treating those products as unconstrained flat-price products.
