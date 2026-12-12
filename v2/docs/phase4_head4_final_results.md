# Head4 final30,000: completed result

Training and final evaluation are complete. The final checkpoint remains the result, irrespective of earlier monitoring points. No alternative checkpoint was selected. The three-product policy generalisation criteria are NOT met; this is not a frozen scalable-decoder pass and not a K-recovery result.

Evaluation completed00:02IST on13December2026, all337worlds, 922.446s (15.37min). CheckpointSHA256:4059023a65d62b16188dcdd0db32b856e46e868da0d695744c3a1195ea16d2a1.

| Group | Occupancy TV | Uniform TV | Occupancy worldP90 | Occupancy world maximum |
| --- | ---: | ---: | ---: | ---: |
| training_J2 | 0.01357208 | 0.04201484 | 0.02783582 | 0.04106927 |
| training_J3 | 0.02434081 | 0.08668835 | 0.04397279 | 0.08155915 |
| fresh_J2 | 0.03099148 | 0.05943768 | 0.05913645 | 0.07818096 |
| fresh_J3 | 0.05108495 | 0.12004171 | 0.08000047 | 0.16647950 |
| historical8_seen_by_step400_trunk | 0.03607505 | 0.11907793 | 0.05296459 | 0.05692452 |

| Three-product criterion | Required | Final | Outcome |
| --- | ---: | ---: | --- |
| Fresh occupancy mean | <=0.02 | 0.05108495 | NOT MET |
| Largest fresh-world occupancy TV | <=0.05 | 0.16647950 | NOT MET |
| Fresh occupancy target | <=0.01 | 0.05108495 | NOT MET |

7/16 fresh three-product worlds exceed0.05; worst world840000014. Fresh two-product guard passes in both weightings: occupancy0.03099148 versus step4000.05358985; uniform0.05943768 versus0.10236482. These are action-policy measurements, not new recovery results.

| Update | TrainingJ3 occupancy TV | FreshJ3 occupancy TV | FreshJ3 maximum | FreshJ2 occupancy TV |
| --- | ---: | ---: | ---: | ---: |
| 7500 | 0.04407503 | 0.05606202 | 0.14357911 | 0.03822203 |
| 15000 | 0.03253534 | 0.05105817 | 0.13282986 | 0.03323964 |
| 22500 | 0.02713193 | 0.04692621 | 0.14265780 | 0.03233658 |
| 30000 | 0.02434081 | 0.05108495 | 0.16647950 | 0.03099148 |

Final-quarter trainingJ3 change:-0.00279112; freshJ3:+0.00415874. Training improves while fresh error rises, a generalisation-gap/overfitting pattern under this fixed evaluation. TrainingJ3 itself remains above0.02, so remaining fit error also exists: this is not evidence of memorisation alone or a unique architectural cause. The enlarged-world policy pool is already being built; no new training has been launched.

| Weighting/group | K=0 | 0<K<=1 | 1<K<=2 | 2<K<=4 | Tied current stocks | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| training_J3/occupancy | 3.6568281e-09 | 0.03808762 | 0.02630934 | 0.02437449 | 0.02415063 | 0.02825925 |
| training_J3/uniform | 2.911587e-09 | 0.09793865 | 0.10074993 | 0.10106820 | 0.06127128 | 0.09412057 |
| fresh_J3/occupancy | 3.3095144e-09 | 0.06122028 | 0.05419401 | 0.05800522 | 0.05265560 | 0.04796187 |
| fresh_J3/uniform | 2.4741686e-09 | 0.12512417 | 0.14677039 | 0.13786169 | 0.09656889 | 0.12626492 |
| training_J2/occupancy | 2.9063034e-09 | 0.02445964 | 0.01585419 | 0.01303998 | 0.01404699 | 0.01567525 |
| training_J2/uniform | 2.300053e-09 | 0.05241345 | 0.04930147 | 0.04746637 | 0.01537313 | 0.04649735 |
| fresh_J2/occupancy | 4.9737688e-09 | 0.03727686 | 0.03878492 | 0.03867247 | 0.02907668 | 0.04039620 |
| fresh_J2/uniform | 3.8446986e-09 | 0.06509185 | 0.07288090 | 0.07136827 | 0.02405800 | 0.06608253 |

Per-world occupancy/uniform results and all K-bin/tie strata are in final_per_world.csv and the complete evaluation summary. Historical8worlds are labelled seen by the step400trunk and are not fresh evidence.

Distinct training-state sampling coverage: two-product621385/626832=99.131%; three-product2535077/4020948=63.047%; overall3156462/4647780=67.913%. Counts are defined over world,candidate,stock,price cells, not purchase histories.

CPU decoder latency on the same three-product synthetic input: finalhead4median4.568ms; step400median3.424ms (about1.33x). This measures a complete factorised basket distribution, without enumerating every labelled basket, and is diagnostic only.

Every1000and quarter checkpoint is retained with optimizer, scheduler, NumPy/Torch/CUDA RNG and sampling counts. All final per-state native/exact probabilities, feasibility masks and G/phi archives are retained locally. Verification details are in final_artifact_verification.json. Native probabilities are not silently renormalized.

Authorized follow-ons: the source-matched CPU/GPU preflight started on a copy of15,000 with owner-approved precision guards and zero optimizer movement until actual differences are reported; the finalhead4identical-product known-stock scale test started separately on CPU. Neither is production fine-tuning. The scale worker stopped its first world on a native-mass check; a read-only 105state diagnostic measured maximum native mass error2.05172e-5 and macro-vs-labelled mass difference2.05207e-5. At stock[1.5,1.5,1.5] only the zero basket is feasible; its log probability changes with the action-query batch shape, consistent with mixed-precision arithmetic. No normalization or guard change was made, no scale K-recovery result exists, and the scale run remains stopped pending that report. Existing histories/exact solves are preserved.

No Phase4freeze, new hidden-stock K recovery, selection or full-objective production training is claimed or launched.
