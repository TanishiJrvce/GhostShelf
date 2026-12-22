# Manual resume and scale precision control

Recorded 2026-12-22T08:55:41.649220+00:00 from the execution clock. Owner explicitly requested continuation. Reboot recovery and scheduled monitoring remain disabled.

Resumed the data-only B policy builder and compact-history consumer from509complete worlds/archives (255J2,254J3;4072histories), preserving11candidate shards of the next36-candidate three-product world. Startup source/approval/final-checkpoint hashes and all11partial shard checksums pass. B rechecks existing completed shards before proceeding; its transient loop counter is the number rechecked, not the total number retained. No cached world was discarded or regenerated.

Resumed the authorized disposable preflight, beginning with its incomplete source-matched CPU correctness check. Config stays16distinct posterior worlds with additive pairs, timing8/16; posterior precision guards exactly as approved. The script exits before any optimizer step until actual CPU/GPU loss/gradient differences are reported. No full-objective production training is authorized. Main head4final30k result remains fixed.

Scale arithmetic control, CPU only: one failed world1200000300, all105aggregate state/price combinations, same final checkpoint and exact unchanged parameter values. Compared native mixed neural arithmetic with the existing isolated FP64 reference wrapper. Full labelled baskets, macro representatives and action-query chunks1/4/27 were compared. No stock/action candidates were dropped.

| Metric | Existing mixed arithmetic | FP64 reference control |
| --- | ---: | ---: |
| max_native_mass_error | 2.05172000116e-05 | 8.07132138902e-14 |
| max_macro_mass_error | 1.21315605552e-05 | 7.90478793533e-14 |
| max_batch_logprob_difference | 2.05205226962e-05 | 1.13686837722e-13 |
| max_macro_vs_labelled_mass_difference | 2.05207331712e-05 | 5.68434188608e-14 |

Maximum native-vs-FP64 policy half-L1 on the same labelled baskets:1.02586000058e-05; max log-probability difference:5.75067347768e-05. Weight identity error0; runtime8.078s; zero optimizer updates.

Interpretation: batch-shape-sensitive finite-precision neural arithmetic explains the small normalization discrepancy on this tested world. FP64 restores mass and batching consistency to near machine precision. This result does not establish behavior at largerJ. It is much smaller than the measured generalisation error and does not explain away head4 recovery/action shortfalls.

The scale sweep remains stopped. A separately labelled FP64 arithmetic-reference scale evaluation is a concrete option; neither it nor any production precision/scoring change has been adopted. No guard was relaxed and no renormalization was introduced. The approved mixed GPU preflight remains unchanged.
