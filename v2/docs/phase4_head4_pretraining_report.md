# Head4 generalisation — report before training

Recorded 2026-12-11T12:32:51.211635+00:00. Status: HOLD; no30000-update training run started. Owner go-ahead required. The completed policy rebuild is reused unchanged.

## Data

| Group | Two products | Three products |
|:---|---:|---:|
| Training |152|145|
| Fresh evaluation |16|16|
| Historical reference |0|8|

337 complete policy-world files were checksum-verified, with no missing or extra world. Training grids have7938 K/consumption candidates and626832/4020948 stock-state/price/candidate cells for two/three products. Original eight historical worlds1550931–1550934 and1551931–1551934, all32 selection worlds and canary1740946 are excluded from training. Verified seed overlaps with exclusions and between fresh/existing metadata:zero. No selection or canary outcome was used.

Fresh J2 seeds:830000001–830000016. Fresh J3 seeds:840000001–840000016. Same independent-product design prior, full unchanged menus, full consumption grid and K=0,0.5,…,4.0. The8 historical worlds are reported separately as seen by the step400 trunk. The frozen step400 network is read only for the owner-requested reporting baseline, never as a target or initializer. Initializer remains the explicitly requested update0 trunk and reinitialised four-times-width tanh heads.

Fresh exact-policy/occupancy/fixed-sample generation:785.8637362seconds =13.10minutes. Earlier initial grid compilation was not separately timed and is excluded. All337 worlds retain full exact action distributions over their entire grids, exact stationary occupancy, and pinned evaluation samples (32 uniform plus32 occupancy draws/candidate). Four pre-existing full-policy grids per basket size were reused without resolving; missing policies were reconstructed, with no fitted projections substituted for exact labels.

## Batch and measured end-to-end estimate

Head4 only,30000 updates. Each update samples16 distinct training worlds per basket size, one uniform candidate/world and32 state/price draws/world from70/30 exact occupancy/uniform weighting:32 worlds,1024 examples/update, with unchanged32-example GPU microbatches. No model,batch or update-count reduction. Equal basket-size KL weights; no other training loss. Exact teacher probabilities remain float64; memory-mapped loading changes storage access only. Fixed design-range scaling/clamping,tanh,256-unit G/phi heads,64-unit shared trunk. Fresh Adam1e-3 cosine to1e-5 over the complete30000; no clipping.

CPU dry run and heterogeneous-world CPU/GPU checks passed. Gradient relative discrepancy 1.8967477e-06; policy KL absolute discrepancy<=2.991e-8. Five disposable GPU minibatch updates used only training worlds, not fresh-world accuracy; no trained weights were saved. Median full update 4.6376seconds; slowest 5.2812seconds. Median sampling/loading/collation1.6841seconds/update. Timed fixed-sample evaluation on16 size-spread training worlds, extrapolated across all candidate grids: head4 pass460.2seconds; baseline pass263.0seconds.

Estimated total =30000×median full update +4 head4 evaluation passes +one baseline pass: **39.2hours**. Using the slowest measured full update gives **44.6hours**. Thus report **about39–45hours**, not the earlier8-hour repeated-world compute-only estimate. Five minibatches/16 evaluation candidates do not guarantee the full-run wall time; disk cache,thermal behavior,heterogeneous menu padding,checkpoint and reporting overhead remain. These estimates exceed the owner's24-hour single-run limit. **Do not launch. Do not shrink model,batch or30000 updates. Wait for owner decision.**

Peak GPU allocation: 1104.5MiB; peak reserved:1462.0MiB, below5800MiB on the measured workload. This is a measured preflight peak, not a guarantee for every possible minibatch. Step400 baseline SHA256:2a8328287385eae8fc582c6a1746bed75f962919837531c7457d6a15a0180eb6.

## Fixed future reporting and stop

At7500/15000/22500/30000, report uniform and occupancy means, K bins0/(0,1]/(1,2]/(2,4], current-stock tied/untied strata, per-world means/worldP90/worldmax and training-fresh gaps for all five groups. Final30000 checkpoint is the sole result; intermediate points choose nothing. Save weights,Adam,RNG,schedule and unique-state sampling counters; report distinct training-state coverage at completion. Preserve final-vs-best distinction. Pass freshJ3 occupancy meanTV<=0.02 and each world's occupancy mean<=0.05; target<=0.01. FreshJ2 mean must not worsen against step400 on identical samples. No K recovery,full-objective training or selection run follows without confirmation.

The first timing report hit a NumPy-bool serialization error after measurements. The report writer was corrected to native types; the CPU source guard and full GPU preflight were rerun before these recorded estimates. No production weights or rebuilt policies were modified.
