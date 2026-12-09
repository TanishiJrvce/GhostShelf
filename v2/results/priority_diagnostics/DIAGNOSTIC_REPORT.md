# Priority diagnostics before training changes

A3 COMPLETE: 48 evaluations, eight original156 worlds and eight revised52 worlds at immutable checkpoints200/275/325. The latter cohort was not seen at200. The completed-row aggregation supersedes the initially erroneous live-checkpoint summary (350 with no rows). No model evaluations were rerun or changed.

| Cohort | Step | Mean history loss | Mean per-world K RMS displacement vs exact | Mean signed K displacement |
|---|---:|---:|---:|---:|
| original156 | 200 | 1.490617 | 0.417593 | +0.150909 |
| revised52 | 200 | 1.228052 | 0.201690 | +0.065440 |
| original156 | 275 | 1.706695 | 0.485694 | +0.245078 |
| revised52 | 275 | 1.159568 | 0.236453 | +0.139152 |
| original156 | 325 | 1.702886 | 0.477852 | +0.236401 |
| revised52 | 325 | 1.163896 | 0.230338 | +0.114798 |

Revised52 loss improves5.2% from200 to325 but K RMS displacement worsens14.2%; original156 loss worsens14.2% and displacement14.4%. Only1/8 original worlds and4/8 revised worlds improve K displacement. These diagnose objective/recovery mismatch and forgetting on these fixtures, not a representation impossibility theorem. Different history lengths/priors preclude comparing absolute loss levels between cohorts.

A2 fixed CPU pre-clipping probes: weighted three-product history/combined-policy gradient norm ratios200/275/325/350 =2.819/0.854/1.699/2.002; history-policy cosines=-0.163/+0.220/+0.245/+0.395. Sampled history gradients are substantial; conflict is not consistently negative. Two-product ratios=90.808/69.773/19.038/6.605. These are representative fixed probes, not actual GPU minibatch gradients or optimizer updates. Sampled monotonicity penalty and gradients zero; no global guarantee.

A4 all16 three-product selection worlds at200: identity-set-changing actions carry79.38% of TV versus46.52% exact probability exposure, enrichment1.706; signed class shift+1.31pp. Strict unique-to-unique identity switches carry only4.07% TV versus8.46% exposure, enrichment0.481; ties dominate the broad statistic. Changing minimum value carries97.21% TV. Association does not prove causal architectural failure.

A1: original per-basket policy/pair loss traces were never saved; revised production policy/pair fields pooled across basket sizes. Cannot reconstruct them or infer loss conflict from changing-world history losses. Separate fixed CPU probes now logged every saved25-update checkpoint from350, without changing the GPU process.

B3:100 exact two-product worlds with truths drawn from inference priors: K RMSE0.757617, signed bias-0.037827, coverage99%, mean interval width1.895; actual discrete central interval posterior mass98.946%, randomized PIT central90 fraction92%. Both consumptions essentially exact on deterministic-grid fixtures. Discreteness explains conservative interval mass; these are conditional benchmark checks, not universal calibration evidence.

B2: four fixed histories, K spacing0.5/0.25/0.1: coverage4/4 each, widths1.750/1.8125/1.775; signed K bias-0.53768/-0.55941/-0.56295. Four worlds cannot estimate population coverage. Grid changes also alter discretized endpoint prior weights.

B1: active Phase4 selection/composite truths generated from uniform discrete K prior; earlier Phase5 population truths from truncated discrete normal(mean2,sd1), inferred with uniform prior. Legacy benchmark inventory remains incomplete; variants sharing worlds are not independent evidence.

No training, architecture, inference interval or gate changes. Revised selection400 pending. C/D remain queued until this A/B report.
