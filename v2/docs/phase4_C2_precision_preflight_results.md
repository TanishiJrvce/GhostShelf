# C2 source-matched CPU/GPU preflight precision

Recorded 2026-12-22T09:49:30.110940+00:00. All components PASS under the exact owner-approved limits. Both basket-size CPU streamed-vs-reference history-gradient differences are0. Numerical results were delivered in chat before writing precision_reported.json and before any optimizer step.

| Products | Component | CPU loss | GPU loss | Absolute loss difference | Relative loss difference | Gradient relativeL2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | policy | 0.03301897677 | 0.03301840013 | 5.7664908e-07 | 1.7464172e-05 | 4.2773705e-06 |
| 2 | matched_pair | 0.00488270927 | 0.004882691929 | 1.7341286e-08 | 3.5515704e-06 | 6.5188437e-06 |
| 2 | posterior | 0.5845769782 | 0.5844597358 | 0.00011724237 | 0.00020055933 | 0.00011563105 |
| 3 | policy | 0.0526989256 | 0.05269825121 | 6.743836e-07 | 1.2796914e-05 | 5.0622164e-06 |
| 3 | matched_pair | 0.01263010451 | 0.01263007445 | 3.0064473e-08 | 2.380382e-06 | 1.0213263e-05 |
| 3 | posterior | 1.504942558 | 1.505312805 | 0.00037024634 | 0.00024602025 | 0.00017188081 |

Posterior loss passes the approved relative branch in both sizes:0.0200559% and0.0246020% against0.1%; their absolute differences exceed1e-4. Posterior-gradient relativeL2 is1.15631e-4 /1.71881e-4 against1e-3. Policy/pair guards retain gradient1e-4 and absolute-loss1e-5. No nonfinite values occurred. No limits were changed beyond the recorded owner confirmation.

The preflight worker stopped normally at REPORT_PRECISION_BEFORE_OPTIMIZER. After reporting, one worker was launched to reuse the source-matched precision result and continue frozen-weight timings (8/16distinct posterior worlds, both basket sizes),40fixed-weight calibration batches and40disposable optimizer updates. These are preflight copies from checkpoint15,000; no production fine-tune is authorized or started. No head4 checkpoint was selected or changed. Full timing projections are pending actual measurements.

At this report B567completed worlds; histories565archives/4520histories. The consumer was waiting briefly for policy availability; no error was recorded.
