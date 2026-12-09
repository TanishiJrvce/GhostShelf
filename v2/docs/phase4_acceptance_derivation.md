# Phase4 acceptance derivation — proposal, not adopted

The gate should protect the scientific answers obtained through the decoder, not a universal action-TV number. The measurable scale is uncertainty under exact inference on the same histories. Mathematics supplies error propagation and sampling uncertainty; how much scientific error to tolerate remains a decision. This document labels that decision rather than disguising a round cutoff as a theorem. This derivation changes no training or selection code, adopts no threshold and adds no acceptance entry to the claims register. Existing background training/progress logging remains separate.

The proposed thresholds are **not adopted**. The practical conclusion is: compare the decoder with exact inference on the SAME histories and prior; bound persistent bias and world-level failures; protect actual economic outputs; use clustered coverage uncertainty without treating a weak test as a pass. Under the explicit one-tail probability budget below, a local-normal calculation gives **10.88698% added MSE**, close to the old10%, rather than an independent justification for25%. The budget itself needs owner approval. Coarse-grid posterior SDs are not automatically a trustworthy precision scale for continuous real-market parameters.

## Prospective protocol and blinding

The initial protocol in results/p4/acceptance_derivation/proposal_locked.json was written before reading current checkpoint results. Its eta, allocation and primary TV definition remain fixed. A later proof check corrected the scale conversion from one-sided CDF distance to total variation; the original is preserved and the correction is explicit in proposal_corrected_tv.json. This is an exploratory proposal, not a pristine preregistration. Exact-only economic calculations use first8 cache worlds per size by source order,8histories/world,156weeks,uniform starting-stock and joint-grid parameter priors. No neural results enter that calculation. Prior conversational knowledge of failures cannot be unlearned; the later comparison is explicitly retrospective and cannot be called a blinded validation. All proposed values below are pending owner approval. The initial CDF-only precision number22.9762% would have flipped some precision-component failures; the corrected TV number10.88698% is used below. This correction occurred after retrospective comparison and is flagged, with an analytic reason independent of checkpoint performance. No active threshold changed.

## 1. Purpose and consumers

Phase5 uses the decoder likelihood inside joint inference of shared trip cost K and consumption, with starting stock integrated out. The frozen-neural interface in scripts/phase5_decoder_interface.py (FrozenNeuralDecoder.solution, observed_log_likelihood, decoder_from_config) consumes the actor and complete menus. scripts/run_phase5_thin_slice.py and run_phase5_population.py pass likelihoods into phase5_grid_inference.posterior and store/population pooling. These implemented pilots vary K/consumption with other costs and sigma fixed. Starting-stock distributions and sigma are planned encoder estimands (docs/project_prompt.md model steps3–4; docs/agent_tasks.md tasks27–30); current backend does NOT jointly estimate sigma or expose a starting-stock posterior as an encoder output. They need separate recovery evidence before that scope is claimed. Small exact-model grid recovery can supply that evidence before an amortised encoder exists; no actor redesign is implied.

Phase6 will use posterior draws to flatten/change menus, hold consumption fixed to measure consolidation/timing, and move consumption through the posted-price demand elasticity to measure expansion. Relevant outputs are units, orders/year, order size, inventory, shortages and expansion/repackaging shares. Task31 in docs/agent_tasks.md and project_prompt.md specify these uses. There is no implemented phase6 entry point to cite. The current calibration counterpart is scripts/calibrate_phase4_downstream.py: posterior, finite_outcomes and one_world. Its existing expansion row is a declared usage change, not an estimated elasticity. A K-only recovery gate cannot certify the future full encoder or decomposition.

Therefore protect (a) observed-history posterior fidelity for all unknown parameters actually inferred; (b) economic posterior means and uncertainty under counterfactual menus; (c) per-world failures; (d) calibration under the correct prior/domain. Sigma/stock/elasticity claims remain unvalidated until measured.

## 2. Exact benchmark uncertainty

For history h, exact weights p_h(theta) proportional to prior(theta)*L_exact(h|theta); theta=(consumption1,K) in the current benchmark. Compute S_h^2=sum p_h(theta)(theta-mean_h)^2, not interval-width/3.29 and not across-world variation in true K. Aggregate by equal world weights, then histories within world: S=sqrt(mean S_h^2). Other product consumptions, costs and sigma are known here. Numerical values and reproducible exact-only evidence will be appended below. Deterministic0.5-unit consumption grids can yield point posteriors; zero SD does not establish arbitrarily precise real consumption. No arbitrary denominator floor is allowed.

For more products, the ideal independent-information extrapolation is S_J=S_J0*sqrt(J0/J). It is an extrapolation, not evidence: shared trips induce dependence and information need not scale this way. With exchangeable information correlation rho, replace J by J_eff=J/[1+(J-1)rho]. The efficient information for K with unknown product consumptions is the Schur complement I_KK-I_Kc I_cc^-1 I_cK, so adding products adds nuisance parameters too. Fixed neural bias does not shrink with J and must be judged against the smaller intended-use SD. Neither extrapolation excuses neural error on small baskets.

## 3. Economic error propagation and a proposed decision budget

For exact economic functional f(theta,menu), compute posterior mean and SD directly across exact candidate outcomes. Local propagation is delta f approximately J_f delta theta; a bias bound B_f and covariance V_delta imply |J_f b| <= B_f and J_f V_delta J_f' <= V_f. For a scalar parameter, the largest local shift is B_f/|d E[f]/d theta|; the largest variance is V_f/(d E[f]/d theta)^2. Take the intersection across economic outputs, not the easiest output. Nonlinear pushforward checks supersede this first-order approximation near thresholds.

ESTABLISHED: posterior total variation <=eta guarantees <=eta change in probability of ANY economic event when both backends apply the SAME deterministic f (data processing). It does not protect a neural counterfactual policy map that differs from exact f. Test that direct policy-map error separately using the exact uncertainty of f. In the joint posterior/policy path, posterior-map and policy-map errors share one budget; they cannot each spend the whole allowance. For a repackaging share R/(R+E), derivatives blow up when R+E is near0; report component intervals and an undefined/unstable share rather than manufacture a percentage.

JUDGEMENT proposed for approval (one explicit operating-point example, not a uniquely derived optimum): eta=0.05, equal to one tail of the already specified nominal90 interval, as a maximum change in posterior probability of a scientific statement. This is a transparent upper allowance, NOT a consequence forced by inventory economics. Half/quarter-tail alternatives are reported below. Equally allocate eta/2 to location bias and eta/2 to precision distortion; changing this allocation is also a judgement.

For a local normal reference, the maximum CDF change from standardized mean shift b is 2*Phi(|b|/2)-1. Allocating0.025 yields b_max=0.0626759640 exact SD. For variance inflation1+v, the total variation is 2*[Phi(x)-Phi(x/sqrt(1+v))], x=sqrt((1+v)*log(1+v)/v). Setting it to0.025 gives v_max=0.1088697678, equivalent to5.3029% SD inflation and90.1819% effective data. These are computed transformations of a declared decision budget, not universal Gaussian laws for these discrete posteriors. Check actual posterior TV and empirical coverage as well.

The allocation can be changed prospectively:25% of eta for bias and75% for precision tightens persistent-bias tolerance;75/25 does the reverse. Equal allocation has no uniquely optimal status. The scale formula above is a local-normal interpretation of estimation-risk inflation, not a claim that the network reports exactly that posterior variance. Direct TV, widths and coverage are still required.

A store-level gate also does not automatically protect an aggregate market claim. For an average overN_eff independent stores, exact uncertainty can shrink as1/sqrt(N_eff), while common decoder bias does not. Replace S by the exact posterior SD of the actual aggregate, including hierarchical cross-store covariance. RMS per-store SD is the correct Bayes-risk scale for individual-store recovery, not a substitute for population-mean uncertainty.

## 4. Separate bias, variance and tails

Let delta=neural posterior mean minus exact posterior mean, on IDENTICAL histories. Systematic bias is E(delta); paired approximation variance is Var(delta). A zero ensemble mean does not make world-specific bias harmless: b(world)=E(delta|world) can persist as histories or products increase, so the per-world check is essential. No claim that paired approximation variance shrinks like1/N is justified without testing it. Report both, per basket size and per world. Proposed global bias limit |E delta|/S <=0.0626759640. Proposed prior-matched added MSE limit r<=0.1088697678, alongside paired variance/S^2<=0.1049414913 when bias uses its full allowance. Do not add independent full bias and variance allowances beyond the total risk budget.

ESTABLISHED: if the exact posterior mean is the Bayes estimator under the actual generating prior, E[(theta_hat_N-theta)^2]-E[(theta_hat_E-theta)^2]=E(delta^2), and exact Bayes risk=E posterior variance. The cross term vanishes by conditional expectation. With mismatched priors or finite benchmarks, it need not vanish: report 2E[(theta_hat_E-theta)delta] explicitly. Thus a generic MSE ratio is NOT automatically an added-variance ratio. Effective data fraction1/(1+r) is only a local unbiased1/N-information analogy, not literal data loss or a bias correction.

Averages cannot hide a canary. Proposed per-world maximum standardized signed displacement <=0.125413556 (the full eta location allowance), AND per-history/posterior event distortion TV<=0.05 on the declared validation histories; report maxima, not merely a percentile. A worst-case history criterion is deliberately stringent and remains a judgement. Population tail claims require enough independent worlds: observing zero bad worlds requires59worlds/size to bound a bad-world rate below5% with95% confidence.16worlds cannot certify that tail claim. Zero exact SD cells receive absolute errors/TV and a grid-resolution limitation, not automatic relative-precision passes.

## 5. Coverage and Monte Carlo uncertainty

For equal histories/world define c_w=mean_h 1{truth in neural90 interval}, C=mean_w c_w, cluster MCSE=sqrt(sum_w(c_w-C)^2/[W(W-1)]). For unequal counts use predeclared equal-world weights (and report them); do not count histories as independent worlds. A further deterministic check follows from the registered TV condition: exact-posterior mass of each neural90 interval is at least0.90-eta if neural enclosed mass is>=0.90. This is the conditional Bayesian coverage protection; empirical truth-inclusion testing still checks generalization and prior assumptions. Nominal90 is not expected to be exactly90 with discrete quantiles: also report actual enclosed posterior mass and prior-matched rank calibration for the exact reference.

JUDGEMENT: one-sided5% error probability, matching one nominal90 tail. A screen for detectable undercoverage is C >=0.90-t_(.95,W-1)*MCSE. This is NON-REJECTION, not certification of adequacy. For adequacy under eta=0.05, require a one-sided95% lower world-cluster coverage bound >=0.85. In the interior, this means C >=0.85+t*MCSE. This0.85 is a scientific shortfall allowance tied to eta, not the observed-coverage cutoff. At boundaries use a bounded/exact confidence treatment; an all-success empirical MCSE0 is not proof of zero uncertainty. With perfect within-world correlation, all16worlds covered give lower bound0.05^(1/16)=0.82925, insufficient even for0.85; at least19such independent worlds are needed. Lower bound0.90 requires29. Cluster bootstrap with16worlds is approximate and must be labelled so.

Selection is32total worlds:16per size x8histories. Early heldout probes are4per size x8histories and cannot certify a gate. A new final-calibration runner/sample size is not yet specified; report thresholds as functions of W/H and freeze final counts before opening final results. Legacy8worlds/size x64histories are not the new untouched final set. Computed critical values and illustrative design-effect thresholds will be appended, including observed cluster-MCSE thresholds for checkpoint comparisons after this protocol is locked.

## 6. Scope beyond2–3 products

A small-basket gate does not authorize44–96-product Iowa baskets. Feasible now: K0 independence, cash/pack identities, full-menu support, permutation/money-scaling checks, physical stock conservation,24/44/96-product CPU/GPU runtime/memory stress, and designed larger simulations with known parameters. These establish identities or self-consistency, not exact large-basket posterior recovery. Independent approximate-solver comparisons, tighter exact bounds or validated large-basket recovery are needed for a full-joint scientific claim. Shared-K information scaling alone does not supply this evidence. Real lengths104/260weeks also require length-specific recovery or the recorded156-span/prior restriction; posted-price-calendar support remains a separate real-data prerequisite.

Why history length matters: locally delta(theta_hat) is approximately I_T^-1 times the history-score error. Both Fisher information I_T and a persistent per-period score error scale with T, leaving a nonvanishing parameter displacement while exact SD shrinks roughly as1/sqrt(T). Matching action probabilities at true states is therefore insufficient. Exact normalized hidden-stock history likelihoods, their parameter response and resulting posteriors are the relevant comparisons. This argument does not excuse an approximation gap; it explains what must be controlled.

## 7. Action TV and sequence V1

Keep action TV0.03/0.10 as diagnostics, not universal scientific stopping rules. A coupling bound on156-period path TV is <=sum_t TV_t:0.03 already gives4.68 (vacuous after capping at1). A sufficient worst-case bound for path TV0.05 would be0.05/156=0.000320513 per step, far stronger than necessary and therefore not recommended. Inverse parameter sensitivity can amplify errors even when one-step TV is small. Conversely, differences among pack identities can matter differently from physical purchase histories.

Keep sequence V1 as an economic-functional gate (current diagnostic path scripts/phase4_score_sequences.py and phase4_sequences.py): direct annual trip/menu-effect errors must fit the same native-unit uncertainty budget, with matched histories/initial priors and counterfactual menus. Include basket composition and stock distribution diagnostics; trip counts alone missed the canary composition error. Exact full-menu normalization, K0 and pack identities remain structural gates, with tolerances from existing numerical precision checks, not learned checkpoint performance.

## Proposed criterion table (pending exact-only measurements and owner approval)

| Criterion | Formula | Computed value | Status | Rationale |
|---|---|---:|---|---|
| Posterior scientific-event distortion | TV(p_E,p_N)<=eta | eta=0.05 | JUDGEMENT; data-processing bound ESTABLISHED | At most one nominal90 tail of probability movement |
| Systematic bias | abs(mean delta)/S<=2Phi^-1((1+eta/2)/2) |0.0626759640 | JUDGEMENT allocation; transform ESTABLISHED for local normal | Explicitly protects persistent shifts |
| Precision / added estimation MSE |r<=v solving normal-scale TV budget |0.1088697678 | JUDGEMENT budget; normal interpretation conditional | Report finite-sample covariance and paired variance separately |
| Paired centered displacement variance |Var(delta)/S^2<=v-b^2 |0.1049414913 | Derived conditional allocation | Avoids double spending bias/variance budget |
| Effective information analogy |1/(1+r) at limit |0.9018191577 | ESTABLISHED algebra, JUDGEMENT interpretation | Local unbiased information analogy only |
| Per-world signed-bias tail |max_w abs(mean_h delta)/S_w<=2Phi^-1((1+eta)/2) |0.1254135559 | JUDGEMENT full per-world allowance | Canary cannot average away |
| Coverage screen |C>=.9-t*clusterMCSE |Data-dependent; computed below | ESTABLISHED estimator;5% test JUDGEMENT | Non-rejection only |
| Coverage adequacy |lower95 world-cluster bound>=.9-eta |Target0.85; empirical cutoff includes MCSE | JUDGEMENT allowance; interval math ESTABLISHED | Does not mistake noisy low coverage for adequacy |
| Economic bias/variance |same budgets in f units using S_f,J_f |Measured below | Conditional derivation | Protects actual Phase6 outputs |
| Sigma, starting stock, elasticity, large baskets |dedicated recovery/native-economic checks |Not yet established | Scope restriction | A conditional K/c pilot cannot certify missing estimands |

All must be reported against the old r<=0.10/coverage>=0.85 as well. No new value is active. The normal-bias and normal-scale translations are conditional proposals; the discrete/multimodal setting still needs direct posterior-event checks. The choice eta=0.05 is visible and changeable only with owner approval before new final results. The earlier suggested25% threshold is not adopted; it corresponds to a looser decision-risk allowance under this particular allocation.

## Alternatives and sensitivity to judgement

| Allowed posterior probability shift eta | Normal bias/SD | Precision r limit |Effective-data analogy |
|---:|---:|---:|---:|
|0.0125 (quarter-tail)|0.01566659|0.02616641|0.97450081|
|0.025 (half-tail)|0.03133414|0.05301978|0.94964978|
|0.05 (one-tail; proposal)|0.06267596|0.10886977|0.90181916|
|0.10 (two tails)|0.12541356|0.22976201|0.81316547|

None is mathematically compulsory. If one-tail is too much movement in the probability of an economic conclusion, approve the half/quarter-tail version instead; do not pick after inspecting checkpoint passes. Normal calibrations are interpretable local translations, not proofs for discrete, multimodal posteriors. Exact finite pushforward/coverage checks remain necessary.

## Gaming and protections

Do not widen intervals, prune menus, alter priors/histories, drop difficult worlds, let signed biases cancel, count histories as worlds, choose checkpoints on final worlds, or normalize by arbitrarily floored SD/MSE. Coverage alone rewards wide intervals; require widths/posterior fidelity and bias/precision jointly. A population-average r can conceal a canary; require world tails. A negative added MSE from finite-sample error cancellation does not establish a better decoder; report paired delta and the cross term. Larger MCSE must not make an imprecise test a certified pass: use INCONCLUSIVE, not PASS. Check monetary/holding-scale domains and sigma/consumption uncertainty; identities and runtime do not prove large-basket recovery.

## Measurement controls

Only CPU code written for this derivation was changed. The existing decoder/trainer/selection sources were not edited, and this task added no acceptance criteria to the claims register. Posterior and economic variances are computed from centered deviations to avoid cancellation around point masses. For CPU economics, identical-quantity pack choices are exactly marginalized using effective cash -sigma*logsumexp(-cash/sigma); all original identities remain in the mathematical sum. This is a free-energy term for solving probabilities, not a reported payment. Holding cost still uses the original posted-price process, and the counterfactual removes discounts at the original double-precision posted unit prices. Physical finite-horizon outcomes start from uniform stock, price regime0,156weeks,no burn-in. Two representative full-pack CPU comparisons give baseline-outcome max error3.46e-11; counterfactual differences up to5.96e-8 additionally reflect correcting the rounded price anchor. The initial uncompressed references and source are preserved under results/p4/acceptance_derivation/uncompressed_reference. No menus were trimmed and no GPU allocation was made.

The consumption-grid warning is substantive: an exact near-point posterior can make a normalized bias astronomically large even for tiny numerical displacements. Such raw ratios must not be interpreted as substantive errors. For degenerate/non-normal cases use absolute displacement and direct posterior-event distances; a normal-reference criterion is not certified there. Do not introduce an arbitrary SD floor to make a pass.

## Exact-only computed evidence

All numbers in this section were calculated without neural weights/results. Eight predetermined full-cache worlds per size,8histories/world,156weeks,uniform starting-stock prior. Candidate consumption spacing0.5; K spacing0.5 initially. Other consumptions,costs,sigma and price process known. Units below are simulator cash/physical units, not estimated Iowa dollar precision.

| Products | Worlds/histories | RMS posterior SD K | Median SD K | K SD range | Consumption SD |
|---|---:|---:|---:|---:|---:|
| 2 | 8/64 | 0.770303 | 0.625827 | 0.00784 to 1.290994 | 0 on represented support |
| 3 | 8/64 | 0.647551 | 0.138379 | 5.29e-26 to 1.145169 | 0 on represented support |

Every history has a point consumption posterior on this deterministic grid. This is grid/model resolution, not a demonstrated real-consumption SD of0. A relative consumption-bias gate cannot be scientifically calibrated from this pilot; stochastic usage/continuous-grid validation is required before that claim. K intervals enclosed98.4933% /99.2067% posterior mass on average; observed coverage was100% for both. The empirical cluster MCSE was0, which does not certify zero Monte Carlo uncertainty. With only8worlds, a worst-case all-success world-cluster lower95 bound is68.7656%. The exact posterior is mathematically calibrated under its actual prior; finite calibration-test power and prior resolution are separate issues.

### K-grid / prior-resolution sensitivity

Same histories and all consumption candidates, uniform discrete K priors on successively finer supports. Endpoint atom weights therefore change; this is sensitivity toward a continuous prior, not evidence that the coarse discrete solver computed its own model incorrectly. Only the first predetermined world/size was refined. No checkpoint was rescored using a different prior/grid.

| Products | K SD at step0.5 | K SD at0.1 | K SD at0.05 | Relative0.1-to0.05 change |
|---|---:|---:|---:|---:|
| 2 | 0.10492995 | 0.13342465 | 0.13342466 | 0.00000% |
| 3 | 0.00263179 | 0.10393390 | 0.10395486 | 0.02017% |

The three-product example changes by about39.5x when refining0.5 to0.1. Its exact uncertainty about the menu-flattening annual-trip effect changes from0.0008919 to0.3707917 trips/year. A tiny tolerance derived from the coarse SD would be misleading for continuous inference. The0.1-to0.05 checks are much more stable in these two cases, but do not establish convergence throughout the domain or for unknown sigma. Final inference priors/grids must be fixed and resolution-checked before using their SDs to set native tolerances. This does not excuse any neural displacement against the existing matched coarse benchmark.

### Measured economic propagation

The exact finite-horizon operator is the mechanism of calibrate_phase4_downstream.finite_outcomes, adapted to uniform starting stock,price regime0,156weeks,no burn-in. Complete physical menus are preserved. The counterfactual removes quantity discounts at original posted unit prices while preserving pack identities and orderable quantities. This is a precisely declared menu experiment, not an estimated demand elasticity.

The estimands here are EXPECTED annual trips / expected menu effects. Their posterior SD is parameter uncertainty; future randomized orders have additional predictive variance. Do not add future decision noise to make a biased estimate of an expected policy effect look accurate.

| Products | Functional | Exact posterior RMS SD S_f | Proposed mean-shift budget b*S_f | Proposed centered variance budget (v-b²)*S_f² |
|---|---|---:|---:|---:|
| 2 | trips_year | 0.5422374 | 0.033985252 | 0.030855044 |
| 2 | flat_minus_menu_trips_year | 0.1484581 | 0.0093047546 | 0.0023128903 |
| 3 | trips_year | 0.083718702 | 0.0052471504 | 0.00073551614 |
| 3 | flat_minus_menu_trips_year | 0.013592358 | 0.00085191417 | 1.9388172e-05 |

These values are conditional coarse-grid illustrations, NOT adopted trip-error thresholds. The grid-sensitivity example above shows why they cannot be promoted to universal real-data tolerances. Use the finest justified reference uncertainty for the actual estimand. Four fixed point experiments also measured actual propagation:

| Products / world | K perturbation | Annual-trip error | Exact trip SD | Menu-effect error (trips/year) | Exact menu-effect SD |
|---|---:|---:|---:|---:|---:|
| 2 / 0 | +0.10 | -0.464550 | 0.324156 | -0.005750 | 0.002802 |
| 2 / 1 | +0.10 | -0.011029 | 0.131678 | -0.001360 | 0.018871 |
| 3 / 0 | +0.10 | -0.199780 | 0.009556 | -0.340502 | 0.000892 |
| 3 / 1 | +0.10 | -1.264083 | 0.122218 | -0.160407 | 0.020089 |

For a first-order shift in K, the permitted local bias is min_f[b*S_f/abs(J_fK)]; permitted independent centered variance is min_f[(v-b²)*S_f²/J_fK²]. At the first two-product point, the measured0.1 secants give0.0030548 cash units and about0.0002493 squared cash units respectively, intersecting annual trips and the menu effect. These are LOCAL secant calculations against the coarse reference, not globally certified tolerances: the first three-product point illustrates how a coarse nearly-point posterior can produce a meaningless tiny bound. The full per-history sensitivities and limits are in economic_summary.json and exact_* files.

Consumption+0.5 changed expected weekly quantity by0.4968–0.4999 units in the four tests, while annual trips changed between-1.6744 and+0.5914. Consumption errors clearly matter even when a K-only gate passes. A0.5-grid secant does not validate sub-grid consumption derivatives. The K0.25 checks also reveal nonmonotone counterfactual differences, so do not biselect an assumed monotone response to invent a global safe K error.

Inventory accounting explains the decomposition: Q_total = fulfilled consumption_total + final stock-initial stock. Holding desired consumption fixed, a menu's quantity effect is due to changed stock accumulation/unwinding and shortages; it is not automatically real expansion. A repackaging share therefore needs a declared horizon and a nondegenerate denominator. The current harness cannot provide uncertainty for an estimated elasticity or the final expansion share because that full pipeline is not implemented. Those criteria stay UNESTABLISHED, not silently passed.

### Extrapolation to larger baskets (not validation)

| Anchor | Ideal SD at44products | Ideal SD at96products |
|---|---:|---:|
| 2-product RMS SD | 0.164229 | 0.111184 |
| 3-product RMS SD | 0.169086 | 0.114472 |

These are independent-information extrapolations only. Correlation, shared trips, price expectations and unknown consumption/sigma can invalidate them. For example rho=0.1 gives information saturation instead of unlimited sqrt(J) precision. Large-basket simulations generated by the same neural policy cannot independently certify that policy. Exact exchangeable/lumpable large-basket special cases could add stronger nonzero-K policy evidence, but are not built here; isolated3-product marginals are not a valid oracle for a44-product environment with shared trips.

### Coverage thresholds for the actual designs

Under the nominal90 Bernoulli planning approximation, cluster design effect is1+(H-1)*rho and MCSE=sqrt[.09*(1+(H-1)*rho)/(W*H)]. Empirical cluster-MCSE must replace this planning approximation when results are available. The proposed one-sided95 criterion uses t_(.95,W-1), not an unlabelled multiplier2.

| Design | W / H per basket size | Assumed rho | MCSE | Undercoverage-screen cutoff .9-t*MCSE | Approx. adequacy observed cutoff .85+t*MCSE |
|---|---|---:|---:|---:|---:|
| Selection32total | 16/8 | 0 | 0.026517 | 0.853515 | 0.896485 |
| Selection32total | 16/8 | 0.1 | 0.034573 | 0.839391 | 0.910609 |
| Selection32total | 16/8 | 1 | 0.075000 | 0.768521 | 0.981479 |
| Early probe8total | 4/8 | 0 | 0.053033 | 0.775194 | 0.974806 |
| Early probe8total | 4/8 | 0.1 | 0.069147 | 0.737273 | 1.012727 |
| Early probe8total | 4/8 | 1 | 0.150000 | 0.546995 | 1.203005 |
| Legacy recovery16total | 8/64 | 0 | 0.013258 | 0.874881 | 0.875119 |
| Legacy recovery16total | 8/64 | 0.1 | 0.035822 | 0.832133 | 0.917867 |
| Legacy recovery16total | 8/64 | 1 | 0.106066 | 0.699050 | 1.050950 |

An adequacy cutoff above1 means that small design cannot establish adequacy with that approximation. At all-success boundaries use the exact bound discussed above, not a zero-MCSE claim. Changing calibration-test confidence to90% makes adequacy easier to establish but permits more false certifications;99% is stricter and needs more worlds.5% is an explicitly chosen test-error budget. Additional independent worlds matter more than extra correlated histories. If the new final design repeats16x8per basket, use the selection row; no final sample count is silently assumed here because only the final seed is reserved in active code.

## Retrospective checkpoint comparison — opened after the initial protocol

The table uses the benchmark each checkpoint actually ran on. Step0/200 are32selection worlds x8histories. The latest probe at comparison cutoff was step250:8seen original156 worlds x4histories and4heldout156 worlds x8histories, separately per basket size. A probe is not a final gate evaluation. No final-calibration worlds were opened.

| Checkpoint / cohort | Products | Mean bias / exact RMS SD | Added K MSE | Coverage | Max absolute world K bias | Old combined gate | Corrected proposed precision component |
|---|---:|---:|---:|---:|---:|---|---|
| original_selection_0 | 2 | 0.15205 | +71.558% | 81.250% | 0.981159 | FAIL | FAIL |
| original_selection_0 | 3 | 0.06828 | +247.473% | 75.781% | 2.302665 | FAIL | FAIL |
| original_selection_200 | 2 | 0.22128 | +37.475% | 78.906% | 1.597302 | FAIL | FAIL |
| original_selection_200 | 3 | 0.02034 | +241.851% | 79.688% | 2.302665 | FAIL | FAIL |
| latest_probe_250_original156 | 2 | 0.03842 | +13.973% | 96.875% | 0.378365 | FAIL | FAIL |
| latest_probe_250_original156 | 3 | 0.26673 | +39.808% | 90.625% | 1.022963 | FAIL | FAIL |
| latest_probe_250_heldout156 | 2 | 0.55782 | -32.008% | 75.000% | 1.278971 | FAIL | PASS |
| latest_probe_250_heldout156 | 3 | 0.46850 | +477.111% | 46.875% | 2.302665 | FAIL | FAIL |

No row establishes a full proposed pass. In fact the registered TV tail condition can be disproved from the stored means alone: with K in[0,4], abs(E_N K-E_E K)<=4*TV. Thus the maximum per-world mean displacement divided by4 is a lower bound on at least one history's posterior TV. Every listed cohort has a bound exceeding0.05. No direct per-history TV pass is inferred from a small mean error; this bound proves failure only when large. The canary displacement2.302665 implies TV>=0.575666 for at least one history. This is posterior TV, not action TV, and needs neither a normal approximation nor a fine-SD denominator. Small overall signed bias therefore cannot hide the canary.

| Checkpoint / cohort | Products | Cluster MCSE | Computed coverage-screen cutoff | Computed adequacy point cutoff | Lower95 coverage bound |
|---|---:|---:|---:|---:|---:|
| original_selection_0 | 2 | 0.070341 | 0.776688 | 0.973312 | 0.689188 |
| original_selection_0 | 3 | 0.084216 | 0.752366 | 0.997634 | 0.610178 |
| original_selection_200 | 2 | 0.078825 | 0.761816 | 0.988184 | 0.650878 |
| original_selection_200 | 3 | 0.074717 | 0.769017 | 0.980983 | 0.665892 |
| latest_probe_250_original156 | 2 | 0.031250 | 0.840794 | 0.909206 | 0.909544 |
| latest_probe_250_original156 | 3 | 0.065763 | 0.775407 | 0.974593 | 0.781657 |
| latest_probe_250_heldout156 | 2 | 0.250000 | 0.311659 | 1.438341 | 0.161659 |
| latest_probe_250_heldout156 | 3 | 0.271833 | 0.260278 | 1.489722 | 0.000000 |

The seen two-product step250 row meets the approximate Student coverage-adequacy bound; the other listed rows do not. None is a full proposed pass because bias/precision/tail conditions are joint requirements. This is not a claim that a known exact decoder fails its mathematical calibration. A finite low-power test can be inconclusive even when the model is correct. Direct teacher posterior mass/TV provides the conditional check, while an independent larger final design is needed for a population calibration claim. Per-history TV/conditional interval mass and checkpoint-specific economic posterior errors are not stored in these aggregate reports, so only necessary-failure bounds are scored; missing quantities are not filled in as passes.

### Explicit outcome-flip / protocol audit

1. Raising10% to the initial CDF-only22.9762% would flip the precision component of the first-compared step225 two-product seen-world result (12.580%), and the later step250 result (13.973%), from FAIL to PASS. It would also flip the initial step200 seen-world two-product result (11.500%). This must be flagged; the family was chosen before this comparison, but prior conversation had already suggested25%, so this is not a pristine blind choice.
2. The independent proof correction uses total variation rather than a one-sided CDF distance for a normal scale change. Same eta and allocation, corrected precision bound10.88698%. Neither12.580%,13.973% nor11.500% passes it. The original proposal_locked.json is preserved unchanged; proposal_corrected_tv.json records why and when. No criterion was changed to rescue a checkpoint.
3. Replacing85% observed coverage with .90-2*clusterMCSE (or the t-based screen) WOULD flip several previously failed coverage components to non-rejection, including the step200 selections. That is weak-test power, not evidence of adequate coverage; it is not accepted as a standalone gate. Adequacy/conditional-posterior protections remain necessary.
4. Previously absent mean-bias and per-world posterior checks can turn an apparent precision-only success into a failure. The latest heldout two-product row has negative added MSE yet a large mean displacement: the finite-benchmark cross term is substantial. Negative r is not literal extra data or proof of decoder fidelity.
5. No complete old FAIL becomes a proposed full PASS in the evaluated rows. No final evidence has been consulted. No proposed acceptance value is adopted. A definitive future test needs owner-approved decision budget, resolved inference grid/prior and fixed untouched-world counts before opening results.

## Recommendation for approval

Approve the scientific decision budget first, not a convenient MSE percentage. The worked proposal uses eta0.05 with equal location/precision allocation; its local-normal equivalents are bias0.062676 exact SD and added MSE10.88698%, with a direct posterior tail check and native-economic checks. Half/quarter-tail alternatives are stricter; a two-tail budget permits22.9762%. Current data do NOT independently establish25% as acceptable. Keep the active gate unchanged until approval. Even after approval, this conditional2–3-product pilot must not be advertised as validation of sigma, continuous consumption, the full Phase6 decomposition or44–96-product inference.

## Reproduction and time box

CPU scripts: derive_phase4_acceptance.py; summarize_phase4_exact_uncertainty.py; measure_phase4_parameter_propagation.py; refine_phase4_exact_scale.py (--step0.1 and0.05); score_phase4_acceptance_proposal.py. Evidence: results/p4/acceptance_derivation. Exact economic sweep16worlds took511.65s with peak1278.5MB; grid0.1 refinement97.81s/667.5MB; grid0.05 refinement213.72s/668.5MB. Original uncompressed references are preserved. This is a proposal report, not a training, selection, claims-register or final-calibration change.
