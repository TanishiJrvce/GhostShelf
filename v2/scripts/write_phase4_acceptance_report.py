import json,math,statistics
from pathlib import Path
base=Path('v2/results/p4/acceptance_derivation');p=Path('v2/docs/phase4_acceptance_derivation.md');s=p.read_text(encoding='utf-8')
u=json.loads((base/'exact_uncertainty.json').read_text());comp=json.loads((base/'checkpoint_comparison.json').read_text());econ=json.loads((base/'economic_summary.json').read_text());b=.06267596404285296;v=.10886976781416746;vc=v-b*b
for j,rows in econ.items():
 for r in rows:
  S=r['rms_posterior_SD'];r['total_added_MSE_budget']=v*S*S;r['centered_variance_budget']=vc*S*S;r.pop('variance_budget',None)
(base/'economic_summary.json').write_text(json.dumps(econ,indent=2),encoding='utf-8',newline='\n')
q='''The proposed thresholds are **not adopted**. The practical conclusion is: compare the decoder with exact inference on the SAME histories and prior; bound persistent bias and world-level failures; protect actual economic outputs; use clustered coverage uncertainty without treating a weak test as a pass. Under the explicit one-tail probability budget below, a local-normal calculation gives **10.88698% added MSE**, close to the old10%, rather than an independent justification for25%. The budget itself needs owner approval. Coarse-grid posterior SDs are not automatically a trustworthy precision scale for continuous real-market parameters.

'''
s=s.replace('## Prospective protocol and blinding',q+'## Prospective protocol and blinding',1)
s=s.replace('Training, selection code, active thresholds and the claims register are unchanged.', 'This derivation changes no training or selection code, adopts no threshold and adds no acceptance entry to the claims register. Existing background training/progress logging remains separate.')
s=s.replace('## 4. Separate bias, variance and tails','''A store-level gate also does not automatically protect an aggregate market claim. For an average overN_eff independent stores, exact uncertainty can shrink as1/sqrt(N_eff), while common decoder bias does not. Replace S by the exact posterior SD of the actual aggregate, including hierarchical cross-store covariance. RMS per-store SD is the correct Bayes-risk scale for individual-store recovery, not a substitute for population-mean uncertainty.

## 4. Separate bias, variance and tails''')
start=s.index('## Exact-only computed evidence')
s=s[:start]+'''## Exact-only computed evidence

All numbers in this section were calculated without neural weights/results. Eight predetermined full-cache worlds per size,8histories/world,156weeks,uniform starting-stock prior. Candidate consumption spacing0.5; K spacing0.5 initially. Other consumptions,costs,sigma and price process known. Units below are simulator cash/physical units, not estimated Iowa dollar precision.

| Products | Worlds/histories | RMS posterior SD K | Median SD K | K SD range | Consumption SD |
|---|---:|---:|---:|---:|---:|
'''
for j in ('2','3'):
 d=u['by_products'][j];s+=f"| {j} | {d['worlds']}/{d['histories']} | {d['rmsSD'][1]:.6f} | {d['medianSD'][1]:.6f} | {d['minSD'][1]:.3g} to {d['maxSD'][1]:.6f} | 0 on represented support |\n"
s+='''
Every history has a point consumption posterior on this deterministic grid. This is grid/model resolution, not a demonstrated real-consumption SD of0. A relative consumption-bias gate cannot be scientifically calibrated from this pilot; stochastic usage/continuous-grid validation is required before that claim. K intervals enclosed98.4933% /99.2067% posterior mass on average; observed coverage was100% for both. The empirical cluster MCSE was0, which does not certify zero Monte Carlo uncertainty. With only8worlds, a worst-case all-success world-cluster lower95 bound is68.7656%. The exact posterior is mathematically calibrated under its actual prior; finite calibration-test power and prior resolution are separate issues.

### K-grid / prior-resolution sensitivity

Same histories and all consumption candidates, uniform discrete K priors on successively finer supports. Endpoint atom weights therefore change; this is sensitivity toward a continuous prior, not evidence that the coarse discrete solver computed its own model incorrectly. Only the first predetermined world/size was refined. No checkpoint was rescored using a different prior/grid.

| Products | K SD at step0.5 | K SD at0.1 | K SD at0.05 | Relative0.1-to0.05 change |
|---|---:|---:|---:|---:|
'''
for j in (2,3):
 coarse=next(r for r in u['rows'] if r['products']==j and r['index']==0);f=json.loads((base/f'fine_{j}.json').read_text());fine=json.loads((base/f'fine_0p05_{j}.json').read_text());a=f['rms_parameter_SD'][1];z=fine['rms_parameter_SD'][1]
 s+=f"| {j} | {coarse['rmsSD'][1]:.8f} | {a:.8f} | {z:.8f} | {100*(z-a)/a:.5f}% |\n"
s+='''
The three-product example changes by about39.5x when refining0.5 to0.1. Its exact uncertainty about the menu-flattening annual-trip effect changes from0.0008919 to0.3707917 trips/year. A tiny tolerance derived from the coarse SD would be misleading for continuous inference. The0.1-to0.05 checks are much more stable in these two cases, but do not establish convergence throughout the domain or for unknown sigma. Final inference priors/grids must be fixed and resolution-checked before using their SDs to set native tolerances. This does not excuse any neural displacement against the existing matched coarse benchmark.

### Measured economic propagation

The exact finite-horizon operator is the mechanism of calibrate_phase4_downstream.finite_outcomes, adapted to uniform starting stock,price regime0,156weeks,no burn-in. Complete physical menus are preserved. The counterfactual removes quantity discounts at original posted unit prices while preserving pack identities and orderable quantities. This is a precisely declared menu experiment, not an estimated demand elasticity.

The estimands here are EXPECTED annual trips / expected menu effects. Their posterior SD is parameter uncertainty; future randomized orders have additional predictive variance. Do not add future decision noise to make a biased estimate of an expected policy effect look accurate.

| Products | Functional | Exact posterior RMS SD S_f | Proposed mean-shift budget b*S_f | Proposed centered variance budget (v-b²)*S_f² |
|---|---|---:|---:|---:|
'''
for j in ('2','3'):
 for index in (1,5):
  r=econ[j][index];s+=f"| {j} | {r['outcome']} | {r['rms_posterior_SD']:.8g} | {r['mean_shift_budget']:.8g} | {r['centered_variance_budget']:.8g} |\n"
s+='''
These values are conditional coarse-grid illustrations, NOT adopted trip-error thresholds. The grid-sensitivity example above shows why they cannot be promoted to universal real-data tolerances. Use the finest justified reference uncertainty for the actual estimand. Four fixed point experiments also measured actual propagation:

| Products / world | K perturbation | Annual-trip error | Exact trip SD | Menu-effect error (trips/year) | Exact menu-effect SD |
|---|---:|---:|---:|---:|---:|
'''
pert=json.loads((base/'parameter_perturbations.json').read_text())
for r in pert['rows']:
 if r['parameter']=='K' and abs(r['delta'])==.1:
  f=r['outcome_error'];e=r['exact_posterior_outcome_SD'];s+=f"| {r['products']} / {r['world']} | {r['delta']:+.2f} | {f[1]:+.6f} | {e[1]:.6f} | {f[5]:+.6f} | {e[5]:.6f} |\n"
s+='''
For a first-order shift in K, the permitted local bias is min_f[b*S_f/abs(J_fK)]; permitted independent centered variance is min_f[(v-b²)*S_f²/J_fK²]. At the first two-product point, the measured0.1 secants give0.0030548 cash units and about0.0002493 squared cash units respectively, intersecting annual trips and the menu effect. These are LOCAL secant calculations against the coarse reference, not globally certified tolerances: the first three-product point illustrates how a coarse nearly-point posterior can produce a meaningless tiny bound. The full per-history sensitivities and limits are in economic_summary.json and exact_* files.

Consumption+0.5 changed expected weekly quantity by0.4968–0.4999 units in the four tests, while annual trips changed between-1.6744 and+0.5914. Consumption errors clearly matter even when a K-only gate passes. A0.5-grid secant does not validate sub-grid consumption derivatives. The K0.25 checks also reveal nonmonotone counterfactual differences, so do not biselect an assumed monotone response to invent a global safe K error.

Inventory accounting explains the decomposition: Q_total = fulfilled consumption_total + final stock-initial stock. Holding desired consumption fixed, a menu's quantity effect is due to changed stock accumulation/unwinding and shortages; it is not automatically real expansion. A repackaging share therefore needs a declared horizon and a nondegenerate denominator. The current harness cannot provide uncertainty for an estimated elasticity or the final expansion share because that full pipeline is not implemented. Those criteria stay UNESTABLISHED, not silently passed.

### Extrapolation to larger baskets (not validation)

| Anchor | Ideal SD at44products | Ideal SD at96products |
|---|---:|---:|
'''
for j in (2,3):
 scale=u['by_products'][str(j)]['rmsSD'][1];s+=f"| {j}-product RMS SD | {scale*math.sqrt(j/44):.6f} | {scale*math.sqrt(j/96):.6f} |\n"
s+='''
These are independent-information extrapolations only. Correlation, shared trips, price expectations and unknown consumption/sigma can invalidate them. For example rho=0.1 gives information saturation instead of unlimited sqrt(J) precision. Large-basket simulations generated by the same neural policy cannot independently certify that policy. Exact exchangeable/lumpable large-basket special cases could add stronger nonzero-K policy evidence, but are not built here; isolated3-product marginals are not a valid oracle for a44-product environment with shared trips.

### Coverage thresholds for the actual designs

Under the nominal90 Bernoulli planning approximation, cluster design effect is1+(H-1)*rho and MCSE=sqrt[.09*(1+(H-1)*rho)/(W*H)]. Empirical cluster-MCSE must replace this planning approximation when results are available. The proposed one-sided95 criterion uses t_(.95,W-1), not an unlabelled multiplier2.

| Design | W / H per basket size | Assumed rho | MCSE | Undercoverage-screen cutoff .9-t*MCSE | Approx. adequacy observed cutoff .85+t*MCSE |
|---|---|---:|---:|---:|---:|
'''
crit={16:1.753050355692572,4:2.3533634348018233,8:1.8945786050900062}
for W,H,name in ((16,8,'Selection32total'),(4,8,'Early probe8total'),(8,64,'Legacy recovery16total')):
 for rho in (0,.1,1):
  se=math.sqrt(.09*(1+(H-1)*rho)/(W*H));s+=f"| {name} | {W}/{H} | {rho:g} | {se:.6f} | {.9-crit[W]*se:.6f} | {.85+crit[W]*se:.6f} |\n"
s+='''
An adequacy cutoff above1 means that small design cannot establish adequacy with that approximation. At all-success boundaries use the exact bound discussed above, not a zero-MCSE claim. Changing calibration-test confidence to90% makes adequacy easier to establish but permits more false certifications;99% is stricter and needs more worlds.5% is an explicitly chosen test-error budget. Additional independent worlds matter more than extra correlated histories. If the new final design repeats16x8per basket, use the selection row; no final sample count is silently assumed here because only the final seed is reserved in active code.

## Retrospective checkpoint comparison — opened after the initial protocol

The table uses the benchmark each checkpoint actually ran on. Step0/200 are32selection worlds x8histories. The latest probe at comparison cutoff was step'''+str(comp['latest_available_probe_step'])+''':8seen original156 worlds x4histories and4heldout156 worlds x8histories, separately per basket size. A probe is not a final gate evaluation. No final-calibration worlds were opened.

| Checkpoint / cohort | Products | Mean bias / exact RMS SD | Added K MSE | Coverage | Max absolute world K bias | Old combined gate | Corrected proposed precision component |
|---|---:|---:|---:|---:|---:|---|---|
'''
for entry in comp['comparisons']:
 for m in entry['metrics']:
  s+=f"| {entry['name']} | {m['products']} | {m['standardized_mean_bias']:.5f} | {100*m['added_MSE']:+.3f}% | {100*m['coverage90']:.3f}% | {m['max_absolute_world_bias']:.6f} | {'PASS' if m['old_K_point_gate'] else 'FAIL'} | {'PASS' if m['proposed_precision_gate'] else 'FAIL'} |\n"
s+='''
No row establishes a full proposed pass. In fact the registered TV tail condition can be disproved from the stored means alone: with K in[0,4], abs(E_N K-E_E K)<=4*TV. Thus the maximum per-world mean displacement divided by4 is a lower bound on at least one history's posterior TV. Every listed cohort has a bound exceeding0.05. The canary displacement2.302665 implies TV>=0.575666 for at least one history. This is posterior TV, not action TV, and needs neither a normal approximation nor a fine-SD denominator. Small overall signed bias therefore cannot hide the canary.

| Checkpoint / cohort | Products | Cluster MCSE | Computed coverage-screen cutoff | Computed adequacy point cutoff | Lower95 coverage bound |
|---|---:|---:|---:|---:|---:|
'''
for entry in comp['comparisons']:
 for m in entry['metrics']:
  s+=f"| {entry['name']} | {m['products']} | {m['cluster_MCSE']:.6f} | {m['coverage_screen_threshold']:.6f} | {m['coverage_adequacy_observed_cutoff']:.6f} | {m['coverage_lower95']:.6f} |\n"
s+='''
Coverage adequacy is not established for these rows; this is not a claim that a known exact decoder fails its mathematical calibration. A finite low-power test can be inconclusive even when the model is correct. Direct teacher posterior mass/TV provides the conditional check, while an independent larger final design is needed for a population calibration claim. Per-history TV/conditional interval mass and checkpoint-specific economic posterior errors are not stored in these aggregate reports, so only necessary-failure bounds are scored; missing quantities are not filled in as passes.

### Explicit outcome-flip / protocol audit

1. Raising10% to the initial CDF-only22.9762% would flip the precision component of the latest two-product seen-world result (12.580%) from FAIL to PASS. It would also flip the initial step200 seen-world two-product result (11.500%). This must be flagged; the family was chosen before this comparison, but prior conversation had already suggested25%, so this is not a pristine blind choice.
2. The independent proof correction uses total variation rather than a one-sided CDF distance for a normal scale change. Same eta and allocation, corrected precision bound10.88698%. Neither12.580% nor11.500% passes it. The original proposal_locked.json is preserved unchanged; proposal_corrected_tv.json records why and when. No criterion was changed to rescue a checkpoint.
3. Replacing85% observed coverage with .90-2*clusterMCSE (or the t-based screen) WOULD flip several previously failed coverage components to non-rejection, including the step200 selections. That is weak-test power, not evidence of adequate coverage; it is not accepted as a standalone gate. Adequacy/conditional-posterior protections remain necessary.
4. Previously absent mean-bias and per-world posterior checks can turn an apparent precision-only success into a failure. The latest heldout two-product row has negative added MSE yet a large mean displacement: the finite-benchmark cross term is substantial. Negative r is not literal extra data or proof of decoder fidelity.
5. No complete old FAIL becomes a proposed full PASS in the evaluated rows. No final evidence has been consulted. No proposed acceptance value is adopted. A definitive future test needs owner-approved decision budget, resolved inference grid/prior and fixed untouched-world counts before opening results.

## Recommendation for approval

Approve the scientific decision budget first, not a convenient MSE percentage. The worked proposal uses eta0.05 with equal location/precision allocation; its local-normal equivalents are bias0.062676 exact SD and added MSE10.88698%, with a direct posterior tail check and native-economic checks. Half/quarter-tail alternatives are stricter; a two-tail budget permits22.9762%. Current data do NOT independently establish25% as acceptable. Keep the active gate unchanged until approval. Even after approval, this conditional2–3-product pilot must not be advertised as validation of sigma, continuous consumption, the full Phase6 decomposition or44–96-product inference.

## Reproduction and time box

CPU scripts: derive_phase4_acceptance.py; summarize_phase4_exact_uncertainty.py; measure_phase4_parameter_propagation.py; refine_phase4_exact_scale.py (--step0.1 and0.05); score_phase4_acceptance_proposal.py. Evidence: results/p4/acceptance_derivation. Exact economic sweep16worlds took511.65s with peak1278.5MB; grid0.1 refinement97.81s/667.5MB; grid0.05 refinement213.72s/668.5MB. Original uncompressed references are preserved. This is a proposal report, not a training, selection, claims-register or final-calibration change.
'''
# Preserve all prior discussion before replacing only the evidence placeholders.
p.write_text(s,encoding='utf-8',newline='\n')
