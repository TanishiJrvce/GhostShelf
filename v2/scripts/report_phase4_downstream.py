"""Paired downstream risks and explicit provisional scientific-error budgets."""
import argparse
import hashlib
from pathlib import Path
import json
import phase4_runtime as rt
import numpy as np

OUT = rt.OUT/'downstream_calibration'


def interval(values, rng):
    values = np.asarray(values)
    draws = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return np.quantile(draws, [.05, .95]).tolist()


def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='full')
    ap.add_argument('--directory'); ap.add_argument('--document',default='phase4_downstream_accuracy.md');args = ap.parse_args()
    if args.directory: OUT=Path(args.directory)
    folder = OUT/args.stage; manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['status'] != 'COMPLETE': raise RuntimeError('Do not report a running or failed calibration as complete.')
    rng = np.random.default_rng(1030901); summary = {}
    for j in (2, 3):
        rows = [json.loads((folder/f'world_{j}_{i}.json').read_text()) for i in range(manifest['worlds']//2)]
        posterior = [np.load(folder/f'posterior_{j}_{i}.npz') for i in range(len(rows))]
        levels = []
        for k, fraction in enumerate((0., .25, .5, .75, 1.)):
            mean = np.stack([p['level_mean'][k] for p in posterior]); exact = np.stack([p['exact_mean'] for p in posterior])
            truth = np.stack([p['truth'] for p in posterior])[:, None]
            mse_world = ((mean-truth)**2).mean(1); exact_mse_world = ((exact-truth)**2).mean(1)
            coverage_world = np.stack([p['level_coverage'][k].mean(0) for p in posterior])
            exact_coverage_world = np.stack([p['exact_coverage'].mean(0) for p in posterior])
            shift = np.sqrt(((mean-exact)**2).mean((0,1))); delta_mse = (mse_world-exact_mse_world).mean(0)
            exact_mse = exact_mse_world.mean(0); relative = []
            for a,b in zip(delta_mse, exact_mse): relative.append(float(a/b) if b > 1e-12 else None)
            coverage_loss = (exact_coverage_world-coverage_world).mean(0)
            levels.append(dict(neural_fraction=fraction, mean_policy_tv=float(np.mean([r['mean_policy_tv'] for r in rows]))*fraction,
                exact_rmse=np.sqrt(exact_mse).tolist(), approximation_rms_shift=shift.tolist(),
                additional_mse=delta_mse.tolist(), fractional_mse_increase=relative,
                coverage90=coverage_world.mean(0).tolist(), coverage_loss=coverage_loss.tolist(),
                coverage_loss_world_bootstrap90=[interval((exact_coverage_world-coverage_world)[:,a], rng) for a in range(2)],
                usage_grid_resolution_limited=bool(exact_mse[0] < 1e-12),
                conditional_cost_budget_met=bool(relative[1] is not None and relative[1] <= .10 and coverage_world[:,1].mean() >= .85)))
        cf = {}
        for label in ('repackaging','expansion_fixture'):
            errors = np.array([np.array(r['neural_'+label])-r['exact_'+label] for r in rows])
            cf[label] = dict(mean_signed_error=errors.mean(0).tolist(), rms_error=np.sqrt((errors**2).mean(0)).tolist(),
                p90_absolute_error=np.quantile(abs(errors), .9, axis=0).tolist())
        summary[str(j)] = dict(worlds=len(rows), histories_per_world=int(posterior[0]['exact_mean'].shape[0]),
            frontier=levels, counterfactual_known_parameter_errors=cf,
            baseline_annual_trip_bias=float(np.mean([(r['neural_outcomes'][0][1]-r['exact_outcomes'][0][1])*52 for r in rows])),
            baseline_annual_trip_abs_error_p90=float(np.quantile([abs(r['neural_outcomes'][0][1]-r['exact_outcomes'][0][1])*52 for r in rows], .9)),
            zero_expansion_fixtures=sum(r['expansion_desired_units_change'] == 0 for r in rows))
    real = json.loads((OUT/'real_resolution_full.json').read_text())
    requirements = dict(status='PROVISIONAL_DOWNSTREAM_REQUIREMENTS', old_tv_thresholds_reclassified='Diagnostic targets; no empirical proof that 0.03/0.10 are necessary or sufficient.',
        error_budget=dict(max_additional_parameter_mse_fraction=.10, nominal_interval_coverage=.90, max_coverage_shortfall_from_nominal=.05),
        justification='Explicit practical budgets: at most 10% extra mean squared parameter error compared with exact inference, and nominal 90% intervals covering at least 85% of truths. Do not require matching conservative overcoverage caused by a discrete grid. These budgets are chosen provisional scientific precision requirements, not universal constants inferred from bootstrap noise.',
        uncertainty='Validate on new independent worlds. World-cluster bootstrap quantifies variation across settings; 16 worlds remain a pilot, not a precise coverage certification.',
        required_before_full_freeze=['Full joint encoder V2 with unknown costs, sigma and consumption, continuous parameter/prior sensitivity, and starting-stock uncertainty.',
            'Inferred-parameter decomposition and counterfactual uncertainty; the current experiment compares policies at known parameters.',
            'Complete-menu and basket-domain validation; no inference for larger baskets justified by these fixtures.'],
        economic_requirement='Apply the same added-MSE and nominal-coverage budgets to the inferred expansion/repackaging and counterfactual quantities; known-parameter comparisons alone cannot certify that requirement.',
        no_global_tv_cutoff_inferred=True, final_decoder_frozen=False)
    rt.dump(OUT/'accuracy_requirements.json', requirements)
    rt.dump(OUT/'source_inventory.json', {str(p.relative_to(rt.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(rt.ROOT.glob('scripts/phase4_*.py')) | set(rt.ROOT.glob('scripts/*phase4*downstream.py')) | {rt.ROOT/'scripts/measure_phase4_data_resolution.py'})})
    rt.dump(OUT/f'{args.stage}_summary.json', dict(status='MEASURED', parameters=['product_1_usage','shared_trip_cost'],
        outcomes=['units_per_week','trips_per_week','average_total_stock','shortage_units_per_week'],
        by_products=summary, real_resolution=real['summary'], requirements=requirements))
    text = ['# Downstream decoder accuracy calibration', '',
        'The 0.03 mean-TV and 0.10 world-p95 targets were implementation choices. These experiments measure their scientific implications; historical gates and checkpoints remain unchanged.', '',
        '## Design and limits', '',
        f'The {args.stage} run includes {manifest["worlds"]} new diagnostic worlds, with equal numbers of two- and three-product baskets. Each history contains 156 periods. Prices and physical quantities are observed; starting stock is hidden and integrated out. The true starting-stock prior is matched, and equivalent pack compositions are marginalized.', '',
        'Inference jointly estimates product-1 consumption and shared trip cost on a fixed grid, with a matched discrete prior. Other product consumptions, costs, noise and menus are known. Consumption spacing is 0.5 units; trip-cost spacing is 0.5 monetary units. Easy recovery on this grid cannot establish continuous-consumption or full-encoder V2 performance.', '',
        'Five diagnostic policies interpolate exact and neural probabilities across the entire candidate parameter grid, with neural fractions 0, 0.25, 0.5, 0.75 and 1. These are oracle-assisted sensitivity interventions, not deployed policies. Each uses identical data and priors. Approximation can affect inference through likelihood errors at neighboring parameters even when TV at the truth is zero.', '',
        '## Measured recovery', '',
        '| Products | Mean action TV | Exact trip-cost RMSE | Neural trip-cost RMSE | Exact 90% coverage | Neural 90% coverage |',
        '|---|---:|---:|---:|---:|---:|']
    for j, group in summary.items():
        e=group['frontier'][0]; n=group['frontier'][-1]
        neural_rmse=np.sqrt(e['exact_rmse'][1]**2+n['additional_mse'][1])
        text.append(f'| {j} | {n["mean_policy_tv"]:.5f} | {e["exact_rmse"][1]:.5f} | {neural_rmse:.5f} | {e["coverage90"][1]:.1%} | {n["coverage90"][1]:.1%} |')
    text += ['', 'The accompanying JSON includes world-cluster bootstrap intervals, all five sensitivity levels, signed bias, consumption results and known-parameter counterfactual errors. Replicate histories within one world do not count as independent worlds for uncertainty.', '',
        'At known parameters, the 90th percentile of absolute annual trip-rate error is '+
        f'{summary["2"]["baseline_annual_trip_abs_error_p90"]:.2f} trips for two products and {summary["3"]["baseline_annual_trip_abs_error_p90"]:.2f} for three. '+
        f'Repackaging trip-effect RMSE is {summary["2"]["counterfactual_known_parameter_errors"]["repackaging"]["rms_error"][1]*52:.2f} / {summary["3"]["counterfactual_known_parameter_errors"]["repackaging"]["rms_error"][1]*52:.2f} trips per year. These are policy-only errors with parameters known, not full inferred-economic uncertainty.', '',
        '## Real purchase-history resolution', '',
        'A deterministic sample of 500 buyer-year spans per market measures within-span weekly any-purchase activity. Calendar-year spans need at least 26 weeks to support both 4- and 13-week circular-block probes. Missing activity within the first/last purchase is treated descriptively as no recorded purchase; attrition and changing menus remain limitations.', '']
    for market,g in real['summary'].items():
        text.append(f'- {market}: across-buyer 90th percentile of within-history bootstrap 90th-percentile event-probability changes is {g["block4_across_buyers_p90_of_bootstrap_p90"]:.4f} with 4-week blocks and {g["block13_across_buyers_p90_of_bootstrap_p90"]:.4f} with 13-week blocks.')
    text += ['', 'This is uncertainty in a binary observed activity statistic, not full-basket conditional action TV, an irreducible model-error floor, or evidence that the neural decoder is accurate enough.', '',
        '## Accuracy requirement', '',
        'Use downstream performance as the primary requirement: at most 10% added parameter-estimation MSE relative to exact inference, and nominal 90% intervals covering at least 85% of truths (at most five percentage points below nominal). Do not demand that a neural method reproduce conservative overcoverage from coarse exact intervals. Apply the same budgets to derived economic quantities when the full inference pipeline is available. These are explicit provisional practical precision budgets, not universal constants or numbers learned from real-data percentiles. Report both budgets and sensitivity; validate on new independent worlds.', '',
        'Keep action TV as a diagnostic rather than treating 0.03 as a necessary or sufficient scientific condition. No universal replacement TV threshold is justified by this pilot. No scalable decoder was frozen, and no full Phase 5/6 result is claimed.', '',
        'Counterfactual comparisons here hold parameters known, flatten menus and then increase desired usage within the declared training domain. They measure policy propagation errors, not fitted price elasticity. Expected outcomes are integrated deterministically, excluding Monte Carlo noise. Per-row normalization error and its measured finite-horizon mass drift are retained with a horizon-dependent numerical bound; the saved neural weights are unchanged.', '',
        f'Compute: {manifest["seconds"]:.1f} seconds, CPU peak {manifest["peak_cpu_mb"]:.1f} MB; GPU tensor peak {manifest.get("peak_gpu_mb",0):.1f} MB. Full filter versus quantity-compatible filter control difference: {manifest["filter_control_max_difference"]:.3g}.', '',
        'Scripts: `calibrate_phase4_downstream.py`, `measure_phase4_data_resolution.py`, `report_phase4_downstream.py`. Detailed evidence: `results/p4/downstream_calibration`.']
    (rt.ROOT/'docs'/args.document).write_text('\n'.join(text)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__': main()
