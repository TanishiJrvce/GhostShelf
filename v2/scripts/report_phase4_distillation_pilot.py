"""Summarize saved final-update results only; no model execution or training."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/p4/projection_distillation'


def main():
    result = json.loads((OUT / 'pilot_evaluation.json').read_text())
    if result['step'] != 100 or not result['designated_result']:
        raise RuntimeError('Report must use the designated final update100')
    manifest = json.loads((OUT / 'pilot_train_manifest.json').read_text())
    if manifest['status'] != 'COMPLETE' or manifest['step'] != 100:
        raise RuntimeError('Pilot has not completed')
    expected = {r['seed'] for r in result['worlds']} | {result['canary']['seed']} | {r['seed'] for r in result['two_product_no_regression']['worlds']}
    saved = {int(p.stem) for p in (OUT / 'recovery/step_000100').glob('*.json')}
    if saved != expected or len(saved) != 13:
        raise RuntimeError('Incomplete durable per-world recovery results')
    # Reconcile the last-update counters only after all durable results and
    # the authoritative completion manifest are verified. No metric changes.
    progress = json.loads((OUT / 'pilot_progress.json').read_text())
    progress.update(status='COMPLETE', completion_record='pilot_train_manifest.json')
    (OUT / 'pilot_progress.json').write_text(json.dumps(progress, indent=2, allow_nan=False)+'\n')
    (OUT / 'evaluation_progress.json').write_text(json.dumps(dict(status='COMPLETE', step=100,
        completed_worlds=13, worlds=13, completion_record='pilot_evaluation.json'), indent=2)+'\n')
    baseline = result['baseline_network400']
    d = result['K_RMS_displacement']
    two = result['two_product_no_regression']
    canary = result['canary']
    baseline_rows = {}
    for seed in (r['seed'] for r in result['worlds']):
        path = ROOT / f'results/p4/free_projection_recovery400/worlds/{seed}_runout_phi.json'
        baseline_rows[seed] = json.loads(path.read_text())['network400_signed_displacement']
    observed = {}
    for name, rows in [('three_product_eight_world_probe', result['worlds']),
                       ('two_product_four_world_probe', two['worlds'])]:
        em = float(np.mean([r['exact_mse'][1] for r in rows]))
        nm = float(np.mean([r['neural_mse'][1] for r in rows]))
        observed[name] = dict(exact_K_RMSE=em**.5, neural_K_RMSE=nm**.5,
                              absolute_added_K_MSE=nm-em,
                              fractional_added_K_MSE=(nm-em)/em,
                              K_coverage90=float(np.mean([r['neural_coverage90'][1] for r in rows])),
                              exact_K_coverage90=float(np.mean([r['exact_coverage90'][1] for r in rows])))
    summary = dict(step=100, status='STOPPED_AFTER_FIXED_PILOT_NO_SELECTION_OR_EXTENSION',
                   three_product_displacement=d, baseline_displacement=baseline,
                   relative_displacement_reduction=1-d/baseline,
                   two_product_displacement=two['mean_world_K_RMS_displacement'],
                   two_product_baseline=two['step400_baseline'],
                   two_product_no_regression_passed=not two['failed'],
                   canary_mean_exact_K=float(np.mean(canary['per_history_exact_K'])),
                   canary_mean_neural_K=float(np.mean(canary['per_history_neural_K'])),
                   literal_zero_canary_flag=result['canary_any_estimate_exactly_zero_failure'],
                   mean_signed_three_product_bias=result['mean_signed_K_displacement'],
                   baseline_mean_signed_three_product_bias=float(np.mean(list(baseline_rows.values()))),
                   observed_probe_metrics=observed,
                   training_or_objective_changed_after_evaluation=False)
    (OUT / 'pilot_result_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    text = [
        '# Distillation pilot — final update100', '',
        'Update100 was fixed before evaluation. No intermediate pilot checkpoint was evaluated on the eight held-out worlds or canary, and none was selected using them. These worlds are held out from distillation; the original network had historical exposure to the eight original156 worlds. They are not untouched final-calibration worlds.', '',
        f'Three-product pooled K RMS displacement: **{d:.6f}**, versus original400 **{baseline:.6f}** ({100*(1-d/baseline):.2f}% reduction). This is above0.50: the locked rule requires stopping and diagnosing; no32-world selection or extension ran. The0.25–0.50 extension condition is not met. No training objective, hyperparameter or threshold was changed after seeing the result.', '',
        f'Two-product mean-world K RMS displacement: **{two["mean_world_K_RMS_displacement"]:.6f}**, versus **{two["step400_baseline"]:.6f}** ({100*two["fractional_change"]:+.2f}%). It passes the owner no-regression ceiling0.56. This statistic matches the same four historical probe worlds, eight histories each; it is distinct from the pooled RMS used for the eight-world three-product primary metric.', '',
        f'Canary1740946: exact meanK **{summary["canary_mean_exact_K"]:.9f}**; neural meanK **{summary["canary_mean_neural_K"]:.9g}**; signed displacement **{canary["signed_neural_minus_exact"][1]:+.9f}**. No individual estimate is literally zero, so the specified literal-zero flag is false. Nevertheless the estimates remain extremely close to zero and fail to reproduce exact inference; a nonzero floating-point tail is not evidence of recovery. No new near-zero cutoff was added.', '',
        '## Per-world three-product signed K displacement', '',
        '| World | Original400 | Final100 | Final RMS displacement |',
        '|---|---:|---:|---:|']
    for r in sorted(result['worlds'], key=lambda r:r['signed_neural_minus_exact'][1]):
        text.append(f'| {r["seed"]} | {baseline_rows[r["seed"]]:+.6f} | {r["signed_neural_minus_exact"][1]:+.6f} | {r["rms_displacement"][1]:.6f} |')
    text += ['', f'Mean signed displacement: **{result["mean_signed_K_displacement"]:+.6f}**, versus original400 **{summary["baseline_mean_signed_three_product_bias"]:+.6f}**. The mean upward shift increased; the worst world1551931 is almost unchanged.', '',
             '## Gauge-fixed supervised errors in sigma units', '',
             '| Split | Current-stock ties | Accepted / attempted | G RMSE | phi RMSE |',
             '|---|---|---:|---:|---:|']
    for split in ('training','heldout'):
        for stratum in ('tied','untied'):
            s=result['potential_errors'][split][stratum]
            text.append(f'| {split} | {stratum} | {s["accepted"]}/{s["attempted"]} | {s["G_RMSE_sigma"]:.4f} | {s["phi_RMSE_sigma"]:.4f} |')
    text += ['',
        'The same fixed diagnostic sampling protocol and gauge are used for training and held-out worlds. Rejected fits are counted, not replaced. Errors average state MSE within each world and weight represented worlds equally. These balanced reporting strata never changed training weights: one global supervised coefficient0.012883068269834128 and the same state coefficient apply to tied/untied training states.', '',
        'Training-world errors remain large, as do held-out errors. This supports a remaining fitting/optimization problem rather than explaining the result solely as failed generalization. Held-out errors are also larger. Phi errors are higher at ties in both splits, but G errors remain substantial in untied states too: the residual is not confined to ties. These final errors alone cannot identify which optimization/input adjustment would solve it; no additional experiment or architecture change has been made.', '',
        '## Recovery diagnostics on the evaluated probe sets', '',
        '| Probe | Exact K RMSE | Neural K RMSE | Added MSE | Absolute added MSE | Neural coverage90 | Exact coverage90 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in observed.items():
        text.append(f'| {name} | {r["exact_K_RMSE"]:.6f} | {r["neural_K_RMSE"]:.6f} | {100*r["fractional_added_K_MSE"]:+.2f}% | {r["absolute_added_K_MSE"]:+.6f} | {100*r["K_coverage90"]:.3f}% | {100*r["exact_K_coverage90"]:.3f}% |')
    text += ['',
        'These are the designated pilot probe cohorts, not a new32-world selection or untouched final calibration. A lower truth-MSE on a small probe does not erase displacement from exact inference. No neural decoder is frozen or declared accepted.', '',
        'All101 pilot checkpoints(update0 through100), optimizer and RNG states remain local. Exact/neural joint likelihood curves and complete per-history recovery results are retained under recovery/step_000100. pilot_train_manifest.json is the authoritative completion record. The report writer verified all13 durable world results before synchronizing the last-update progress label to COMPLETE and the evaluation counter to13/13. The former counter was only written during the first eight worlds. No evaluation metric was changed.', '',
        'Sources: pilot_evaluation.json; potential_errors_step_000100.json; pilot_train_manifest.json; checkpoint and per-world recovery files. Code/text-report GitHub backup excludes local binary artifacts.', '']
    (OUT / 'pilot_result_report.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(summary, indent=2),flush=True)


if __name__ == '__main__':
    main()
