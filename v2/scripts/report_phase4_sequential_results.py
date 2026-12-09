"""Summarize the completed, immutable-candidate evaluations without retraining."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
P4=ROOT/'results/p4'
RECOVERY=P4/'sequential_calibration_matched_cuda_resume_1000'
V1=P4/'sequential_v1/full'


def main():
    recovery=json.loads((RECOVERY/'full_summary.json').read_text())
    manifests=[json.loads((p/'manifest.json').read_text()) for p in (RECOVERY/'full',V1)]
    if any(m['status']!='COMPLETE' for m in manifests):
        raise RuntimeError('Both evaluations must finish before reporting results.')
    digest=hashlib.sha256((RECOVERY/'candidate.pt').read_bytes()).hexdigest()
    if digest!=manifests[1]['candidate_sha256'] or digest!=manifests[0]['fingerprints']['candidate.pt']:
        raise RuntimeError('Evaluations used different candidates.')
    result=dict(status='EVALUATIONS_COMPLETE',candidate_sha256=digest,decoder_frozen=False,
                new_training_started=False,recovery_worlds=16,recovery_histories=1024,independent_worlds=32,by_products={})
    for j in (2,3):
        rows=[json.loads((V1/f'world_{j}_{i}.json').read_text()) for i in range(16)]
        group=recovery['by_products'][str(j)];exact=group['frontier'][0];neural=group['frontier'][-1]
        result['by_products'][str(j)]=dict(
            independent_mean_action_tv=statistics.mean(r['mean_action_tv'] for r in rows),
            annual_trip_bias=statistics.mean(r['annual_trip_error'] for r in rows),
            annual_trip_mean_absolute_error=statistics.mean(abs(r['annual_trip_error']) for r in rows),
            annual_trip_worst_absolute_error=max(abs(r['annual_trip_error']) for r in rows),
            max_menu_cost_error=max(r['max_menu_cost_error'] for r in rows),
            max_normalization_error=max(r['max_normalization_error'] for r in rows),
            exact_trip_cost_rmse=exact['exact_rmse'][1],
            neural_trip_cost_rmse=math.sqrt(exact['exact_rmse'][1]**2+neural['additional_mse'][1]),
            added_trip_cost_mse_fraction=neural['fractional_mse_increase'][1],
            exact_trip_cost_coverage90=exact['coverage90'][1],
            neural_trip_cost_coverage90=neural['coverage90'][1],
            provisional_recovery_budget_met=neural['conditional_cost_budget_met'])
    (P4/'sequential_evaluation_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    text=['# Sequential decoder: completed evaluation', '',
          'Training completed 4000 steps after resuming checkpoint 1000, without another CUDA error. '
          'Both evaluations use the same saved neural actor, without joint planner refinement. No new training was started.', '',
          '## Independent probability and sequence checks', '',
          'All 32 new worlds completed (16 per basket size). Sequence errors compare deterministic 52-week '
          'distributions, initialized identically and uniformly over stock/price states.', '',
          '| Products | Mean action TV | Mean absolute annual trip error | Worst annual trip error |',
          '|---|---:|---:|---:|']
    for j,g in result['by_products'].items():
        text.append(f'| {j} | {g["independent_mean_action_tv"]:.5f} | {g["annual_trip_mean_absolute_error"]:.3f} | {g["annual_trip_worst_absolute_error"]:.3f} |')
    text+=['', '## Conditional parameter recovery', '',
           'All 16 worlds and 1024 histories completed. Starting inventory is integrated out. '
           'Product-1 consumption and shared trip cost are inferred on a coarse discrete grid; other parameters are known. '
           'This is a conditional pilot, not full encoder V2.', '',
           '| Products | Exact K RMSE | Neural K RMSE | Added K MSE | Exact coverage | Neural coverage | Budget met |',
           '|---|---:|---:|---:|---:|---:|---|']
    for j,g in result['by_products'].items():
        text.append(f'| {j} | {g["exact_trip_cost_rmse"]:.4f} | {g["neural_trip_cost_rmse"]:.4f} | '
                    f'{g["added_trip_cost_mse_fraction"]:.1%} | {g["exact_trip_cost_coverage90"]:.1%} | '
                    f'{g["neural_trip_cost_coverage90"]:.1%} | {g["provisional_recovery_budget_met"]} |')
    text+=['', 'The existing provisional budget allows at most 10% additional estimation MSE and requires at least '
           '85% coverage for nominal 90% intervals. TV is diagnostic; it is not converted to a classification accuracy. '
           'Completion of execution does not establish a passing Phase 4 freeze.', '',
           'Detailed recovery uncertainty and counterfactual diagnostics: '
           '`results/p4/sequential_calibration_matched_cuda_resume_1000/full_summary.json`. '
           'Individual sequence results: `results/p4/sequential_v1/full`.', '', f'Candidate SHA-256: `{digest}`.']
    (ROOT/'docs/phase4_sequential_evaluation_results.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
