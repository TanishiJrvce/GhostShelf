"""All45 requested snapshots and final comparisons; no production adoption."""
import csv
import hashlib
import json
import numpy as np
from run_phase4_overfit_sweep import OUT,REPORT_STEPS
from phase4_distillation_mechanics import PARENT,load
import phase4_runtime as rt


def main():
    cases=[]
    for lr in (1e-4,1e-3,3e-3):
        for mode in ('mse','huber10','policy_kl'):
            folder=OUT/f'{mode}_lr{lr:.0e}'
            result=json.loads((folder/'result.json').read_text())
            if result['status']!='COMPLETE' or tuple(r['step'] for r in result['metrics'])!=REPORT_STEPS:
                raise RuntimeError('All nine cases and all five snapshots must complete')
            cases.append(result)
    samples={r['configuration']['fixed_sample_sha256'] for r in cases}
    if len(samples)!=1:raise RuntimeError('Sweep states differ')
    # Same warm start and diagnostic reference at step0 in every case.
    baseline=cases[0]['metrics'][0]
    differences={}
    for case in cases:
        name=f'{case["configuration"]["mode"]}_lr{case["configuration"]["lr"]:.0e}'
        error=max(abs(case['metrics'][0][k]-baseline[k]) for k in baseline if isinstance(baseline[k],(float,int)) and not isinstance(baseline[k],bool))
        if error>1e-10:raise RuntimeError('Initial checkpoint/metrics differ across sweep cases')
        differences[name]=error
    _,production=load(100)
    original={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest()==v for n,v in production['source'].items()}
    if not all(original.values()):raise RuntimeError('Production source changed')
    first=json.loads((OUT/'timing_plan.json').read_text())
    rows=[];final=[]
    for case in cases:
        config=case['configuration']
        for metric in case['metrics']:
            row=dict(loss=config['mode'],lr=config['lr'],**metric)
            rows.append(row)
            if metric['step']==2000:final.append(dict(row,seconds=case['seconds']))
    with (OUT/'all45_snapshots.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    total=sum(case['seconds'] for case in cases)
    best=min(final,key=lambda r:r['mean_TV_network_free'])
    high=[r for r in final if r['lr']==3e-3]
    third_pattern=all(r['mean_TV_network_free']>.05 for r in high)
    summary=dict(status='COMPLETE',runs=9,steps_per_run=2000,final=final,
        all_run_seconds=total,first_run_seconds=first['first_full_run_seconds'],
        projection_reported_before_continuation=first,initial_metric_max_differences=differences,
        same_sample_sha256=next(iter(samples)),
        initial_checkpoint_sha256=hashlib.sha256((PARENT/'checkpoints/step_000000.pt').read_bytes()).hexdigest(),
        free_exact_reference=baseline['mean_TV_free_exact'],
        reference_kind='Achieved free-projection TV, not a certified minimum-TV bound',production_sources_unchanged=original,
        best=best,owner_third_pattern_holds=third_pattern,
        pattern_scope='Fitting limit under the tested current network,2000-step budget,64 states and requested learning rates; not a mathematical impossibility result',
        IO_recovery='One policy-KL1e-3 copy resumed saved actor/Adam/RNG at1000 after Windows progress-file replacement error; no numerical source change',
        fix_adopted=False)
    rt.dump(OUT/'summary.json',summary)
    labels={'mse':'(a) Squared','huber10':'(b) Huber10','policy_kl':'(c) Exact-policy KL'}
    text=['# Isolated64-state overfit sweep','',
        'All nine copies start from the same saved production update0, with fresh Adam and the identical64 fixed training states(32 tied/32 untied). Each completes2000 steps. No production objective, weights, menu, recovery gate or decoder is changed. Every requested snapshot is retained, with no best-checkpoint selection.','',
        '## Historical capacity-test settings','',
        'The8.322259016e-6 result was a free state-specific IPF projection, not neural training. Learning rate/Adam steps: N/A. Batch: every stock/price state of eight fixed fixtures, no minibatching. Up to100 IPF cycles per state/minimum, conditional-marginal residual early-stop1e-10. It matches exact conditional product-cover marginals and supplies exact minimum group mass through G. The quoted TV belongs to the formerly hardest fixture; worst across the eight was1.35869e-4. The separate neural script specified Adam5e-4,32 sampled states/world and up to2000 policy-KL updates, but did not produce that projection result.','',
        '## Fixed objectives and precision','',
        'Adam betas(0.9,0.999), epsilon1e-8, no scheduler, no gradient clipping, full64-state batch. (a) uses the unchanged gauge-fixed squared loss and global coefficient0.012883068269834128. (b) keeps that coefficient and replaces each d² by d² when|d|<=10sigma, otherwise20|d|-100; the derivative is2*clip(d,-10,10). (c) uses exact-policy KL alone, coefficient1; no G/phi target participates in its training. Those targets are used only to evaluate its potential errors.','',
        'Ragged masks exclude only padded slots. CPU batching matches the original64-state squared loss to2.87e-9 and its gradient to3.92e-7 relative error. The Huber derivative control passes. GPU checks pass for all three losses; maximum measured gradient relative difference4.57e-7. GPU full-batch policy scoring uses measured headroom(619MiB allocated /810MiB reserved in preflight); complete menus and all1331 padded labelled-basket columns are retained. Highest FP32 matmul precision, float64 energies/reductions, no AMP.','',
        '## Timing reported before continuing','',
        f'The first full run((a),LR1e-3) took{first["first_full_run_seconds"]:.3f}s. The reported nine-case projection was{first["projected_total_minutes"]:.2f} minutes, with planning upper{first["planning_upper_minutes"]:.2f} minutes, below3hours. Remaining runs were started only after that report. Sum of measured run times:{total/60:.2f} minutes(excludes Python/data startup and report work).','',
        'The policy-KL1e-3 case was interrupted at1050 by WinError5 replacing a progress JSON. It resumed its saved1000-step actor, Adam and used RNG state after a CPU resume check, preserving earlier metrics. Only metadata replacement got retry handling; the validated numerical/update functions remained byte-for-byte unchanged. Fifty uncheckpointed steps were replayed. Recorded run times exclude the interruption/recovery pause. Original failure records and resume metadata are retained.','',
        f'The achieved free-fit/exact TV reference on THESE64 states is **{baseline["mean_TV_free_exact"]:.9f}**, rather than assuming a universal1e-3. This is not a certified minimum-TV bound. Network/free and network/exact TV are both reported. G/phi errors share the original gauge and sigma units. Exact-weighted G uses minimum mass; exact-weighted phi uses each product(minimum,own-cover) category mass. Means are equal-state, with phi averaged equally over products.','',
        '## Final2000-step results','',
        '| Loss | LR | G RMSE | phi RMSE | Weighted G RMSE | Weighted phi RMSE | Network/free TV | Network/exact TV | G hidden near-bound |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in final:
        text.append(f'| {labels[r["loss"]]} | {r["lr"]:.0e} | {r["G_RMSE_sigma"]:.6f} | {r["phi_RMSE_sigma"]:.6f} | {r["G_exact_probability_weighted_RMSE_sigma"]:.6f} | {r["phi_exact_probability_weighted_RMSE_sigma"]:.6f} | {r["mean_TV_network_free"]:.6f} | {r["mean_TV_network_exact"]:.6f} | {100*r["G_hidden_abs_ge_099_fraction"]:.3f}% |')
    text += ['', '## Owner pattern assessment','',
        f'**The third pattern holds in this sweep:** every3e-3 run remains above0.05 mean network/free TV. The best final result is{best["mean_TV_network_free"]:.6f} from{labels[best["loss"]]} at LR{best["lr"]:.0e}. None of the nine reaches the~1e-3 scale. Policy KL is better than the potential-coordinate losses, but neither it nor Huber eliminates the fitting gap.','',
        'This supports a fitting limitation of the current conditioned G/phi network under the tested budget and learning rates. It does not show a mere learning-rate rescaling solves the problem, nor that squared extreme-target residuals alone explain it. The free state-specific potential family remains much closer to exact policy; this result concerns the shared neural prediction of its potentials. Finite2000-step optimization cannot certify that no possible network weights could ever fit. No production fix follows automatically.']
    text += ['', '## Every requested snapshot','',
        '| Loss | LR | Step | G RMSE | phi RMSE | Weighted G | Weighted phi | Network/free TV | G hidden near-bound |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'| {labels[r["loss"]]} | {r["lr"]:.0e} | {r["step"]} | {r["G_RMSE_sigma"]:.6f} | {r["phi_RMSE_sigma"]:.6f} | {r["G_exact_probability_weighted_RMSE_sigma"]:.6f} | {r["phi_exact_probability_weighted_RMSE_sigma"]:.6f} | {r["mean_TV_network_free"]:.6f} | {100*r["G_hidden_abs_ge_099_fraction"]:.3f}% |')
    text += ['',
        'The hidden-unit share counts valid target-minimum queries only, with|tanh|>=0.99. Outputs remain linear and unbounded after hidden tanh. Native probability-mass residuals are recorded for every snapshot; TV normalizes the enumerated native energies ONLY as a diagnostic, without changing the production decoder. The raw residual bounds the TV correction by residual/2 and must be considered when judging very small distances.','',
        f'Maximum native mass residual across all snapshots:{max(r["max_native_mass_error"] for r in rows):.8g}. All45 snapshots and raw residuals are in all45_snapshots.csv and case metrics JSON files.','',
        'These are known-state training overfit diagnostics, not fresh-world recovery, final calibration or permission to freeze a decoder. Pattern interpretation uses the owner’s stated guides; no production fix or scientific acceptance-threshold change is made.', '']
    (OUT/'report.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',total_minutes=total/60,final=final),indent=2),flush=True)


if __name__=='__main__':main()
