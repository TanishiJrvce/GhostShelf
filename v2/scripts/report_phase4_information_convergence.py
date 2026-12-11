"""Rebuild A/B/C reports and the pre-remaining-runs timing estimate."""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
import phase4_runtime as rt

OUT=rt.OUT/'projection_distillation/convergence_information'
VARIANTS=('B2b','Bhead4','A1','A2','A3','A4')


def read(path):return json.loads(path.read_text())


def projection():
    first=read(OUT/'B2b/result.json');pre=read(OUT/'gpu_preflight.json')
    if first['status']!='COMPLETE':raise RuntimeError('First full run must complete before projecting the remaining runs')
    base=next(r for r in pre['rows'] if r['variant']=='B2b')
    # First preflight update includes cold optimizer/kernel setup; the second
    # is the measured hot reference. Actual run includes best/checkpoint work.
    calibration=first['median_update_seconds']/base['timed_GPU_updates'][-1]
    overhead=max(0.,first['seconds']-10000*first['median_update_seconds'])
    rows=[]
    for variant in VARIANTS[1:]:
        row=next(r for r in pre['rows'] if r['variant']==variant)
        seconds=max(row['timed_GPU_updates'])*calibration*10000+overhead
        rows.append(dict(variant=variant,projected_seconds=seconds,preflight_max_update_seconds=row['max_update_seconds']))
    result=dict(status='ESTIMATE_REPORTED_BEFORE_REMAINING_RUNS',first_run_seconds=first['seconds'],
        first_median_update_seconds=first['median_update_seconds'],first_max_update_seconds=first['max_update_seconds'],
        first_final_TV=first['final_TV'],first_best_TV=first['best_TV'],first_best_step=first['best_step'],
        rows=rows,remaining_seconds=sum(r['projected_seconds'] for r in rows),
        total_training_seconds=first['seconds']+sum(r['projected_seconds'] for r in rows),
        estimator='Measured full-run median/hot-preflight calibration; remaining per-case maximum timed update plus measured per-run checkpoint/replay overhead.',
        limits='Estimate, not a completion guarantee; excludes external downtime and later latency benchmark. First-run external termination/replay is recorded separately.')
    rt.dump(OUT/'timing_projection.json',result);print(json.dumps(result),flush=True)


def report():
    cases={};rows=[];cpu=read(OUT/'cpu_preflight.json')
    restricted = (OUT/'embedding_only_queue.json').exists()
    active_variants = VARIANTS[:-1] if restricted else VARIANTS
    for variant in VARIANTS:
        folder=OUT/variant;completed=read(folder/'result.json') if (folder/'result.json').exists() else None
        snapshots=[read(p) for p in sorted(folder.glob('metrics_*.json'))]
        progress=read(folder/'progress.json') if (folder/'progress.json').exists() else None
        cases[variant]=dict(completed=completed,reports=snapshots,progress=progress)
        for row in snapshots:rows.append(dict(variant=variant,step=row['step'],TV=row['mean_TV_network_exact'],
            native_mass_error=row['max_native_mass_error']))
    lines=['# Copy-only convergence, information and trunk experiments','',
        'No production change. SiLU is rejected. Earlier width tests changed only the heads. No32 selection worlds choose a run or checkpoint. Shared-trunk A4 is excluded by the owner’s revised scope; no A4 training or latency benchmark will run.' if restricted else 'No production change. SiLU is rejected. Earlier width tests changed only the heads; this study separately tests shared-trunk width. No32 selection worlds choose a run or checkpoint.','',
        'Common settings: same64 fixed states, exact-policy KL only, full batch, no clipping, fresh Adam(0.9,0.999;eps1e-8),10000 updates; cosine learning rate exactly0.001→0.00001. All-update best TV is tracked from training logits. See [protocol](phase4_information_convergence_protocol.md).','',
        '## Part B — convergence','', '| Copy | TV1000 | TV2000 | TV5000 | TV10000 | Best TV | Best step | Status |',
        '|:---|---:|---:|---:|---:|---:|---:|:---|']
    def case_line(variant):
        case=cases[variant];snap={r['step']:r['mean_TV_network_exact'] for r in case['reports']};done=case['completed'];p=case['progress']
        best=done['best_TV'] if done else p['best_TV'] if p else None;step=done['best_step'] if done else p['best_step'] if p else None
        status='COMPLETE' if done else 'RUNNING/last saved '+str(p['step']) if p else 'NOT STARTED'
        values=[snap.get(s) for s in (1000,2000,5000,10000)]+[best,step]
        return '| '+variant+' | '+' | '.join('—' if x is None else str(x) if isinstance(x,int) else f'{x:.8f}' for x in values)+' | '+status+' |'
    lines += [case_line(v) for v in ('B2b','Bhead4')]
    lines += ['','## Part A — limiting factor','', '| Copy | TV1000 | TV2000 | TV5000 | TV10000 | Best TV | Best step | Status |',
        '|:---|---:|---:|---:|---:|---:|---:|:---|']+[case_line(v) for v in active_variants if v.startswith('A')]
    lines += ['','## Architecture and cost','', '| Copy | Parameters | Trunk width | G hidden | Phi hidden | Run seconds | Median update seconds |',
        '|:---|---:|---:|---:|---:|---:|---:|']
    for row in cpu['rows']:
        if row['variant'] not in active_variants:continue
        d=row['dimensions'];done=cases[row['variant']]['completed']
        lines.append(f"| {row['variant']} | {row['parameters']} | {d['trunk']} | {d['G_hidden']} | {d['phi_hidden']} | "+('— | — |' if done is None else f"{done['seconds']:.2f} | {done['median_update_seconds']:.6f} |"))
    if restricted:
        queue=read(OUT/'embedding_only_queue.json')
        lines += ['',f"Revised queue: A1 resume, A2, A3 only; {queue['projected_remaining_seconds']/60:.1f}min estimated before restricted launch. Resume preserves Adam, RNG and cosine position. After A3: report and wait for owner confirmation. A4 and its benchmark are excluded."]
        for v in active_variants:
            done=cases[v]['completed']
            if done and 'timing_note' in done:lines += ['',v+' timing limitation: '+done['timing_note']]
    elif (OUT/'timing_projection.json').exists():
        t=read(OUT/'timing_projection.json');lines += ['',f"First measured run: {t['first_run_seconds']/60:.2f}min. Pre-remaining estimate: {t['remaining_seconds']/3600:.2f}h remaining, {t['total_training_seconds']/3600:.2f}h total active training. External downtime excluded. This estimate was recorded before the remaining runs."]
    c=read(OUT/'C/results.json');lines+=['','## Part C — information audit','',
        'See [full input, pair and economic-difference report](phase4_information_audit.md). Distances use fixed physical scaling and matched canonical potentials; native and known-gate controls are retained. Free potentials are not uniquely identified by policies.','',
        '| Head/comparison | Target weighted median | Target P90 | Target P99 | Target max | Network weighted median | Network P90 | Network P99 | Network max |',
        '|:---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,group in [('G',c['G']),('phi same product index',c['phi']),('phi cross-product control',c['phi']['cross_product_control'])]:
        a=group['distributions']['target_exact_weighted_ratio'];b=group['distributions']['network_exact_weighted_ratio']
        lines.append('| '+name+' | '+' | '.join(f'{r[k]:.7g}' for r in (a,b) for k in ('median','p90','p99','max'))+' |')
    lines+=['','## Interpretation','']
    doneB=[cases[v]['completed'] for v in ('B2b','Bhead4') if cases[v]['completed']]
    passingB=[r for r in doneB if r['best_TV']<=.02]
    if passingB:lines += ['The owner’s **optimisation pattern is observed**: at least one PartB copy reached TV≤0.02. Which copy passed and whether the final checkpoint also passed are reported above. This establishes the fixed64-state result; no production recovery pass is claimed.']
    elif all(cases[v]['completed'] for v in ('B2b','Bhead4')):lines+=['PartB did not reach0.02 in these10000-step runs.']
    else:lines+=['PartB convergence result is pending; no diagnosis is assigned from an incomplete run.']
    if restricted and all(cases[v]['completed'] for v in active_variants):
        lines += [f"A1 bestTV={cases['A1']['completed']['best_TV']:.8f}; A2 bestTV={cases['A2']['completed']['best_TV']:.8f}; A3 bestTV={cases['A3']['completed']['best_TV']:.8f}.",
                  'All three embedding copies reached the working0.02 TV target, but A1 did not reach0.005. The prescribed missing-information pattern is therefore not established. A1 improves more than either single-head embedding; G-only improves more than phi-only. These comparisons alone do not isolate a uniquely missing economic input. Head4 remains best among the completed copies, without per-state identity embeddings. The PartB optimisation pattern already holds for2b.',
                  'A4 was not run. Shared-trunk capacity is therefore untested. C has local target/reference outliers and gauge dependence; these alone do not prove missing economic information. No next experiment or production change is authorized.']
        rt.dump(OUT/'completion.json',dict(status='COMPLETE_WAITING_FOR_OWNER',cases={v:dict(best_TV=cases[v]['completed']['best_TV'],best_step=cases[v]['completed']['best_step'],final_TV=cases[v]['completed']['final_TV']) for v in active_variants},excluded=['A4','A4 latency benchmark'],optimisation_pattern=bool(passingB),production_changed=False,selection_worlds_used=False))
    elif not restricted and all(cases[v]['completed'] for v in VARIANTS):
        a1=cases['A1']['completed'];a4=cases['A4']['completed']
        lines += [f"A1 bestTV={a1['best_TV']:.8f} (≤0.005: {a1['best_TV']<=.005}); A4 bestTV={a4['best_TV']:.8f} (≤0.02: {a4['best_TV']<=.02}).",
            f"A2 bestTV={cases['A2']['completed']['best_TV']:.8f}; A3 bestTV={cases['A3']['completed']['best_TV']:.8f}.",
            'C has local target/reference outliers and gauge dependence, so it does not supply a newly invented scalar definition of “extreme.” Interpret trunk/missing-information patterns jointly with the measured A/B outcomes and the five pairs, rather than treating coordinate steepness alone as a proof.']
        rt.dump(OUT/'completion.json',dict(status='COMPLETE',cases={v:dict(best_TV=cases[v]['completed']['best_TV'],best_step=cases[v]['completed']['best_step'],
            final_TV=cases[v]['completed']['final_TV']) for v in VARIANTS},optimisation_pattern=bool(passingB),production_changed=False,selection_worlds_used=False))
    if not restricted and (OUT/'A4_latency.json').exists():
        timing=read(OUT/'A4_latency.json');lines+=['','## A4 forward timing','',timing['scope'],'',
            '| Device | Products | Current median ms | A4 median ms | A4/current |','|:---|---:|---:|---:|---:|']
        for ratio in timing['ratios']:
            rs=[r for r in timing['rows'] if r['device']==ratio['device'] and r['products']==ratio['products']]
            old=next(r for r in rs if r['variant']=='B2b');new=next(r for r in rs if r['variant']=='A4')
            lines.append(f"| {ratio['device']} | {ratio['products']} | {old['median_seconds']*1000:.3f} | {new['median_seconds']*1000:.3f} | {ratio['A4_over_current_decoder_component']:.3f} |")
        lines += ['',timing['phase5_projection']]
    lines+=['','All states remain simulation-only. State embeddings are diagnostic identities and cannot be deployed. Production weights, pilot artifacts and prior selection results are preserved.']
    # Read-only trajectory plot. Splice resumed segments at their actual
    # checkpoint; never plot discarded original updates as a continuation.
    trajectories={}
    for variant,case in cases.items():
        folder=OUT/variant;parts=[(0,folder/'training.jsonl')]
        parts += sorted((int(p.stem.split('_')[-1]),p) for p in folder.glob('training_resume_*.jsonl'))
        points={}
        for index,(start,p) in enumerate(parts):
            if not p.exists():continue
            end=parts[index+1][0] if index+1<len(parts) else 10000
            content=p.read_text().splitlines()
            for line_index,line in enumerate(content):
                try:r=json.loads(line)
                except json.JSONDecodeError:
                    if line_index==len(content)-1 and not case['completed']:continue
                    raise RuntimeError(f'Malformed durable training row: {p}:{line_index+1}')
                if start<r['step']<=end:points[r['step']-1]=r['TV_before_update']
        if case['completed']:points[10000]=case['completed']['final_TV']
        if points:trajectories[variant]=sorted(points.items())
    if trajectories:
        sys.path.insert(0,str(rt.ROOT/'.deps-plot'));os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(9,7),gridspec_kw=dict(height_ratios=[3,1]),sharex=True)
        for variant,points in trajectories.items():
            xs=[p[0] for p in points];ys=[max(p[1],1e-10) for p in points]
            axes[0].plot(xs,ys,alpha=.75,linewidth=1,label=variant)
        axes[0].axhline(.02,color='firebrick',linestyle='--',label='Working TV target0.02')
        axes[0].set(yscale='log',ylabel='Exact-policy TV on fixed64 states',title='Copy-only cosine convergence; no selection-world results')
        axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
        xs=list(range(1,10001));ys=[1e-5+.5*(1e-3-1e-5)*(1+math.cos(math.pi*(x-1)/9999)) for x in xs]
        axes[1].plot(xs,ys,color='gray');axes[1].set(xlabel='Optimizer update',ylabel='Learning rate');axes[1].grid(alpha=.2)
        fig.tight_layout();fig.savefig(OUT/'convergence.svg');fig.savefig(OUT/'convergence.png',dpi=140);plt.close(fig)
        lines+=['','![Copy-only convergence](../results/p4/projection_distillation/convergence_information/convergence.svg)']
    path=rt.ROOT/'docs/phase4_information_convergence_results.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (OUT/'reported_TV.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['variant','step','TV','native_mass_error']);writer.writeheader();writer.writerows(rows)
    rt.dump(OUT/'reported_results.json',cases);print(json.dumps(dict(report=str(path),completed=sum(r['completed'] is not None for r in cases.values()))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',action='store_true');args=p.parse_args()
    if args.project:projection()
    report()
