"""Unshared GPU timing/calibration/40-update copies, never production training.

All compute is held until head4 completes, C1 is reported, and the owner
confirms the precision path. The old CPU-duration cutoff is not used.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
import phase4_C2_device_objective as objective
import phase4_head4_full_objective as core
import preflight_phase4_C2_balanced as metrics
from preflight_phase4_C2_selected import propose,sha
from phase4_pause_timing import PauseTimer
from phase4_background_budget import register
from prepare_phase4_generalisation import dump
from phase4_io import save_torch
from diagnose_phase4_fresh_recovery15000 import setup
from run_phase4_sigma_test import peak_memory_mb
from phase4_C2_precision_guard import component_check

OUT=objective.added.OUT/'gpu_preflight'
C1=core.RUN/'followup_ABC/C1'


def eligibility(plan):
    reasons=[];main=json.loads((core.RUN/'manifest.json').read_text())
    if main.get('status')!='COMPLETE':reasons.append('head4 must finish30000 and final evaluation')
    if plan['status']!='EVIDENCE_READY_GPU_HELD':reasons.append('complete matched-pair measurements required')
    decision=C1/'decision.json';reported=C1/'reported.json';approval=C1/'owner_precision_confirmation.json'
    if not decision.exists():reasons.append('C1 precision comparison incomplete')
    if not reported.exists():reasons.append('C1 comparison must be reported')
    elif not decision.exists() or json.loads(reported.read_text()).get('decision_sha256')!=sha(decision) or not json.loads(reported.read_text()).get('reported'):
        reasons.append('C1 report marker must match the delivered comparison')
    confirmation=None
    if not approval.exists():reasons.append('owner precision-path confirmation pending')
    else:
        confirmation=json.loads(approval.read_text())
        if not confirmation.get('confirmed') or confirmation.get('path') not in ('existing_mixed','full_fp64'):reasons.append('valid explicit precision-path confirmation required')
        if not decision.exists() or confirmation.get('decision_sha256')!=sha(decision):reasons.append('precision confirmation must match reported C1 result')
    return reasons,confirmation


def sources():
    names=('preflight_phase4_C2_gpu.py','phase4_C2_precision_guard.py','phase4_C2_device_objective.py','preflight_phase4_C2_selected.py','phase4_fp64_copy.py',
        'phase4_head4_full_objective.py','phase4_observed_history.py','phase4_posterior_supervision.py')
    return {n:sha(core.ROOT/'scripts'/n) for n in names}


def vectors(g):return {k:torch.cat([v.detach().cpu().double().flatten() for v in values]).numpy() for k,values in g.items()}


def cpu_check(spec,index,plan,path,manifest):
    a=objective.make_actor(path,'cpu');rows=[]
    for j in (2,3):
        g,l,d=objective.compute(a,spec,index,j-2,plan,'cpu',path,h_override=2)
        if not all(np.isfinite(v).all() for v in vectors(g).values()):raise RuntimeError('CPU fixture has nonfinite gradients')
        # Check the streaming adjoint against the existing validated list path
        # on these same two full histories, before trusting GPU replay.
        rng=np.random.default_rng(objective.SEED+j-2);objective.added.master_batch(spec,rng)
        selections=objective.selected_worlds(index,rng,j,2);groups=[]
        for selected in selections:
            group=objective.added.group(selected,[selected['history']])
            if path=='full_fp64':
                group=dict(group,records=[dict(r,world=objective.double_world(r['world'],'cpu')) for r in group['records']])
            groups.append(group)
        reference,value=core.posterior_component(a,groups,j,'cpu',4)
        expected=torch.cat([v.double().flatten() for v in reference]);actual=torch.cat([v.double().flatten() for v in g['posterior']])
        relative=float((actual-expected).norm()/expected.norm().clamp(min=torch.finfo(torch.float64).tiny))
        limit=1e-12 if path=='full_fp64' else 1e-6
        if relative>limit or abs(value-l['posterior'])>1e-12:raise RuntimeError('Streamed history adjoint differs from validated CPU reference')
        with (OUT/f'cpu_gradients_J{j}.npz').open('wb') as f:np.savez_compressed(f,**vectors(g))
        if d['products']!=j:raise RuntimeError('CPU fixture basket metadata mismatch')
        rows.append(dict(d,loss=l,raw_norms={k:core.norm(v) for k,v in g.items()},stream_reference_gradient_relative=relative))
    result=dict(status='PASS',manifest=manifest,fixtures=rows,optimizer_updates=0,small_CPU_dry_run=True)
    dump(OUT/'cpu_check.json',result);return result


def precision_check(a,spec,index,plan,path,cpu,confirmation):
    results=[]
    for j in (2,3):
        g,l,d=objective.compute(a,spec,index,j-2,plan,'cuda',path,h_override=2);actual=vectors(g)
        checks={};limits=confirmation.get('approved_limits',{})
        with np.load(OUT/f'cpu_gradients_J{j}.npz',allow_pickle=False) as z:
            for k,v in actual.items():
                if not np.isfinite(v).all() or not np.isfinite(z[k]).all():
                    dump(OUT/'precision_failure.json',dict(products=j,component=k,reason='Nonfinite CPU/GPU gradient',optimizer_updates=0))
                    raise RuntimeError('Nonfinite CPU/GPU gradient before any optimizer step')
                relative=float(np.linalg.norm(v-z[k])/max(np.linalg.norm(z[k]),np.finfo(float).tiny))
                try:checks[k]=component_check(k,relative,cpu['fixtures'][j-2]['loss'][k],l[k],limits)
                except ValueError as e:
                    dump(OUT/'precision_failure.json',dict(products=j,component=k,reason=str(e),optimizer_updates=0))
                    raise RuntimeError('Nonfinite precision comparison before any optimizer step') from e
        row=dict(products=j,components=checks,optimizer_updates=0)
        dump(OUT/f'precision_J{j}.json',row);print(json.dumps(row),flush=True)
        results.append(row)
        if not all(v['passed'] for v in checks.values()):
            dump(OUT/'precision_failure.json',dict(products=j,results=results,guard_changed_by_script=False,optimizer_updates=0))
            raise RuntimeError('Owner-confirmed CPU/GPU precision guard failed; no optimizer step permitted')
    dump(OUT/'precision_check.json',dict(status='PASS',results=results,owner_confirmed_path=path,guard_changed_by_script=False,
        CPU_fixture_sha256=sha(OUT/'cpu_check.json'),owner_confirmation_sha256=sha(C1/'owner_precision_confirmation.json'),optimizer_updates=0))


def memory():
    used=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])
    if used>5800:raise RuntimeError('GPU memory exceeds5800MiB; report, do not shrink settings')
    return dict(GPU_MiB=used,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,peak_CPU_MiB=peak_memory_mb())


def timing(a,spec,index,plan,path):
    rows=[];initial={k:v.detach().cpu().clone() for k,v in a.state_dict().items()}
    for repeat in range(3):
        for j in (2,3):
            for h in (8,16):
                dest=OUT/f'timing_J{j}_H{h}_{repeat}.json'
                if dest.exists():rows.append(json.loads(dest.read_text()));continue
                torch.cuda.synchronize();start=time.perf_counter();g,l,d=objective.compute(a,spec,index,20000+repeat*2+j-2,plan,'cuda',path,h_override=h)
                opt=torch.optim.Adam(a.parameters(),lr=0.,betas=(.9,.999),eps=1e-8);tick=time.perf_counter()
                core.apply(a,opt,g,{k:1. for k in g});torch.cuda.synchronize();optimizer_seconds=time.perf_counter()-tick
                if d['products']!=j or d['histories']!=h:raise RuntimeError('Timing fixture basket/history metadata mismatch')
                row=dict(d,repeat=repeat,loss=l,optimizer_seconds=optimizer_seconds,total_seconds=time.perf_counter()-start,**memory())
                dump(dest,row);rows.append(row);dump(OUT/'progress.json',dict(stage='UNSHARED_GPU_TIMING',done=len(rows),total=12))
    groups={f'J{j}_H{h}':metrics.dist([r['total_seconds'] for r in rows if r['products']==j and r['histories']==h]) for j in (2,3) for h in (8,16)}
    chosen=[groups[f"J{j}_H{plan['history_settings'][str(j)]['histories']}"]['median'] for j in (2,3)]
    if not all(torch.equal(v.cpu(),initial[k]) for k,v in a.state_dict().items()):raise RuntimeError('Frozen timing moved checkpoint values')
    result=dict(status='COMPLETE',rows=rows,groups=groups,settings_chosen_from_variance_not_time=True,
        projected_finetune_hours={str(n):n*float(np.mean(chosen))/3600 for n in (500,1000,2000)},
        projection_scope='GPU exclusive; CPU data jobs may affect wall time. Excludes future evaluation/checkpoint overhead and changes in future policy-trained initialization',
        projected_40calibration_plus_40preflight_hours=80*float(np.mean(chosen))/3600,weights_unchanged_during_timing=True)
    dump(OUT/'timing_summary.json',result);return result


def cap_journal(rows):
    dest=OUT/'cap_events.jsonl';temp=dest.with_suffix('.pending')
    with temp.open('w') as f:
        for row in rows:
            for k,c in row['caps'].items():
                if c['capped']:f.write(json.dumps(dict(update=row['update'],component=k,**c))+'\n')
    temp.replace(dest)


def run40(spec,index,plan,path,manifest):
    a=objective.make_actor(path,'cuda');cal=[]
    for step in range(40):
        dest=OUT/f'calibration_{step:02d}.json'
        if dest.exists():cal.append(json.loads(dest.read_text()));continue
        g,l,d=objective.compute(a,spec,index,100+step,plan,'cuda',path);norms={k:core.norm(v) for k,v in g.items()}
        if not np.isfinite(list(norms.values())).all():raise RuntimeError('Nonfinite calibration gradient')
        row=dict(batch=step+1,norms=norms,loss=l,cosines=metrics.cosines(g),**d,**memory());dump(dest,row);cal.append(row)
        dump(OUT/'progress.json',dict(stage='GPU_CALIBRATION',done=len(cal),total=40))
    med={k:float(np.median([r['norms'][k] for r in cal])) for k in metrics.NORM_NAMES}
    if min(med.values())<=0:raise RuntimeError('Cannot equalize zero median; report without epsilon substitution')
    weights={k:med['policy']/med[k] for k in metrics.NORM_NAMES};dump(OUT/'weights.json',dict(weights=weights,raw_medians=med,frozen=True,calibration_batches=40))
    a=objective.make_actor(path,'cuda');opt=torch.optim.Adam(a.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8)
    history={k:deque([r['norms'][k] for r in cal],maxlen=50) for k in weights};rows=[];start=0;checkpoint=OUT/'latest_disposable_copy.pt'
    if checkpoint.exists():
        s=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if s['manifest']!=manifest:raise RuntimeError('GPU preflight checkpoint source/config mismatch')
        a.load_state_dict(s['state_dict']);opt.load_state_dict(s['optimizer']);torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng'])
        rows=s['rows'];start=s['step'];history={k:deque(v,maxlen=50) for k,v in s['history'].items()}
    cap_journal(rows)
    for step in range(start,40):
        if sources()!=manifest['sources']:raise RuntimeError('GPU preflight source guard failed')
        g,l,d=objective.compute(a,spec,index,1000+step,plan,'cuda',path);norms={k:core.norm(v) for k,v in g.items()}
        if not np.isfinite(list(norms.values())).all():raise RuntimeError('Nonfinite component norm before cap; retain last good copy')
        caps=metrics.caps(norms,history)
        cos=metrics.cosines(g);effective={k:weights[k]*caps[k]['factor'] for k in weights};core.apply(a,opt,g,effective)
        for k in weights:history[k].append(norms[k])
        row=dict(update=step+1,loss=l,raw_norms=norms,weighted_before_cap={k:weights[k]*norms[k] for k in weights},weighted_after_cap={k:effective[k]*norms[k] for k in weights},caps=caps,cosines=cos,**d,**memory())
        rows.append(row);dump(OUT/f'update_{step+1:02d}.json',row)
        save_torch(checkpoint,dict(state_dict=a.state_dict(),optimizer=opt.state_dict(),step=step+1,rows=rows,history={k:list(v) for k,v in history.items()},
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng_end=d['numpy_rng_end'],manifest=manifest,training_authorized=False))
        cap_journal(rows);dump(OUT/'progress.json',dict(stage='DISPOSABLE_GPU_PREFLIGHT',done=step+1,total=40))
    summary={k:dict(raw=metrics.dist([r['raw_norms'][k] for r in rows]),weighted_before_cap=metrics.dist([r['weighted_before_cap'][k] for r in rows]),weighted_after_cap=metrics.dist([r['weighted_after_cap'][k] for r in rows]),
        cap_frequency=float(np.mean([r['caps'][k]['capped'] for r in rows]))) for k in weights}
    top=sorted([dict(update=r['update'],**v) for r in rows for v in r['posterior_details']],key=lambda x:x['posterior_KL'],reverse=True)[:10]
    dump(OUT/'gpu_preflight.json',dict(status='COMPLETE',updates=40,components=summary,weights=weights,
        cosine_distributions={k:metrics.dist([r['cosines'][k] for r in rows if r['cosines'][k] is not None]) for k in rows[0]['cosines']},
        top10_posterior_losses=top,settings=plan,time_seconds=metrics.dist([r['compute_seconds'] for r in rows]),
        global_clip=False,production_training_started=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('eligibility','timing','preflight','all'),default='eligibility');args=p.parse_args();setup();OUT.mkdir(parents=True,exist_ok=True)
    plan=propose();reasons,confirmation=eligibility(plan)
    if reasons or args.stage=='eligibility':print(json.dumps(dict(status='HELD' if reasons else 'ELIGIBLE',reasons=reasons,GPU_initialized=torch.cuda.is_initialized())));return
    manifest=dict(sources=sources(),precision_confirmation_sha256=sha(C1/'owner_precision_confirmation.json'),plan=plan,checkpoint=15000,production_training_authorized=False)
    saved=OUT/'manifest.json'
    if saved.exists() and json.loads(saved.read_text())!=manifest:raise RuntimeError('GPU preflight config/source changed; preserve outputs and revalidate before resuming')
    dump(saved,manifest);register('C2_unshared_GPU_preflight')
    spec=json.loads((core.DATA/'inventory.json').read_text());index=json.loads((core.RUN/'aligned_training_tv/full_history_index.json').read_text());path=confirmation['path']
    cpu_file=OUT/'cpu_check.json';cpu=json.loads(cpu_file.read_text()) if cpu_file.exists() else cpu_check(spec,index,plan,path,manifest)
    if cpu['status']!='PASS' or cpu['manifest']!=manifest:raise RuntimeError('Matching small CPU dry run required')
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if pids:raise RuntimeError('Unshared GPU preflight waits for all other CUDA compute processes to exit')
    torch.cuda.init();context_used=memory()['GPU_MiB'];allocation_limit=5800-context_used
    if allocation_limit<=0:raise RuntimeError('No room below5800MiB; report without reducing history count')
    torch.cuda.set_per_process_memory_fraction(allocation_limit*2**20/torch.cuda.get_device_properties(0).total_memory)
    a=objective.make_actor(path,'cuda');precision_file=OUT/'precision_check.json'
    if precision_file.exists():
        precision=json.loads(precision_file.read_text())
        if precision.get('status')!='PASS' or precision.get('CPU_fixture_sha256')!=sha(cpu_file) or precision.get('owner_confirmation_sha256')!=sha(C1/'owner_precision_confirmation.json'):
            raise RuntimeError('Saved precision result does not match these source-matched fixtures and approval')
    else:precision_check(a,spec,index,plan,path,cpu,confirmation)
    # Deliver actual numerical results to the owner before even LR0 timing
    # steps. No further approval is needed after this reporting boundary.
    report=OUT/'precision_reported.json'
    if not report.exists() or not json.loads(report.read_text()).get('reported') or json.loads(report.read_text()).get('precision_sha256')!=sha(precision_file):
        dump(OUT/'progress.json',dict(stage='REPORT_PRECISION_BEFORE_OPTIMIZER',optimizer_updates=0,precision_sha256=sha(precision_file)))
        return
    timed=timing(a,spec,index,plan,path)
    if args.stage=='timing':return
    if timed['projected_40calibration_plus_40preflight_hours']>24 and not (OUT/'runtime_reported.json').exists():
        dump(OUT/'progress.json',dict(stage='REPORT_PROJECTED_RUNTIME_BEFORE_PREFLIGHT',hours=timed['projected_40calibration_plus_40preflight_hours']));return
    del a;torch.cuda.empty_cache();run40(spec,index,plan,path,manifest)


if __name__=='__main__':main()
