"""Owner-authorized copy-only head4 run; final step30000 is the result."""
import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from phase4_information_models import model
from phase4_head4_resident import Resident
from phase4_head4_engine import step, evaluate, NumericalFailure, GROUPS
from phase4_io import save_torch
from phase4_scaling_copies import ranges
from phase4_history_data import primitive_cache
from phase4_distillation_mechanics import group_name
import prepare_phase4_generalisation as data

OUT=data.rt.OUT/'head4_generalisation_30000'
STEPS=30000;EVAL=(7500,15000,22500,30000);SEED=20270116


def now():return datetime.now(timezone.utc).isoformat()
def lr(step):return 1e-5+.5*(1e-3-1e-5)*(1+np.cos(np.pi*(step-1)/(STEPS-1)))
def source():
    names=('train_phase4_head4_30000.py','phase4_head4_resident.py','phase4_head4_engine.py','phase4_information_models.py',
           'phase4_scaling_copies.py','phase4_conditioned_runout.py','phase4_runout_product.py','phase4_history_runout_base.py',
           'phase4_history_batches.py','phase4_menu_economics.py','phase4_single.py')
    return {n:data.sha(data.rt.ROOT/'scripts'/n) for n in names}
def append(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def opt(actor):return torch.optim.Adam(actor.parameters(),lr=.001,betas=(.9,.999),eps=1e-8)


def cpu():
    store=Resident('cpu',cpu_fixture=True);choices=store.draw(np.random.default_rng(20017),worlds=2,states=3)
    base,_=model('Bhead4');a=copy.deepcopy(base);b=copy.deepcopy(base);oa=opt(a);ob=opt(b)
    x=step(a,oa,store,choices,True,True);y=step(b,ob,store,choices,False,True)
    error=max(float((p.detach()-q.detach()).abs().max()) for p,q in zip(a.parameters(),b.parameters()))
    if error!=0 or x['loss']!=y['loss']:raise RuntimeError('CPU resident/reference changed math')
    result=dict(status='PASS',source=source(),loss_error=abs(x['loss']-y['loss']),parameter_max_error=error,
                diagnostics=y['diagnostics'],fixture_worlds=4,training_started=False)
    data.dump(OUT/'cpu_check.json',result);print(json.dumps(result),flush=True)


def gradient_difference(a,b,dtype):
    p=torch.cat([p.grad.detach().double().flatten() for p in a.parameters() if p.dtype==dtype and p.grad is not None]);q=torch.cat([p.grad.detach().double().flatten() for p in b.parameters() if p.dtype==dtype and p.grad is not None])
    return dict(relative=float((p-q).norm()/p.norm().clamp(min=1e-30)),max_absolute=float((p-q).abs().max()))


def parity():
    check=json.loads((OUT/'cpu_check.json').read_text())
    if check['status']!='PASS' or check['source']!=source():raise RuntimeError('Current CPU dry run required')
    torch.cuda.reset_peak_memory_stats();store=Resident('cuda');a,_=model('Bhead4');a=a.cuda();b=copy.deepcopy(a);oa=opt(a);ob=opt(b)
    r1=np.random.default_rng(20270115);r2=np.random.default_rng(20270115);rows=[]
    print(json.dumps(dict(stage='GPU_PRELOADED',payload_MiB=store.payload_bytes/2**20,seconds=store.preload_seconds)),flush=True)
    for i in range(1,21):
        tick=time.perf_counter();c1=store.draw(r1,reference_sampler=True);draw_reference=time.perf_counter()-tick
        tick=time.perf_counter();c2=store.draw(r2);draw_optimized=time.perf_counter()-tick
        if any(w!=v or k!=l or not np.array_equal(ids,other) for j in (2,3) for (w,k,ids),(v,l,other) in zip(c1[j],c2[j])):raise RuntimeError('Cached-CDF sampling changed draws')
        for optimizer in (oa,ob):
            for group in optimizer.param_groups:group['lr']=float(lr(i))
        x=step(a,oa,store,c1,True,i==20);y=step(b,ob,store,c2,False,i==20)
        double=gradient_difference(a,b,torch.float64);single=gradient_difference(a,b,torch.float32)
        loss_relative=abs(x['loss']-y['loss'])/max(abs(x['loss']),1e-30)
        if loss_relative>1e-6 or double['relative']>1e-6:raise RuntimeError('Required float64 resident/reference parity failed')
        if single['relative']>1e-5:raise RuntimeError('Unexpected float32 resident/reference gradient discrepancy')
        row=dict(update=i,loss_reference=x['loss'],loss_optimized=y['loss'],loss_relative=loss_relative,
                 float64_gradient=double,float32_gradient=single,reference=x['timing'],optimized=y['timing'],
                 reference_sampling_seconds=draw_reference,optimized_sampling_seconds=draw_optimized)
        rows.append(row);data.dump(OUT/'parity_progress.json',row)
        if i%5==0:print(json.dumps(row),flush=True)
    peak=torch.cuda.max_memory_allocated()/2**20
    if peak>=5800:raise MemoryError('GPU memory near owner limit; report rather than shrinking')
    timing={}
    for name in ('reference','optimized'):
        timing[name]={k:float(np.median([r[name][k] for r in rows])) for k in rows[0][name]}
    previous=json.loads((data.OUT/'head4_full_pool_preflight.json').read_text());eval_seconds=4*previous['evaluation_pass_seconds']['head4']+previous['evaluation_pass_seconds']['step400']
    result=dict(status='PASS',source=source(),comparisons=20,rows=rows,timing_medians=timing,
                max_float64_loss_relative=max(r['loss_relative'] for r in rows),
                max_float64_gradient_relative=max(r['float64_gradient']['relative'] for r in rows),
                max_float32_gradient_relative=max(r['float32_gradient']['relative'] for r in rows),
                max_float32_gradient_absolute=max(r['float32_gradient']['max_absolute'] for r in rows),
                GPU_payload_MiB=store.payload_bytes/2**20,GPU_peak_allocated_MiB=peak,GPU_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                preload_seconds=store.preload_seconds,estimated_hours=(30000*timing['optimized']['total_seconds']+eval_seconds)/3600,
                evaluation_pass_seconds=previous['evaluation_pass_seconds'],no_downcast=True,no_menu_truncation=True,no_training_pool_reduction=True,
                training_started=False,scope='Twenty disposable update pairs discarded; main run initializes fresh from requested update0 trunk/reinitialised heads')
    data.dump(OUT/'resident_parity.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


def save(actor,optimizer,rng,store,update,configuration):
    checkpoint=dict(state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),step=update,
        scheduler=dict(name='cosine',total_steps=STEPS,start=.001,end=.00001,next_step=update+1,next_lr=float(lr(min(update+1,STEPS)))),
        numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        state_counts=torch.from_numpy(store.state_counts.copy()),candidate_counts=torch.from_numpy(store.candidate_counts.copy()),
        world_counts=torch.from_numpy(store.world_counts.copy()),configuration=configuration,source=source(),saved_UTC=now())
    path=OUT/'checkpoints'/f'step_{update:06d}.pt';save_torch(path,primitive_cache(checkpoint))
    data.dump(OUT/'latest_checkpoint.json',dict(step=update,path=str(path),sha256=data.sha(path),saved_UTC=now()))
    append(OUT/'events.jsonl',dict(time=now(),event='checkpoint_saved',step=update,path=str(path)))


def restore(actor,optimizer,rng,store):
    for path in sorted((OUT/'checkpoints').glob('step_*.pt'),reverse=True):
        try:s=torch.load(path,map_location='cpu',weights_only=True)
        except Exception as error:
            append(OUT/'events.jsonl',dict(time=now(),event='unreadable_checkpoint_preserved',path=str(path),error=str(error)));continue
        if s['source']!=source():raise RuntimeError('Saved training source changed; do not silently resume')
        actor.load_state_dict(s['state_dict']);optimizer.load_state_dict(s['optimizer']);rng.bit_generator.state=s['numpy_rng']
        torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng'])
        store.state_counts=s['state_counts'].numpy().copy();store.candidate_counts=s['candidate_counts'].numpy().copy();store.world_counts=s['world_counts'].numpy().copy()
        append(OUT/'events.jsonl',dict(time=now(),event='resume',step=s['step'],checkpoint=str(path)))
        return s['step']
    return None


def train():
    check=json.loads((OUT/'resident_parity.json').read_text())
    if check['status']!='PASS' or check['source']!=source():raise RuntimeError('Current20-update resident parity required')
    torch.cuda.reset_peak_memory_stats();store=Resident('cuda');actor,_=model('Bhead4');actor=actor.cuda();optimizer=opt(actor);rng=np.random.default_rng(SEED)
    configuration=dict(model='head4',updates=STEPS,batch_worlds=32,states_per_world=32,batch_states=1024,microbatch=32,
        occupancy_weight=.7,uniform_weight=.3,loss='exact-policy KL only',optimizer='Adam',betas=[.9,.999],epsilon=1e-8,
        learning_rate_start=.001,learning_rate_end=.00001,cosine_steps=STEPS,clipping=False,AMP=False,matmul_precision='highest',
        final_checkpoint_is_result=True,selection_worlds_used=False,canary_used=False,seed=SEED,checkpoint_every=1000,keep_all_checkpoints=True)
    step_number=restore(actor,optimizer,rng,store)
    if step_number is None:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=data.rt.ROOT.parent,text=True).strip()
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,name','--format=csv,noheader'],text=True).strip()
        provenance=json.loads((data.OUT/'inventory.json').read_text());checksums={}
        for path in (data.OUT/'policies').glob('*.json'):checksums[path.stem]=json.loads(path.read_text())['policy_sha256']
        manifest=dict(status='RUNNING',started_UTC=now(),code_commit=commit,source=source(),configuration=configuration,
             scaling_constants=ranges(),initialization='Requested update0 trunk plus reinitialised four-times-width tanh heads, fresh Adam',
             initialization_sha256=data.sha(data.rt.OUT/'projection_distillation/checkpoints/step_000000.pt'),
             libraries=dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),CUDA=torch.version.cuda,driver=driver),
             data_checksums=checksums,inventory_sha256=data.sha(data.OUT/'inventory.json'),fresh_seeds=provenance['fresh_seeds'],
             training_counts=provenance['training_counts'],historical='Seen by step400 trunk, excluded from training',
             protected_baseline_sha256=data.sha(data.rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt'),
             notes='Counts describe effective retained trajectory; replayed unsaved updates are preserved separately in append-only telemetry. Monitoring is not selection.')
        data.dump(OUT/'manifest.json',manifest);save(actor,optimizer,rng,store,0,configuration);step_number=0
    else:
        manifest=json.loads((OUT/'manifest.json').read_text());manifest.update(status='RUNNING',last_resume_UTC=now());data.dump(OUT/'manifest.json',manifest)
    baseline_summary=OUT/'evaluations/step400/summary.json'
    if not baseline_summary.exists():
        from phase4_runout_product import RunoutProductPolicy
        state=torch.load(data.rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt',weights_only=True,map_location='cpu')
        baseline=RunoutProductPolicy(state['width']).cuda();baseline.load_state_dict(state['state_dict'])
        evaluate(baseline,store,OUT/'evaluations','step400',OUT/'progress.json');del baseline;torch.cuda.empty_cache()
    # A crash during an evaluation resumes that immutable checkpoint's archive.
    if step_number in EVAL and not (OUT/f'evaluations/step_{step_number:06d}/summary.json').exists():
        evaluation=evaluate(actor,store,OUT/'evaluations',f'step_{step_number:06d}',OUT/'progress.json')
        append(OUT/'evaluation_events.jsonl',dict(time=now(),step=step_number,report=evaluation))
    for update in range(step_number+1,STEPS+1):
        tick=time.perf_counter();choices=store.draw(rng);sampling=time.perf_counter()-tick
        for group in optimizer.param_groups:group['lr']=float(lr(update))
        record=step(actor,optimizer,store,choices,diagnostics=update%100==0);store.count(choices)
        record.update(step=update,time=now(),learning_rate=float(lr(update)),sampling_seconds=sampling,update_seconds=time.perf_counter()-tick)
        if torch.cuda.max_memory_allocated()/2**20>=5800:raise MemoryError('GPU near5800MiB; no automatic model/batch shrink')
        append(OUT/'updates.jsonl',record)
        if update%25==0:data.dump(OUT/'progress.json',dict(status='TRAINING',step=update,total_steps=STEPS,loss=record['loss'],last_update_seconds=record['update_seconds'],time=now()))
        if update%1000==0 or update in EVAL:save(actor,optimizer,rng,store,update,configuration)
        if update in EVAL:
            evaluation=evaluate(actor,store,OUT/'evaluations',f'step_{update:06d}',OUT/'progress.json')
            append(OUT/'evaluation_events.jsonl',dict(time=now(),step=update,report=evaluation))
    from phase4_head4_engine import compressed
    compressed(OUT/'sampling_counts.npz',dict(state_counts=store.state_counts,candidate_counts=store.candidate_counts,world_counts=store.world_counts,
         index_json=np.array(json.dumps(dict(rows=store.rows,offsets=store.offsets)))))
    manifest=json.loads((OUT/'manifest.json').read_text());manifest.update(status='COMPLETE',finished_UTC=now(),distinct_state_coverage=store.coverage(),final_step=STEPS)
    data.dump(OUT/'manifest.json',manifest);data.dump(OUT/'progress.json',dict(status='COMPLETE',step=STEPS,time=now(),coverage=store.coverage()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','parity','train'),required=True);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='cpu':cpu();return
    if args.stage=='parity':
        from hold_phase4_system_awake import SystemAwake
        with SystemAwake():parity()
        return
    from phase4_run_guard import RunGuard
    try:
        with RunGuard(OUT/'events.jsonl'):train()
    except NumericalFailure as error:
        data.dump(OUT/'stop.json',dict(status='NUMERICAL_FAILURE',time=now(),error=repr(error),action='STOP; preserve last good checkpoint, do not auto-retry'))
        raise
    except (MemoryError,torch.cuda.OutOfMemoryError) as error:
        data.dump(OUT/'stop.json',dict(status='RESOURCE_LIMIT',time=now(),error=repr(error),action='STOP; report rather than shrink'))
        raise


if __name__=='__main__':main()
