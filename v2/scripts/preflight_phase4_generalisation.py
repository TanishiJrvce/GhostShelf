"""Disposable CPU/GPU timing copies; never launches or saves trained actors."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import prepare_phase4_generalisation as data
import run_phase4_information_convergence as old
from phase4_information_models import model
from phase4_history_batches import collate
from phase4_basket import take_world
from run_phase4_overfit_sweep import grad
from hold_phase4_system_awake import SystemAwake


def fixture(spec,j,device):
    row=next(r for r in spec['fresh'] if r['products']==j)
    g=torch.load(row['grid'],weights_only=True,map_location='cpu')
    w={k:v.to(device) for k,v in g['records'][4]['world'].items()}
    m=data.prepare_complete(w);[(p,logs)],_=data.batched_control([m])
    return data.record(w,m,p,logs)


def backward(actor,batch,chunk):
    return old.backward(actor,dict(batch=batch),chunk)


def cpu():
    spec=data.inventory();records={j:fixture(spec,j,'cpu') for j in (2,3)};rows=[]
    for name in ('B2b','Bhead4'):
        for j in (2,3):
            actor,_=model(name);r=records[j];ids=torch.linspace(0,len(r['stocks'])-1,6).long()
            batch=collate([r],[ids],'cpu');actor.zero_grad();start=time.perf_counter();loss,tv=backward(actor,batch,3)
            gradient=grad(actor)
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite disposable CPU gradient')
            rows.append(dict(variant=name,products=j,loss=loss,TV=tv,seconds=time.perf_counter()-start,gradient=gradient.cpu()))
    data.save_torch(data.OUT/'timing_cpu_fixture.pt',dict(records=records,rows=rows))
    result=dict(status='PASS',rows=[{k:v for k,v in r.items() if k!='gradient'} for r in rows],
                source_sha256=data.sha(__file__),data_source_sha256=data.sha(data.__file__),actor_sources=old.sources(),
                training_started=False,scope='Only disposable forward/backward timing copies')
    data.dump(data.OUT/'timing_cpu_check.json',result);print(json.dumps(result),flush=True)


def gpu():
    check=json.loads((data.OUT/'timing_cpu_check.json').read_text())
    if check['status']!='PASS' or check['source_sha256']!=data.sha(__file__) or check['data_source_sha256']!=data.sha(data.__file__) or check['actor_sources']!=old.sources():
        raise RuntimeError('Current CPU dry run required before GPU preflight')
    saved=torch.load(data.OUT/'timing_cpu_fixture.pt',weights_only=True,map_location='cpu');spec=data.inventory();precision=[];times=[]
    for j in (2,3):
        r=fixture(spec,j,'cuda');reference=saved['records'][j]
        error=float((r['teacher']-reference['teacher']).abs().sum(-1).max()/2)
        if error>1e-6:raise RuntimeError('Exact teacher CPU/GPU disagreement')
        precision.append(dict(products=j,exact_policy_max_TV=error))
    rng=np.random.default_rng(20270101)
    for name in ('B2b','Bhead4'):
        actor,_=model(name);actor=actor.cuda()
        for j in (2,3):
            r=saved['records'][j];ids=torch.linspace(0,len(r['stocks'])-1,6).long();b=collate([r],[ids],'cuda')
            actor.zero_grad();loss,tv=backward(actor,b,3);gradient=grad(actor).cpu()
            ref=next(r for r in saved['rows'] if r['variant']==name and r['products']==j)
            relative=float((gradient-ref['gradient']).norm()/ref['gradient'].norm());delta=abs(loss-ref['loss'])
            if relative>1e-4 or delta>1e-5*(1+abs(loss)):raise RuntimeError('Actor CPU/GPU precision failed')
            precision.append(dict(variant=name,products=j,gradient_relative_error=relative,KL_absolute_error=delta,TV_absolute_error=abs(tv-ref['TV'])))
        # Production batch volume: 16 worlds x32 states for EACH basket size.
        # Timed copies reuse representative worlds; no cached training outcomes
        # or evaluation TV is used to choose configurations or hyperparameters.
        batches={}
        for j in (2,3):
            r=saved['records'][j];selections=[torch.as_tensor(rng.choice(len(r['stocks']),32,p=r['occupancy'].numpy())) for _ in range(16)]
            batches[j]=collate([r]*16,selections,'cuda')
        optimizer=torch.optim.Adam(actor.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8);samples=[]
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            start=time.perf_counter();actor.zero_grad()
            for j in (2,3):backward(actor,batches[j],32)
            for parameter in actor.parameters():
                if parameter.grad is not None:parameter.grad.mul_(.5)
            if not torch.isfinite(grad(actor)).all():raise RuntimeError('Nonfinite timing-update gradient')
            optimizer.step();torch.cuda.synchronize();samples.append(time.perf_counter()-start)
        #10000 repeat exposures per state, compared with the64-state experiment;
        # equal basket-size quotas mean the larger pool determines step count.
        steps=int(np.ceil(10000*max(spec['training_state_cells'].values())/512));steps=((steps+3)//4)*4
        times.append(dict(variant=name,timed_update_seconds=samples,median_seconds=float(np.median(samples)),max_seconds=max(samples),
                          requested_updates=steps,estimated_hours=steps*float(np.median(samples))/3600,
                          estimated_hours_using_max=steps*max(samples)/3600,
                          mean_exposures_per_state={j:steps*512/n for j,n in spec['training_state_cells'].items()},
                          GPU_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                          caveat='Compute timing from representative repeated worlds; excludes disk/world loading and periodic evaluation, so full runtime may be higher. These are disposable timing updates, not a training run.'))
        del actor,optimizer,batches;torch.cuda.empty_cache()
    result=dict(status='PASS',precision=precision,timing=times,cap_hours=None,training_started=False,
                decision='Report these estimates and wait for owner go-ahead before any training',source_sha256=data.sha(__file__))
    data.dump(data.OUT/'timing_gpu_preflight.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','gpu'),required=True);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with SystemAwake():
        if args.stage=='cpu':cpu()
        else:gpu()
