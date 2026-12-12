"""Twenty-update disposable copies only. No production training launch mode."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
import phase4_head4_full_objective as core
from phase4_information_models import model
from phase4_background_budget import register
from phase4_head4_engine import group_name
from prepare_phase4_generalisation import dump
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb
from diagnose_phase4_fresh_recovery15000 import setup,sha

OUT=core.RUN/'followup_ABC/C'
SEED=20270123
CHUNK=4


def source():return {n:sha(core.ROOT/'scripts'/n) for n in ('phase4_head4_full_objective.py','preflight_phase4_head4_full_objective.py','phase4_posterior_supervision.py','phase4_observed_history.py')}
def nvidia():return float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])


class PacedGPU:
    def __init__(self):self.active_seconds=0.;self.pause_seconds=0.;self.chunks=0
    def __call__(self,tick):
        torch.cuda.synchronize();dt=time.perf_counter()-tick;self.active_seconds+=dt
        # At most3% duty from this context; shared timing is provisional. This
        # is diagnostic scheduling, not a change to gradient/batch mathematics.
        delay=dt*(1/.03-1);time.sleep(delay);self.pause_seconds+=delay;self.chunks+=1


def actor(device):
    path=core.RUN/'checkpoints/step_015000.pt';state=torch.load(path,map_location='cpu',weights_only=True)
    a=model('Bhead4')[0];a.load_state_dict(state['state_dict']);return a.to(device)


def compute(a,spec,index,step,device,pace=None):
    rng=np.random.default_rng(SEED+step);batch=core.select_batch(spec,rng)
    components,loss=core.policy_components(a,batch,device,CHUNK,pace)
    j=2 if step%2==0 else 3;groups=core.select_histories(index,rng,j)
    hist,value=core.posterior_component(a,groups,j,device,CHUNK,pace);components['posterior']=hist;loss['posterior']=value
    detail=dict(history_products=j,history_worlds=[g['seed'] for g in groups],histories_per_world=1,weeks=156,
                policy_worlds=32,matched_worlds=8,policy_examples=1024,
                policy_identities=[v for b in batch for v in b['identities']])
    return components,loss,detail


def gradient_metrics(a,components,weights):
    result={}
    for key,g in components.items():
        by={}
        for (name,p),v in zip(a.named_parameters(),g):by[group_name(name)]=by.get(group_name(name),0.)+float(v.double().square().sum())
        result[key]=dict(raw_norm=core.norm(g),weight=weights[key],weighted_norm=weights[key]*core.norm(g),groups={k:v**.5 for k,v in by.items()})
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','gpu'),required=True);p.add_argument('--one-update-check',action='store_true');p.add_argument('--unshared-retime',action='store_true');args=p.parse_args();setup();register('full_objective_'+args.stage);OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads((core.DATA/'inventory.json').read_text());index=json.loads((core.RUN/'aligned_training_tv/full_history_index.json').read_text());device='cpu' if args.stage=='cpu' else 'cuda'
    manifest=dict(stage=args.stage,source=source(),initial_checkpoint_sha256=sha(core.RUN/'checkpoints/step_015000.pt'),preflight_only=True,training_authorized=False,steps=20,
        clipping=False,policy_worlds=32,states_per_world=32,matched_worlds=8,chunk=CHUNK,
        history_schedule='J2:one world/one history; J3:two worlds/one history each averaged at2x; alternate sizes; all156 weeks',seed=SEED)
    pace=None
    if device=='cuda':
        cpu=json.loads((OUT/'cpu_preflight.json').read_text())
        if cpu['status']!='PASS' or cpu['manifest']['source']!=source():raise RuntimeError('Matching completed20-update CPU preflight required')
        if args.unshared_retime and json.loads((core.RUN/'manifest.json').read_text())['status']!='COMPLETE':raise RuntimeError('Unshared retiming waits for completed head4 run')
        initial=nvidia();torch.cuda.init();with_context=nvidia();remaining=5800-with_context-64
        if remaining<=0:raise RuntimeError(f'No shared-GPU memory margin: {with_context}MiB already used')
        torch.cuda.set_per_process_memory_fraction(remaining*1024**2/torch.cuda.get_device_properties(0).total_memory)
        manifest.update(shared_GPU_memory_before=initial,after_context=with_context,allocation_cap_MiB=remaining,
                        combined_limit_MiB=5800,timing_provisional=True,unshared_retiming_required_before_launch=True)
        manifest['timing_provisional']=not args.unshared_retime
        pace=None if args.unshared_retime else PacedGPU()
    a=actor(device);weights_path=OUT/'component_weights.json'
    if device=='cpu':
        calibration=[]
        for step in (0,1):
            g,l,d=compute(a,spec,index,step,device);calibration.append({k:core.norm(v) for k,v in g.items()});del g
        rms={k:float(np.sqrt(np.mean([c[k]**2 for c in calibration]))) for k in calibration[0]}
        if min(rms.values())<=0 or not np.isfinite(list(rms.values())).all():raise RuntimeError('Zero/nonfinite component gradient: cannot calibrate equal initial norms')
        weights={k:rms['policy']/v for k,v in rms.items()}
        dump(weights_path,dict(status='FIXED_BEFORE_COPY_UPDATES',weights=weights,initial_component_RMS_norms=rms,
           weighted_RMS_norms={k:weights[k]*v for k,v in rms.items()},calibration_batches=[0,1],
           initial_checkpoint=15000,unchanged_during_preflight=True,valid_for_future_training=False,
           reason='Future launch requires owner-approved initialization and repeat calibration at that initialization'))
    else:weights=json.loads(weights_path.read_text())['weights']
    opt=torch.optim.Adam(a.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8);rng=np.random.default_rng(SEED);steps=[]
    target=1 if args.one_update_check else 20
    for step in range(target):
        started=time.perf_counter();g,loss,detail=compute(a,spec,index,step,device,pace);metrics=gradient_metrics(a,g,weights)
        arrays={key:torch.cat([v.detach().cpu().double().flatten() for v in vec]).numpy() for key,vec in g.items()}
        if device=='cuda':
            with np.load(OUT/f'cpu_gradients_{step:02d}.npz',allow_pickle=False) as z:
                precision={key:dict(relative_L2=float(np.linalg.norm(arrays[key]-z[key])/max(np.linalg.norm(z[key]),np.finfo(float).tiny)),max_absolute=float(abs(arrays[key]-z[key]).max())) for key in arrays}
                masks={str(dtype):np.concatenate([np.full(p.numel(),p.dtype==dtype) for p in a.parameters()]) for dtype in (torch.float32,torch.float64)}
                for key in arrays:
                    precision[key]['by_parameter_dtype']={name:dict(relative_L2=float(np.linalg.norm((arrays[key]-z[key])[mask])/max(np.linalg.norm(z[key][mask]),np.finfo(float).tiny)),max_absolute=float(abs((arrays[key]-z[key])[mask]).max())) for name,mask in masks.items() if mask.any()}
            for key in precision:
                expected=cpu['updates'][step]['loss'][key];precision[key]['loss_absolute']=abs(loss[key]-expected);precision[key]['loss_relative']=abs(loss[key]-expected)/max(abs(expected),np.finfo(float).tiny)
            if max(x['relative_L2'] for x in precision.values())>1e-4:raise RuntimeError(f'CPU/GPU component gradient mismatch: {precision}')
            if max(x['loss_absolute'] for x in precision.values())>1e-5:raise RuntimeError(f'CPU/GPU component loss mismatch: {precision}')
        else:
            with (OUT/f'cpu_gradients_{step:02d}.npz').open('wb') as f:np.savez_compressed(f,**arrays)
            precision=None
        cos={}
        keys=list(arrays)
        for i,key in enumerate(keys):
            for other in keys[i+1:]:cos[key+'__'+other]=float(arrays[key]@arrays[other]/max(np.linalg.norm(arrays[key])*np.linalg.norm(arrays[other]),np.finfo(float).tiny))
        core.apply(a,opt,g,weights)
        row=dict(update=step+1,loss=loss,gradients=metrics,component_cosines=cos,precision=precision,seconds=time.perf_counter()-started,
                 peak_CPU_MiB=peak_memory_mb(),**detail)
        if device=='cuda':
            row.update(peak_GPU_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_GPU_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,combined_GPU_MiB=nvidia(),timing_provisional=not args.unshared_retime,
                       cumulative_pacing_seconds=pace.pause_seconds if pace else 0.)
            if row['combined_GPU_MiB']>5800:raise RuntimeError('Combined GPU memory exceeds5800MiB; preflight only stops')
        steps.append(row);dump(OUT/f'{args.stage}_progress.json',dict(status='RUNNING',updates_done=len(steps),updates_total=target,last_seconds=row['seconds']))
        label='gpu_unshared' if args.unshared_retime else args.stage+'_one_update_check' if args.one_update_check else args.stage+'_20'
        with (OUT/f'{label}_updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    state=core.checkpoint(a,opt,rng,weights,target);save_torch(OUT/f'{label}_disposable_copy.pt',state)
    result=dict(status='PASS',manifest=manifest,weights=weights,updates=steps,median_seconds=float(np.median([s['seconds'] for s in steps])),max_seconds=max(s['seconds'] for s in steps),
         peak_CPU_MiB=max(s['peak_CPU_MiB'] for s in steps),clipping=False,training_started=False,
         no_launch_entry_point=True,timing_provisional=device=='cuda' and not args.unshared_retime,requires_unshared_retiming_before_launch=not args.unshared_retime)
    name='gpu_unshared_timing.json' if args.unshared_retime else f'{args.stage}_one_update_check.json' if args.one_update_check else f'{args.stage}_preflight.json'
    dump(OUT/name,result);print(json.dumps({k:v for k,v in result.items() if k not in ('updates','manifest')}),flush=True)


if __name__=='__main__':main()
