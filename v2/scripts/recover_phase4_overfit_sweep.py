"""Resume isolated sweep after a Windows progress-file sharing violation.

Training/update/evaluation functions and sources remain unchanged. Retry
transient atomic metadata replacement only; never skip a failed write.
"""
import argparse
import json
import os
import shutil
import time
import uuid
from pathlib import Path
import torch
import phase4_runtime as rt
from run_phase4_overfit_sweep import OUT,REPORT_STEPS,sources,setup,update,evaluate,run
from phase4_overfit_sweep_data import prepare,on_device
from phase4_io import save_torch


def durable_metadata(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    with pending.open('w',encoding='utf-8') as f:
        f.write(json.dumps(value,indent=2,allow_nan=False));f.flush();os.fsync(f.fileno())
    for attempt in range(101):
        try:os.replace(pending,path);return
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33) or attempt==100:raise
            time.sleep(.05)


def checkpoint(folder):
    paths=sorted(folder.glob('checkpoint_*.pt'))
    if not paths:raise RuntimeError('No durable checkpoint to resume')
    state=torch.load(paths[-1],weights_only=True,map_location='cpu')
    if state['configuration']['source']!=sources():raise RuntimeError('Numerical source changed')
    return paths[-1],state


def resume(mode,lr,raw):
    folder=OUT/f'{mode}_lr{lr:.0e}';path,state=checkpoint(folder);config=state['configuration']
    if config['mode']!=mode or config['lr']!=lr:raise RuntimeError('Case mismatch')
    for name in ('manifest.json','progress.json'):
        dest=folder/(name+'.before_IO_resume')
        if not dest.exists():shutil.copy2(folder/name,dest)
    actor,opt,weight=setup('cuda',lr);actor.load_state_dict(state['state_dict']);opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng_state'])
    data=on_device(raw,'cuda');first=state['step']
    metrics=[json.loads((folder/f'metrics_{step:06d}.json').read_text()) for step in REPORT_STEPS if step<=first]
    prior=json.loads((folder/'progress.json.before_IO_resume').read_text()).get('elapsed_seconds',0)
    start=time.perf_counter();timings=[]
    rt.dump(folder/'resume_record.json',dict(checkpoint=str(path),step=first,optimizer_resumed=True,
        RNG_resumed=True,numerical_source_unchanged=True,reason='WinError5 replacing a live progress JSON; file not read-only; concurrent backup was reading live metadata',
        logging_only_retry=True))
    for step in range(first+1,2001):
        detail=update(actor,opt,data,mode,weight);timings.append(detail['seconds'])
        if step%50==0:rt.dump(folder/'progress.json',dict(status='RUNNING',step=step,**detail,elapsed_seconds=prior+time.perf_counter()-start))
        if step in REPORT_STEPS:
            row=evaluate(actor,data,step);metrics.append(row);rt.dump(folder/f'metrics_{step:06d}.json',row)
            save_torch(folder/f'checkpoint_{step:06d}.pt',dict(state_dict=actor.state_dict(),optimizer=opt.state_dict(),step=step,
                width=actor.width,configuration=config,torch_rng_state=torch.get_rng_state()))
            print(json.dumps(dict(run=folder.name,**row)),flush=True)
    import numpy as np
    result=dict(status='COMPLETE',configuration=config,metrics=metrics,seconds=prior+time.perf_counter()-start,
        update_median_seconds=float(np.median(timings)),update_max_seconds=max(timings),
        resumed_from=first,lost_uncheckpointed_updates_replayed=50,IO_failure_preserved=True)
    rt.dump(folder/'result.json',result);rt.dump(folder/'manifest.json',dict(status='COMPLETE',step=2000,seconds=result['seconds'],resumed_from=first))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','run'),required=True);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');rt.dump=durable_metadata
    raw=prepare()
    if args.stage=='cpu':
        path,state=checkpoint(OUT/'policy_kl_lr1e-03');actor,opt,weight=setup('cpu',1e-3)
        actor.load_state_dict(state['state_dict']);opt.load_state_dict(state['optimizer']);count=len(opt.state)
        detail=update(actor,opt,raw,'policy_kl',weight)
        if not all(bool(torch.isfinite(p).all()) for p in actor.parameters()):raise RuntimeError('Resume CPU check failed')
        result=dict(status='PASS',resumed_checkpoint=str(path),optimizer_entries=count,step_before=state['step'],
            optimizer_step_count_after=float(next(iter(opt.state.values()))['step']),detail=detail,production_changed=False)
        rt.dump(OUT/'resume_cpu_check.json',result);print(json.dumps(result),flush=True);return
    if json.loads((OUT/'resume_cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Resume CPU check required')
    design=json.loads((OUT/'timing_plan.json').read_text());completed=[]
    manifest=dict(status='RUNNING',completed=completed,planned=design['cases'],production_changed=False,metadata_retry_only=True)
    try:
        for mode,lr in design['cases']:
            folder=OUT/f'{mode}_lr{lr:.0e}';manifest['current']=folder.name
            rt.dump(OUT/'sweep_manifest.json',manifest)
            if not (folder/'result.json').exists():
                if (folder/'configuration.json').exists():resume(mode,lr,raw)
                else:run(mode,lr,'cuda',raw)
            completed.append(folder.name);manifest['completed']=list(completed)
            rt.dump(OUT/'sweep_manifest.json',manifest);torch.cuda.empty_cache()
        manifest['status']='COMPLETE'
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(OUT/'sweep_manifest.json',manifest)


if __name__=='__main__':main()
