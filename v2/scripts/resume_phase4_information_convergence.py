"""Resume a copy after external worker termination; original trainer unchanged.

Reuse validated numerical source; verify CPU replay against durable logged
updates. Preserve the original log, use a separate resumed segment. Optimizer,
RNG, cosine position and best checkpoint are restored, never reset.
"""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
import run_phase4_information_convergence as original
from phase4_information_models import model
from phase4_copy_keepawake import KeepAwake
from phase4_overfit_sweep_data import on_device
from phase4_scaling_copies import metrics
from phase4_io import save_torch
from run_phase4_overfit_sweep import grad


def restore(variant,device):
    folder=original.OUT/variant;state=torch.load(folder/'checkpoint_latest.pt',weights_only=True,map_location=device)
    if state['configuration']['source']!=original.sources():raise RuntimeError('Original validated source changed')
    actor,_=model(variant);actor=actor.to(device);actor.load_state_dict(state['state_dict'])
    opt=original.optimizer_for(actor);opt.load_state_dict(state['optimizer'])
    if not opt.state:raise RuntimeError('Resume requires existing Adam state')
    torch.set_rng_state(state['torch_rng_state'].cpu())
    if device=='cuda':torch.cuda.set_rng_state(state['cuda_rng_state'].cpu())
    return actor,opt,state


def logged(folder,step):
    for line in (folder/'training.jsonl').read_text().splitlines():
        try:row=json.loads(line)
        except json.JSONDecodeError:continue
        if row['step']==step:return row
    raise RuntimeError(f'Durable original row missing: {step}')


def cpu(variant,raw):
    actor,opt,state=restore(variant,'cpu');folder=original.OUT/variant;rows=[]
    for step in range(state['step']+1,state['step']+3):
        actor.zero_grad();loss,tv=original.backward(actor,raw,8);reference=logged(folder,step)
        errors=dict(KL=abs(loss-reference['KL_before_update']),TV=abs(tv-reference['TV_before_update']))
        if errors['KL']>1e-5*(1+abs(loss)) or errors['TV']>1e-5:raise RuntimeError(f'CPU checkpoint replay differs: {step}, {errors}')
        if not torch.isfinite(grad(actor)).all():raise RuntimeError('Nonfinite restored CPU gradient')
        lr=original.rate(step)
        for group in opt.param_groups:group['lr']=lr
        opt.step();rows.append(dict(step=step,errors=errors,lr=lr))
    result=dict(status='PASS',restored_step=state['step'],optimizer_reset=False,optimizer_entries=len(opt.state),
        rows=rows,source=original.sources(),resume_source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest())
    rt.dump(folder/'resume_cpu_check.json',result);print(json.dumps(result),flush=True)


def run(variant,raw,awake):
    folder=original.OUT/variant
    if (folder/'result.json').exists():raise RuntimeError('Already complete; do not resume past10000')
    check=json.loads((folder/'resume_cpu_check.json').read_text())
    if check['status']!='PASS' or check['source']!=original.sources() or check['resume_source_sha256']!=hashlib.sha256(open(__file__,'rb').read()).hexdigest():raise RuntimeError('Current CPU replay check required')
    actor,opt,state=restore(variant,'cuda');start_step=state['step'];dataset=on_device(raw,'cuda');config=state['configuration']
    best_state=torch.load(folder/'checkpoint_best.pt',weights_only=True,map_location='cuda');best=best_state['TV'];best_step=best_state['step']
    if best_step>start_step:raise RuntimeError('Best checkpoint is newer than the durable resume checkpoint')
    actor.zero_grad();gl,gtv=original.backward(actor,dataset,64);reference=logged(folder,start_step+1)
    delta=dict(KL=abs(gl-reference['KL_before_update']),TV=abs(gtv-reference['TV_before_update']))
    if delta['KL']>1e-5 or delta['TV']>1e-6:raise RuntimeError('GPU restored forward differs from saved original run')
    manifest=dict(status='RUNNING',restored_step=start_step,optimizer_reset=False,RNG_restored=True,
        cosine_next_lr=original.rate(start_step+1),GPU_replay_error=delta,keep_awake=awake.record,
        original_log_preserved=True,source=original.sources(),resume_source_sha256=check['resume_source_sha256'])
    rt.dump(folder/'resume_manifest.json',manifest);print(json.dumps(manifest),flush=True)
    reports=[json.loads(p.read_text()) for p in sorted(folder.glob('metrics_*.json')) if int(p.stem.split('_')[-1])<=start_step]
    segment=folder/f'training_resume_{start_step:06d}.jsonl'
    if segment.exists():raise RuntimeError('Existing resume segment preserved; choose a new recovery only after inspecting it')
    times=[];start=time.perf_counter()
    with segment.open('w',encoding='utf-8') as log:
        for step in range(start_step+1,original.STEPS+1):
            tick=time.perf_counter();actor.zero_grad();loss,tv=original.backward(actor,dataset,64)
            if not torch.isfinite(grad(actor)).all():raise RuntimeError('Nonfinite resumed gradient')
            if tv<best:best=tv;best_step=step-1;best_state=original.snapshot(actor,opt,best_step,config,best)
            lr=original.rate(step)
            for group in opt.param_groups:group['lr']=lr
            opt.step();torch.cuda.synchronize();times.append(time.perf_counter()-tick)
            log.write(json.dumps(dict(step=step,KL_before_update=loss,TV_before_update=tv,lr_used=lr))+'\n')
            if step%100==0:
                log.flush();rt.dump(folder/'progress.json',dict(step=step,resumed_from=start_step,resume_seconds=time.perf_counter()-start,
                    KL_before_update=loss,TV_before_update=tv,best_TV=best,best_step=best_step,lr_used=lr))
            if step%500==0:
                save_torch(folder/'checkpoint_latest.pt',original.snapshot(actor,opt,step,config));save_torch(folder/'checkpoint_best.pt',best_state)
            if step in original.REPORT:
                row=metrics(actor,dataset,step);reports.append(row);rt.dump(folder/f'metrics_{step:06d}.json',row)
                save_torch(folder/f'checkpoint_{step:06d}.pt',original.snapshot(actor,opt,step,config,row['mean_TV_network_exact']))
                print(json.dumps(dict(variant=variant,step=step,TV=row['mean_TV_network_exact'],best_TV=best,best_step=best_step)),flush=True)
        final=reports[-1]
        if final['mean_TV_network_exact']<best:best=final['mean_TV_network_exact'];best_step=original.STEPS;best_state=original.snapshot(actor,opt,best_step,config,best)
        save_torch(folder/'checkpoint_best.pt',best_state)
    # Original measured segment is retained separately from downtime/replay.
    original_progress=folder/'progress_before_resume.json'
    original_seconds=json.loads(original_progress.read_text()).get('seconds',0.) if original_progress.exists() else 0.
    result=dict(status='COMPLETE',configuration=config,reports=reports,best_TV=best,best_step=best_step,
        final_TV=final['mean_TV_network_exact'],seconds=original_seconds+time.perf_counter()-start,
        resumed_from=start_step,original_segment_seconds=original_seconds,resume_seconds=time.perf_counter()-start,
        timing_note='Original measured segment plus resumed segment; excludes external downtime, includes replayed updates',
        median_update_seconds=float(np.median(times)),max_update_seconds=max(times),keep_awake=awake.record)
    rt.dump(folder/'result.json',result);manifest['status']='COMPLETE';rt.dump(folder/'resume_manifest.json',manifest);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','run'),required=True);p.add_argument('--variant',default='B2b');args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with KeepAwake() as awake:
        raw=original.data()
        if args.stage=='cpu':cpu(args.variant,raw)
        else:run(args.variant,raw,awake)
    rt.dump(original.OUT/'last_resume_power_cleanup.json',awake.record)
