"""Nine isolated2000-step runs; no production fix, with measured preflights."""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_distillation_mechanics import PARENT,load
from phase4_overfit_sweep_data import prepare,on_device,predictions,potential_loss,policy_loss,residual_penalty
from phase4_projection_distillation_loss import loss as reference_loss
from phase4_basket import take_world
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=PARENT/'overfit_sweep'
REPORT_STEPS=(0,250,500,1000,2000)


def sources():
    names=('run_phase4_overfit_sweep.py','phase4_overfit_sweep_data.py')
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}


def grad(actor):return torch.cat([(p.grad.detach().double().flatten() if p.grad is not None else torch.zeros(p.numel(),device=p.device,dtype=torch.float64)) for p in actor.parameters()])


def setup(device,lr):
    actor,state=load(0);actor=actor.to(device);settings=state['optimizer']['param_groups'][0]
    optimizer=torch.optim.Adam(actor.parameters(),lr=lr,betas=tuple(settings['betas']),eps=settings['eps'],weight_decay=0,amsgrad=settings['amsgrad'])
    return actor,optimizer,state['configuration']['global_supervised_weight']


def backward(actor,data,mode,weight):
    actor.zero_grad()
    if mode=='policy_kl':
        # Measured GPU headroom allows the full64-state pass, avoiding eight
        # repeated kernel-launch groups. CPU keeps its measured memory chunk.
        return policy_loss(actor,data,chunk=64 if next(actor.parameters()).is_cuda else 8)
    value=weight*potential_loss(actor,data,mode);value.backward();return float(value.detach())


def update(actor,optimizer,data,mode,weight):
    start=time.perf_counter();value=backward(actor,data,mode,weight)
    if not bool(torch.isfinite(grad(actor)).all()):raise RuntimeError('Nonfinite sweep gradient')
    optimizer.step()
    if next(actor.parameters()).is_cuda:torch.cuda.synchronize()
    return dict(loss=value,seconds=time.perf_counter()-start)


@torch.no_grad()
def evaluate(actor,data,step):
    f=data['fields'];hidden=[]
    def collect(module,args,value):hidden.append(value[f['gmask']].detach())
    hook=actor.head[1].register_forward_hook(collect)
    g,p=predictions(actor,data);hook.remove()
    # coupling calls the same head at m then at0; count actual m only.
    near=float((hidden[0].abs()>=.99).double().mean())
    dg=(g-f['gtarget']).square();dp=(p-f['ptarget']).square()
    gmse=(dg*f['gmask']).sum(-1)/f['gmask'].sum(-1)
    pmse=((dp*f['pmask']).sum(-1)/f['pmask'].sum(-1)).mean(-1)
    gw=(dg*f['gprob']).sum(-1);pw=(dp*f['pprob']).sum(-1).mean(-1)
    b=data['batch'];network=[];mass=[]
    for ids in torch.arange(len(g),device=g.device).split(64 if g.is_cuda else 8):
        d=actor.distribution(take_world(b['world'],ids),b['stock'][ids],b['price'][ids])
        logs=actor.log_prob(d,b['actions'][None].expand(len(ids),-1,-1))
        if not bool(torch.isfinite(logs).any(-1).all()):raise RuntimeError('Sweep policy has no feasible basket')
        network.append(logs.softmax(-1));mass.append((logs.exp().sum(-1)-1).abs())
    network=torch.cat(network);mass=torch.cat(mass)
    result=dict(step=step,G_RMSE_sigma=float(gmse.mean().sqrt()),phi_RMSE_sigma=float(pmse.mean().sqrt()),
        G_exact_probability_weighted_RMSE_sigma=float(gw.mean().sqrt()),
        phi_exact_probability_weighted_RMSE_sigma=float(pw.mean().sqrt()),
        mean_TV_network_free=float((network-f['free']).abs().sum(-1).mean()/2),
        mean_TV_network_exact=float((network-b['target']).abs().sum(-1).mean()/2),
        mean_TV_free_exact=float((f['free']-b['target']).abs().sum(-1).mean()/2),
        G_hidden_abs_ge_099_fraction=near,max_native_mass_error=float(mass.max()),
        diagnostic_TV_normalization_only=True)
    return result


def preflight(stage,raw):
    result=dict(status='RUNNING',stage=stage,source=sources(),states=64,production_changed=False)
    if stage=='cpu':
        actor,_,weight=setup('cpu',1e-3);actor.zero_grad();total=0.
        for _,world,target,_,stock,price in raw['rows']:
            value,_=reference_loss(actor,world,stock,price,target)
            (weight*value/64).backward();total+=weight*float(value.detach())/64
        original=grad(actor).clone();batched=backward(actor,raw,'mse',weight)
        relative=float((grad(actor)-original).norm()/original.norm())
        if abs(total-batched)>1e-5 or relative>1e-5:raise RuntimeError('Batched supervised loss/gradient differs from original64-state path')
        delta=torch.tensor([-20.,-10.,-5.,0.,5.,10.,20.],dtype=torch.float64,requires_grad=True)
        derivative=torch.autograd.grad(residual_penalty(delta,'huber10').sum(),delta)[0]
        if not torch.equal(derivative,torch.tensor([-20.,-20.,-10.,0.,10.,20.,20.],dtype=torch.float64)):
            raise RuntimeError('Huber derivative is not the intended clipped-residual derivative')
        result.update(original_vs_batch_loss_error=abs(total-batched),original_vs_batch_gradient_relative_error=relative)
        device='cpu';data=raw
    else:
        cpu=json.loads((OUT/'cpu_preflight.json').read_text())
        if cpu['status']!='PASS' or cpu['source']!=sources():raise RuntimeError('Current CPU preflight required')
        device='cuda';data=on_device(raw,device);checks={};torch.cuda.reset_peak_memory_stats()
        for mode in ('mse','huber10','policy_kl'):
            c,_,weight=setup('cpu',1e-3);a,_,_=setup('cuda',1e-3)
            cv=backward(c,raw,mode,weight);cg=grad(c).cpu()
            gv=backward(a,data,mode,weight);gg=grad(a).cpu()
            relative=float((cg-gg).norm()/cg.norm());absolute=abs(cv-gv)
            if relative>1e-4 or absolute>1e-5*(1+abs(cv)):raise RuntimeError(f'CPU/GPU precision failed for {mode}: {absolute}, {relative}')
            checks[mode]=dict(loss_absolute_error=absolute,gradient_relative_error=relative)
        result['precision']=checks
    timings={}
    for mode in ('mse','huber10','policy_kl'):
        a,opt,weight=setup(device,1e-3)
        timings[mode]=[update(a,opt,data,mode,weight)['seconds'] for _ in range(3)]
    result.update(status='PASS',timings=timings,peak_CPU_MiB=peak_memory_mb(),policy_chunk=64 if device=='cuda' else 8,
        maximum_local_actions=raw['batch']['world']['quantities'].shape[-1],basket_action_columns=len(raw['batch']['actions']))
    if device=='cuda':result.update(peak_GPU_MiB=torch.cuda.max_memory_allocated()/1024**2,peak_GPU_reserved_MiB=torch.cuda.max_memory_reserved()/1024**2)
    rt.dump(OUT/f'{stage}_preflight.json',result);print(json.dumps(result),flush=True)


def run(mode,lr,device,raw):
    for stage in ('cpu',)+(('gpu',) if device=='cuda' else ()):
        check=json.loads((OUT/f'{stage}_preflight.json').read_text())
        if check['status']!='PASS' or check['source']!=sources():raise RuntimeError('Current measured preflight required')
    name=f'{mode}_lr{lr:.0e}';folder=OUT/name
    if (folder/'result.json').exists():raise RuntimeError('Completed sweep run exists; preserve rather than overwrite')
    actor,opt,weight=setup(device,lr);data=on_device(raw,device)
    config=dict(mode=mode,lr=lr,steps=2000,states=64,tied=32,untied=32,
        fixed_sample_sha256=hashlib.sha256((PARENT/'mechanics_diagnostics/fixed_states.json').read_bytes()).hexdigest(),
        global_weight=1. if mode=='policy_kl' else weight,device=device,gradient_clipping=False,
        Adam_betas=[.9,.999],Adam_epsilon=1e-8,fresh_optimizer=True,initial_checkpoint='step_000000.pt',
        objective='Exact policy KL only; no G/phi targets in training' if mode=='policy_kl' else 'Current squared coordinate loss' if mode=='mse' else 'Squared coordinate loss within10sigma, linear tails with clipped residual derivative beyond10sigma',
        source=sources(),production_changed=False,policy_computation_chunk=64 if device=='cuda' else 8)
    rt.dump(folder/'configuration.json',config);rt.dump(folder/'manifest.json',dict(status='RUNNING',step=0))
    start=time.perf_counter();metrics=[evaluate(actor,data,0)];timings=[]
    rt.dump(folder/'metrics_000000.json',metrics[0])
    try:
        for step in range(1,2001):
            detail=update(actor,opt,data,mode,weight);timings.append(detail['seconds'])
            if step%50==0:rt.dump(folder/'progress.json',dict(status='RUNNING',step=step,**detail,elapsed_seconds=time.perf_counter()-start))
            if step in REPORT_STEPS:
                row=evaluate(actor,data,step);metrics.append(row);rt.dump(folder/f'metrics_{step:06d}.json',row)
                save_torch(folder/f'checkpoint_{step:06d}.pt',dict(state_dict=actor.state_dict(),optimizer=opt.state_dict(),step=step,width=actor.width,configuration=config,torch_rng_state=torch.get_rng_state()))
                print(json.dumps(dict(run=name,**row)),flush=True)
        result=dict(status='COMPLETE',configuration=config,metrics=metrics,seconds=time.perf_counter()-start,
            update_median_seconds=float(np.median(timings)),update_max_seconds=max(timings))
        rt.dump(folder/'result.json',result);rt.dump(folder/'manifest.json',dict(status='COMPLETE',step=2000,seconds=result['seconds']))
    except BaseException as error:
        rt.dump(folder/'manifest.json',dict(status='FAILED',step=step,error=str(error)));raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','gpu','run'),required=True)
    p.add_argument('--mode',choices=('mse','huber10','policy_kl'),default='mse');p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');raw=prepare()
    print(json.dumps(dict(stage=args.stage,states=64,maximum_local_actions=raw['batch']['world']['quantities'].shape[-1],basket_columns=len(raw['batch']['actions']))),flush=True)
    if args.stage=='run':run(args.mode,args.lr,args.device,raw)
    else:preflight(args.stage,raw)


if __name__=='__main__':main()
