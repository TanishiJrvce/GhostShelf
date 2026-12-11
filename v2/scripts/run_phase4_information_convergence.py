"""Copy-only64-state A/B experiments: tanh, full-batch KL, cosine10000.

Every pre-update exact TV is measured from the SAME logits used by KL.
Thus best step is tracked at every update without a second decoder pass.
No production, pilot or selection result chooses an architecture/checkpoint.
"""
import argparse
import copy
import hashlib
import json
import math
import time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_information_models import model,VARIANTS
from phase4_copy_keepawake import KeepAwake
from phase4_overfit_sweep_data import prepare,on_device,predictions
from phase4_scaling_copies import metrics
from phase4_basket import take_world
from phase4_distillation_mechanics import PARENT
from phase4_io import save_torch
from run_phase4_overfit_sweep import grad
from run_phase4_sigma_test import peak_memory_mb

OUT=PARENT/'convergence_information'
STEPS=10000
REPORT=(0,1000,2000,5000,10000)


def sources():
    return {name:hashlib.sha256((rt.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in
        ('run_phase4_information_convergence.py','phase4_information_models.py','phase4_copy_keepawake.py','phase4_overfit_sweep_data.py')}


def data():
    result=prepare();result['batch']['world']=dict(result['batch']['world'],copy_state_id=torch.arange(64))
    return result


def rate(step):
    # The first and last optimizer updates use the requested endpoints exactly.
    return 1e-5+.5*(1e-3-1e-5)*(1+math.cos(math.pi*(step-1)/(STEPS-1)))


def optimizer_for(actor):return torch.optim.Adam(actor.parameters(),lr=rate(1),betas=(.9,.999),eps=1e-8)


def backward(actor,dataset,chunk):
    b=dataset['batch'];count=len(b['stock']);loss_value=0.;tv_value=0.
    for ids in torch.arange(count,device=b['stock'].device).split(chunk):
        distribution=actor.distribution(take_world(b['world'],ids),b['stock'][ids],b['price'][ids])
        logs=actor.log_prob(distribution,b['actions'][None].expand(len(ids),-1,-1));target=b['target'][ids]
        if bool(((target>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Copy removes exact teacher support')
        clean=torch.where(torch.isfinite(logs),logs,0)
        loss=(target*(target.clamp(min=torch.finfo(target.dtype).tiny).log()-clean)).sum()/count
        if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite copy KL')
        # Diagnostic normalization is unchanged from the accepted previous sweep.
        tv_value+=float((logs.detach().softmax(-1)-target).abs().sum()/2/count)
        loss.backward();loss_value+=float(loss.detach())
    return loss_value,tv_value


def cpu(raw,awake):
    base,_=model('B2b')
    with torch.no_grad():reference=predictions(base,raw)
    results=[]
    for variant in VARIANTS:
        actor,_=model(variant)
        with torch.no_grad():p=predictions(actor,raw)
        masks=(raw['fields']['gmask'],raw['fields']['pmask'])
        identity=max(float((a-b)[mask].abs().max()) for a,b,mask in zip(p,reference,masks))
        # Expanded GEMM dimensions can change FP32 reduction rounding. Report
        # actual error; never claim bit identity for a larger matrix product.
        if identity>1e-5:raise RuntimeError(f'Copy initialization changed potentials: {variant}, {identity}')
        opt=optimizer_for(actor);start=time.perf_counter();probes=[]
        for step in (1,2):
            actor.zero_grad();loss,tv=backward(actor,raw,8)
            gradient=grad(actor)
            if not bool(torch.isfinite(gradient).all()):raise RuntimeError('Nonfinite CPU gradient')
            detail=dict(step=step,KL=loss,TV_before_update=tv,gradient_norm=float(gradient.norm()))
            if hasattr(actor,'state_embedding'):detail['embedding_gradient_norm']=float(actor.state_embedding.weight.grad.double().norm())
            if variant=='A4':detail['extra_pool_gradient_norm']=float(actor.pool[2].weight.grad[64:].double().norm())
            probes.append(detail);opt.step()
        if variant in ('A1','A2','A3') and probes[-1]['embedding_gradient_norm']==0:raise RuntimeError('State embedding received no gradient after the initial zero-output step')
        if variant=='A4' and probes[-1]['extra_pool_gradient_norm']==0:raise RuntimeError('Expanded trunk has no learning signal')
        results.append(dict(variant=variant,parameters=sum(p.numel() for p in actor.parameters()),
            initial_potential_max_difference=identity,two_CPU_updates_seconds=time.perf_counter()-start,updates=probes,
            dimensions=dict(trunk=actor.width,G_input=actor.head[0].in_features,G_hidden=actor.head[0].out_features,
                phi_input=actor.phi[0].in_features,phi_hidden=actor.phi[0].out_features)))
    result=dict(status='PASS',source=sources(),rows=results,CPU_only=True,peak_CPU_MiB=peak_memory_mb(),keep_awake=awake.record,
        initializer='Same update0-based2b setup, fresh Adam. New feature columns initially zero. New embeddings are identical N(0,1) draws for A1/A2/A3. All hidden activations tanh.',
        fixed_states_sha256=hashlib.sha256((PARENT/'mechanics_diagnostics/fixed_states.json').read_bytes()).hexdigest())
    rt.dump(OUT/'cpu_preflight.json',result);print(json.dumps(result),flush=True)


def gpu(raw,awake):
    check=json.loads((OUT/'cpu_preflight.json').read_text())
    if check['status']!='PASS' or check['source']!=sources():raise RuntimeError('Current CPU check required')
    device_data=on_device(raw,'cuda');rows=[]
    for variant in VARIANTS:
        c,_=model(variant);c.zero_grad();cl,ctv=backward(c,raw,8);cg=grad(c).cpu()
        a,_=model(variant);a=a.cuda();a.zero_grad();torch.cuda.reset_peak_memory_stats()
        gl,gtv=backward(a,device_data,64);gg=grad(a).cpu();relative=float((gg-cg).norm()/cg.norm())
        if relative>1e-4 or abs(gl-cl)>1e-5*(1+abs(cl)) or abs(gtv-ctv)>1e-5:raise RuntimeError(f'{variant} CPU/GPU precision failed')
        opt=optimizer_for(a);timings=[]
        for step in range(2):
            start=time.perf_counter();a.zero_grad();backward(a,device_data,64);opt.step();torch.cuda.synchronize();timings.append(time.perf_counter()-start)
        rows.append(dict(variant=variant,loss_absolute_error=abs(gl-cl),TV_absolute_error=abs(gtv-ctv),gradient_relative_error=relative,
            timed_GPU_updates=timings,median_update_seconds=float(np.median(timings)),max_update_seconds=max(timings),
            peak_GPU_MiB=torch.cuda.max_memory_allocated()/2**20))
        del a,opt,c,cg,gg;torch.cuda.empty_cache()
    result=dict(status='PASS',source=sources(),rows=rows,keep_awake=awake.record,AMP=False,matmul_precision='highest',full_batch=64)
    rt.dump(OUT/'gpu_preflight.json',result);print(json.dumps(result),flush=True)


def snapshot(actor,opt,step,config,tv=None):
    return copy.deepcopy(dict(state_dict=actor.state_dict(),optimizer=opt.state_dict(),step=step,configuration=config,
        schedule=dict(name='cosine',total=STEPS,maximum=1e-3,minimum=1e-5,next_update_lr=rate(min(step+1,STEPS))),
        TV=tv,torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state()))


def run(variant,raw,awake):
    check=json.loads((OUT/'gpu_preflight.json').read_text())
    if check['status']!='PASS' or check['source']!=sources():raise RuntimeError('Current CPU/GPU preflight required')
    folder=OUT/variant
    if (folder/'result.json').exists():raise RuntimeError('Completed copy exists; do not overwrite')
    if (folder/'checkpoint_latest.pt').exists():raise RuntimeError('Incomplete durable copy exists; explicitly resume it, never restart silently')
    actor,_=model(variant);actor=actor.cuda();dataset=on_device(raw,'cuda');opt=optimizer_for(actor)
    config=dict(variant=variant,steps=STEPS,full_batch=64,loss='exact-policy KL only',gradient_clipping=False,
        optimizer='Adam',betas=[.9,.999],epsilon=1e-8,cosine_start=1e-3,cosine_end=1e-5,
        lr_definition='eta(step)=eta_min+0.5*(eta_max-eta_min)*(1+cos(pi*(step-1)/(10000-1)))',
        activation='tanh',source=sources(),production_changed=False,selection_worlds_used=False,
        best_TV='Evaluated from every pre-update training forward at steps0..9999, plus the final10000 forward. No held-out metric chooses it.',
        parameters=sum(p.numel() for p in actor.parameters()),trunk_width=actor.width,
        G_hidden_width=actor.head[0].out_features,phi_hidden_width=actor.phi[0].out_features,
        diagnostic_only=variant in ('A1','A2','A3'))
    rt.dump(folder/'configuration.json',config);rt.dump(folder/'keep_awake.json',awake.record)
    reports=[];times=[];best=float('inf');best_step=None;best_state=None;start=time.perf_counter();folder.mkdir(parents=True,exist_ok=True)
    with (folder/'training.jsonl').open('w',encoding='utf-8') as log:
        for step in range(1,STEPS+1):
            tick=time.perf_counter();actor.zero_grad();loss,tv=backward(actor,dataset,64)
            if not bool(torch.isfinite(grad(actor)).all()):raise RuntimeError('Nonfinite GPU gradient')
            if tv<best:
                best=tv;best_step=step-1;best_state=snapshot(actor,opt,best_step,config,best)
            lr=rate(step)
            for group in opt.param_groups:group['lr']=lr
            opt.step();torch.cuda.synchronize();times.append(time.perf_counter()-tick)
            log.write(json.dumps(dict(step=step,KL_before_update=loss,TV_before_update=tv,lr_used=lr))+'\n')
            if step%100==0:
                log.flush();rt.dump(folder/'progress.json',dict(step=step,seconds=time.perf_counter()-start,KL_before_update=loss,
                    TV_before_update=tv,best_TV=best,best_step=best_step,lr_used=lr))
            if step%500==0:
                state=snapshot(actor,opt,step,config);save_torch(folder/'checkpoint_latest.pt',state)
                save_torch(folder/'checkpoint_best.pt',best_state)
            if step in REPORT:
                row=metrics(actor,dataset,step);reports.append(row);rt.dump(folder/f'metrics_{step:06d}.json',row)
                save_torch(folder/f'checkpoint_{step:06d}.pt',snapshot(actor,opt,step,config,row['mean_TV_network_exact']))
                print(json.dumps(dict(variant=variant,step=step,TV=row['mean_TV_network_exact'],best_TV=best,best_step=best_step)),flush=True)
        final=reports[-1]
        if final['mean_TV_network_exact']<best:
            best=final['mean_TV_network_exact'];best_step=STEPS;best_state=snapshot(actor,opt,STEPS,config,best)
        save_torch(folder/'checkpoint_best.pt',best_state)
    result=dict(status='COMPLETE',configuration=config,reports=reports,best_TV=best,best_step=best_step,
        final_TV=final['mean_TV_network_exact'],seconds=time.perf_counter()-start,
        median_update_seconds=float(np.median(times)),max_update_seconds=max(times),keep_awake=awake.record)
    rt.dump(folder/'result.json',result);print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','gpu','run','remaining'),required=True)
    p.add_argument('--variant',choices=VARIANTS,default='B2b');args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with KeepAwake() as awake:
        raw=data()
        if args.stage=='cpu':cpu(raw,awake)
        elif args.stage=='gpu':gpu(raw,awake)
        elif args.stage=='run':run(args.variant,raw,awake)
        else:
            first=json.loads((OUT/'B2b/result.json').read_text())
            if first['status']!='COMPLETE' or not (OUT/'timing_projection.json').exists():raise RuntimeError('Report the first complete run and total estimate before the remaining runs')
            for variant in VARIANTS[1:]:run(variant,raw,awake)
    rt.dump(OUT/'last_power_request_cleanup.json',awake.record)


if __name__=='__main__':main()
