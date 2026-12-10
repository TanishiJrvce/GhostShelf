"""Conditional copy-only SiLU/width/depth tests after fixed-input scaling.

Choice uses final2000 metrics on the same64 TRAINING states only. No
production result, pilot result or selection-world metric chooses a variant.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import phase4_runtime as rt
from phase4_scaling_copies import OUT,make,metrics,ScaledLinear,ranges
from phase4_overfit_sweep_data import prepare,on_device,policy_loss,predictions
from run_phase4_overfit_sweep import grad
from phase4_io import save_torch
from phase4_menu_economics import local_economics


def final_results(variants):
    result=[]
    for variant in variants:
        for lr in (1e-3,3e-3):
            path=OUT/f'{variant}_lr{lr:.0e}/result.json'
            if not path.exists():raise RuntimeError(f'Required experiment incomplete: {path}')
            r=json.loads(path.read_text());result.append(dict(variant=variant,lr=lr,path=str(path.parent),
                TV=r['metrics'][-1]['mean_TV_network_exact'],parameters=r['metrics'][-1]['parameter_count']))
    return result


def selection():
    rows=final_results(('2a','2b'));best=min(rows,key=lambda r:r['TV'])
    if best['TV']<=.02:raise RuntimeError('Step2 reached target: no activation or width experiments authorized')
    path=OUT/'step3_preregistered_initialization.json'
    result=dict(best_scaling_run=best,initialization=best['variant'],
        source='Final2000 same64 training-state exact TV only',
        warm_start='Same update0 initialization scheme as winning scaling variant; NOT continuation from its trained2000 weights',
        target_TV=.02,selection_worlds_used=False,production_changed=False)
    if path.exists() and json.loads(path.read_text())!=result:raise RuntimeError('Architecture initialization choice changed')
    rt.dump(path,result);return best


def enlarge_first(old,width,bounds):
    dummy=nn.Linear(old.in_features,width,bias=old.bias is not None,dtype=old.weight.dtype)
    result=ScaledLinear(dummy,bounds,fold=False,units=old.scale.detach().cpu().tolist())
    with torch.no_grad():
        result.weight[:old.out_features].copy_(old.weight)
        if old.bias is not None:result.bias[:old.out_features].copy_(old.bias)
    return result


def actor_for(variant):
    choice=selection();actor,state=make(choice['variant'])
    actor.head[1]=nn.SiLU();actor.phi[1]=nn.SiLU();actor.phi[3]=nn.SiLU()
    if variant=='3':return actor,state
    torch.manual_seed(20261221)
    if variant=='deep':
        for name in ('head','phi'):
            seq=getattr(actor,name);width=seq[-1].in_features
            new=nn.Linear(width,width,dtype=seq[-1].weight.dtype)
            with torch.no_grad():new.weight.copy_(torch.eye(width,dtype=new.weight.dtype));new.bias.zero_()
            setattr(actor,name,nn.Sequential(*list(seq)[:-1],new,nn.SiLU(),seq[-1]))
        return actor,state
    width=64*(2 if variant=='wide2' else 4)
    g,p=actor.head,actor.phi;bounds=ranges()
    first=enlarge_first(g[0],width,bounds['G']);last=nn.Linear(width,1,dtype=torch.float64)
    with torch.no_grad():last.weight.zero_();last.weight[:,:64].copy_(g[-1].weight);last.bias.copy_(g[-1].bias)
    actor.head=nn.Sequential(first,nn.SiLU(),last)
    first=enlarge_first(p[0],width,bounds['phi']);middle=nn.Linear(width,width);last=nn.Linear(width,1)
    with torch.no_grad():
        middle.weight[:64].zero_();middle.weight[:64,:64].copy_(p[2].weight);middle.bias[:64].copy_(p[2].bias)
        last.weight.zero_();last.weight[:,:64].copy_(p[-1].weight);last.bias.copy_(p[-1].bias)
    actor.phi=nn.Sequential(first,nn.SiLU(),middle,nn.SiLU(),last)
    condition=enlarge_first(actor.phi_condition,width,bounds['condition'])
    with torch.no_grad():condition.weight[64:].zero_()
    actor.phi_condition=condition
    return actor,state


def measure(actor,data,step):
    result=metrics(actor,data,step)
    result.pop('G_hidden_abs_ge_099_fraction',None) # Tanh-specific legacy name.
    return result


def preflight(variant,raw):
    cpu,state=actor_for(variant);cpu.zero_grad();start=time.perf_counter()
    value=policy_loss(cpu,raw,chunk=8);cg=grad(cpu).cpu();cpu_seconds=time.perf_counter()-start
    if not torch.isfinite(cg).all():raise RuntimeError('CPU copy gradient nonfinite')
    cpu_opt=torch.optim.Adam(cpu.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8);cpu_opt.step()
    # Recreate identical initial weights for the cross-device comparison.
    gpu,_=actor_for(variant);gpu=gpu.cuda();data=on_device(raw,'cuda');gpu.zero_grad()
    torch.cuda.reset_peak_memory_stats();gpu_value=policy_loss(gpu,data,chunk=64);gg=grad(gpu).cpu()
    relative=float((gg-cg).norm()/cg.norm())
    if relative>1e-4 or abs(value-gpu_value)>1e-5*(1+abs(value)):raise RuntimeError('Capacity-copy CPU/GPU precision failed')
    optimizer=torch.optim.Adam(gpu.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8);timings=[]
    for _ in range(2):
        start=time.perf_counter();gpu.zero_grad();policy_loss(gpu,data,chunk=64);optimizer.step();torch.cuda.synchronize();timings.append(time.perf_counter()-start)
    result=dict(status='PASS',variant=variant,CPU_gradient_seconds=cpu_seconds,
        CPU_GPU_loss_error=abs(value-gpu_value),CPU_GPU_gradient_relative=relative,
        timed_GPU_updates=timings,projected_two_runs_minutes=4000*max(timings)/60,
        peak_GPU_MiB=torch.cuda.max_memory_allocated()/2**20,
        parameters=sum(p.numel() for p in gpu.parameters()),
        source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),production_changed=False)
    rt.dump(OUT/f'{variant}_preflight.json',result);print(json.dumps(result),flush=True)


def run(variant,lr,raw):
    folder=OUT/f'{variant}_lr{lr:.0e}'
    if (folder/'result.json').exists():return
    check=json.loads((OUT/f'{variant}_preflight.json').read_text())
    if check['status']!='PASS' or check['source_sha256']!=hashlib.sha256(open(__file__,'rb').read()).hexdigest():raise RuntimeError('Current preflight required')
    actor,state=actor_for(variant);actor=actor.cuda();data=on_device(raw,'cuda')
    optimizer=torch.optim.Adam(actor.parameters(),lr=lr,betas=(.9,.999),eps=1e-8)
    config=dict(variant=variant,lr=lr,steps=2000,loss='exact-policy KL only',full_batch=64,
        gradient_clipping=False,Adam_betas=[.9,.999],Adam_epsilon=1e-8,
        initialization=selection()['variant'],production_changed=False,target_TV=.02,
        layer_structure=dict(G=str(actor.head),phi=str(actor.phi)),
        widening='Old blocks retained; new output connections zero, new hidden units random' if variant.startswith('wide') else None,
        deep_initialization='Identity linear then SiLU; not an exact functional identity' if variant=='deep' else None)
    rt.dump(folder/'configuration.json',config);rows=[measure(actor,data,0)];rt.dump(folder/'metrics_000000.json',rows[0]);times=[];start=time.perf_counter()
    for step in range(1,2001):
        tick=time.perf_counter();actor.zero_grad();loss=policy_loss(actor,data,chunk=64)
        if not torch.isfinite(grad(actor)).all():raise RuntimeError('Capacity-copy gradient nonfinite')
        optimizer.step();torch.cuda.synchronize();times.append(time.perf_counter()-tick)
        if step%100==0:rt.dump(folder/'progress.json',dict(step=step,seconds=time.perf_counter()-start,loss=loss))
        if step in (500,1000,2000):
            row=measure(actor,data,step);rows.append(row);rt.dump(folder/f'metrics_{step:06d}.json',row)
            save_torch(folder/f'checkpoint_{step:06d}.pt',dict(state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),step=step,configuration=config,
                torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state()))
            print(json.dumps(dict(variant=variant,lr=lr,**row)),flush=True)
    rt.dump(folder/'result.json',dict(status='COMPLETE',configuration=config,metrics=rows,seconds=time.perf_counter()-start,median_update_seconds=float(np.median(times))))


@torch.no_grad()
def edge_report(raw):
    choice=selection();entries=[dict(name='tanh_baseline',**choice)]+[dict(name=f'SiLU_lr{r["lr"]:.0e}',**r) for r in final_results(('3',))]
    bounds=ranges();result=[]
    generator=torch.Generator().manual_seed(20261222)
    ids=torch.randint(64,(1000,),generator=generator);b=raw['batch']
    for entry in entries:
        generator.manual_seed(20261223) # Identical physical edge draws for all models.
        actor,_=make(entry['variant']) if entry['variant'] in ('2a','2b') else actor_for('3')
        state=torch.load(Path(entry['path'])/'checkpoint_002000.pt',weights_only=True,map_location='cpu')
        actor.load_state_dict(state['state_dict']);local=local_economics(b['world'],b['stock'],b['price'])
        features=actor.features(b['world'],b['stock'],b['price'],local)
        latent=features[ids,:64];condition=features[ids,64:].reshape(1000,3,3)[:,0]
        outputs=[]
        for beyond in (0.,.1):
            values={}
            for name in ('G','phi'):
                low=torch.tensor(bounds[name][0][64:],dtype=torch.float64);high=torch.tensor(bounds[name][1][64:],dtype=torch.float64)
                signs=torch.randint(2,(1000,len(low)),generator=generator).bool()
                physical=torch.where(signs,high,low)+torch.where(signs,1.,-1.)*beyond*(high-low)
                x=torch.cat((latent.double(),physical),-1)
                if name=='G':
                    anchor=x.clone();anchor[:,-4:]=torch.tensor([0.,0.,0.,1.]);v=(actor.head(x)-actor.head(anchor))*80/81
                else:v=actor.phi[1:](actor.phi[0](x.float())+actor.phi_condition(condition)).double()*80/81
                if not torch.isfinite(v).all():raise RuntimeError('Nonfinite edge output')
                values[name]=float(v.abs().max())
            outputs.append(dict(beyond_fraction=beyond,inputs=1000,max_abs_G=values['G'],max_abs_phi=values['phi']))
        result.append(dict(model=entry['name'],outputs=outputs))
    rt.dump(OUT/'step3_edges.json',dict(status='COMPLETE',rows=result,
        scope='Physical transformed head-input box edges; learned latent and independent-policy conditioning retained from fixed training states. This is a computational head stress test, not a feasible-world extrapolation validation.',
        clamp='Same fixed physical bounds as training; latent coordinates unbounded by design',gate='maximum design K/sigma=80, gate80/81'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('step3','step4'),required=True);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');raw=prepare();selection()
    if args.stage=='step3':variants=('3',)
    else:
        if min(r['TV'] for r in final_results(('3',)))<=.02:raise RuntimeError('Step3 passed; width experiments not authorized')
        variants=('wide2','wide4','deep')
    for variant in variants:
        preflight(variant,raw)
        for lr in (1e-3,3e-3):run(variant,lr,raw)
    if args.stage=='step3':edge_report(raw)
    print(json.dumps(dict(status='COMPLETE',stage=args.stage,results=final_results(variants))),flush=True)


if __name__=='__main__':main()
