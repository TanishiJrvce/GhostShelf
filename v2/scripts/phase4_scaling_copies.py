"""Owner-authorized isolated fitting experiments. Production modules unmodified."""
import copy
import json
import hashlib
import math
import time
import numpy as np
import torch
from torch import nn
import phase4_runtime as rt
from phase4_distillation_mechanics import load,group_name,PARENT
from phase4_overfit_sweep_data import prepare,on_device,predictions,policy_loss
from run_phase4_overfit_sweep import evaluate as old_evaluate,grad
from phase4_io import save_torch

OUT=PARENT/'scaling_copies/physical_inputs'


def ranges():
    # Envelopes from independent_world/full_menus, normalize_context,
    # and the computational cover support (including infeasible events).
    # Cover <= (stock_max + quantity_max)/usage_min = 16; feasible <= 8.
    lo=[0,0,math.log1p(1)/4,4*.8/20,.5/4,2/12,math.log(.05/1.2)/4,.999,
        0,0,0,0,0,0,0]+[.7]*3+[0]*9+[0]*5
    hi=[math.log1p(4/.8),1.2,math.log1p(10)/4,30*1.2/20,2/4,4/12,math.log(.3/.8)/4,.999,
        1,.3,1,1,1,1,1]+[1.3]*3+[1]*9+[1]*5
    # Combined trunk + learned linear residual has NO fixed finite range.
    # Latent coordinates retain unit scale and are not physically clamped.
    cover_lo=[0,0,-1,-1];cover_hi=[math.log1p(16),16/17,1,1]
    # For the additive exact-condition route: log waiting time is scaled
    # in units of the maximum physical no-order stock-depletion horizon.
    # Do NOT clamp it at that horizon: soft policies can delay after runout.
    # An analytic soft-Bellman cost-span bound supplies a conservative clamp.
    max_actions=9**3
    max_cost=4*1.3*1.2+1.2+.2*1.3*1.2*4+30*1.2*2
    log_wait_bound=(max_cost+.3*math.log(max_actions))/(1-.999)/.05+math.log(10)
    return dict(G=([None]*64+cover_lo,[None]*64+cover_hi),
        phi=([None]*64+lo+cover_lo*2,[None]*64+hi+cover_hi*2),
        condition=([0,0,0],[1,log_wait_bound,math.log1p(8)]))


class ScaledLinear(nn.Linear):
    def __init__(self,original,bounds,fold=True,units=None):
        super().__init__(original.in_features,original.out_features,bias=original.bias is not None,
                         device=original.weight.device,dtype=original.weight.dtype)
        low=torch.tensor([(-torch.inf if x is None else x) for x in bounds[0]],device=original.weight.device,dtype=original.weight.dtype)
        high=torch.tensor([(torch.inf if x is None else x) for x in bounds[1]],device=original.weight.device,dtype=original.weight.dtype)
        # Context coordinates are computed/stored in FP32; enclose arithmetic
        # rounding of analytic design endpoints, including degenerate beta.
        # Power-of-two units preserve initial multiplication exactly in FP32.
        scale=2.**torch.ceil(torch.log2(torch.maximum(low.abs(),high.abs()).clamp(min=2.**-16)))
        scale=torch.where(torch.isfinite(scale),scale,torch.ones_like(scale))
        if units is not None:scale=torch.tensor(units,device=low.device,dtype=low.dtype)
        low=torch.where(torch.isfinite(low),low-8*torch.finfo(torch.float32).eps*(1+low.abs()),low)
        high=torch.where(torch.isfinite(high),high+8*torch.finfo(torch.float32).eps*(1+high.abs()),high)
        self.register_buffer('low',low);self.register_buffer('high',high);self.register_buffer('scale',scale)
        if fold:
            with torch.no_grad():
                self.weight.copy_(original.weight*scale)
                if self.bias is not None:self.bias.copy_(original.bias)
    def forward(self,x):
        return nn.functional.linear(torch.maximum(torch.minimum(x,self.high),self.low)/self.scale,self.weight,self.bias)


def make(variant):
    actor,state=load(0)
    torch.manual_seed(20261220)
    if variant=='baseline':return actor,state
    bounds=ranges()
    actor.head[0]=ScaledLinear(actor.head[0],bounds['G'])
    actor.phi[0]=ScaledLinear(actor.phi[0],bounds['phi'])
    actor.phi_condition=ScaledLinear(actor.phi_condition,bounds['condition'],units=[1,4,4])
    if variant in ('2b','3','wide2','wide4','deep'):
        actor.head[0].reset_parameters();actor.head[-1].reset_parameters()
        for layer in actor.phi:
            if isinstance(layer,nn.Linear):layer.reset_parameters()
    return actor,state


def architecture():
    actor,state=load(0);data=prepare();f=data['fields'];captured={'G':[],'phi':[]};handles=[]
    handles.append(actor.head[0].register_forward_pre_hook(lambda m,a:captured['G'].append(a[0].detach())))
    handles.append(actor.phi[0].register_forward_pre_hook(lambda m,a:captured['phi'].append(a[0].detach())))
    with torch.no_grad():predictions(actor,data)
    for handle in handles:handle.remove()
    G=captured['G'][0][f['gmask']].double()
    phi=torch.cat([captured['phi'][j][:,j][f['pmask'][:,j]] for j in range(3)]).double()
    def stats(x):
        return [dict(coordinate=i,min=float(c.min()),median=float(c.median()),max=float(c.max()),std=float(c.std(correction=0))) for i,c in enumerate(x.T)]
    input_stats=dict(G=stats(G),phi=stats(phi))
    result=dict(status='COMPLETE',parameter_count=sum(p.numel() for p in actor.parameters()),
        layers={name:str(getattr(actor,name)) for name in ('menu','item','pool','head','phi','condition_item','condition_pool','phi_condition')},
        parameter_groups={g:sum(p.numel() for n,p in actor.named_parameters() if group_name(n)==g) for g in ('shared_trunk','conditioning_inputs','G_head','phi_head')},
        inputs=input_stats,conditioning_input_note='phi_condition is an additive 3->64 linear route before the first phi tanh, not a coordinate of the 104-input phi linear layer.',
        bounds=ranges(),bounds_source='Fixed independent_world/full_menus design and existing normalize_context; no empirical input statistics used for scaling.',
        latent_clamp='No finite design range exists for learned trunk-plus-linear-residual features. They retain unit scale without physical clamping. Only physical input coordinates have design-range clamps.',
        production_changed=False,selection_worlds_used=False)
    # Actual three extra conditioning coordinates, at the same fixed states.
    from phase4_conditioned_runout import at_stock
    b=data['batch'];condition=at_stock(b['world'],b['stock'],b['price']).reshape(-1,3)
    result['conditioning_inputs']=stats(condition.double())
    rt.dump(OUT/'step1_architecture_inputs.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('inputs','bounds')}),flush=True)


@torch.no_grad()
def metrics(actor,data,step):
    result=old_evaluate(actor,data,step);f=data['fields'];collected={};hooks=[]
    for name,sequence in (('G',actor.head),('phi',actor.phi)):
        for i,module in enumerate(sequence):
            if isinstance(module,(nn.Tanh,nn.SiLU)):
                key=f'{name}_{i}';collected[key]=[]
                hooks.append(module.register_forward_pre_hook(lambda m,a,k=key:collected[k].append(a[0].detach())))
    predictions(actor,data)
    for h in hooks:h.remove()
    hidden={}
    for key,values in collected.items():
        if key.startswith('G'):
            x=values[0][f['gmask']]
        else:
            x=torch.cat([values[j][:,j][f['pmask'][:,j]] for j in range(3)])
        module=(actor.head if key.startswith('G') else actor.phi)[int(key.split('_')[1])]
        hidden[key]=dict(activation=type(module).__name__,saturation_fraction=float(((x.tanh().abs()>=.99) if isinstance(module,nn.Tanh) else (x.abs()>6)).double().mean()))
    result['hidden_saturation']=hidden;result['parameter_count']=sum(p.numel() for p in actor.parameters())
    return result


def preflight():
    torch.set_num_threads(1);raw=prepare();original,_=make('baseline');folded,_=make('2a')
    with torch.no_grad():
        a,b=predictions(original,raw),predictions(folded,raw)
        identity=max(float((x-y).abs().max()) for x,y in zip(a,b))
    if identity>1e-12:raise RuntimeError(f'Scaling fold changed initial potentials: {identity}')
    result=dict(status='RUNNING',warm_identity_max_absolute=identity,precision={},timings={})
    for variant in ('2a','2b'):
        cpu,_=make(variant);cpu.zero_grad();cv=policy_loss(cpu,raw,chunk=8);cg=grad(cpu).cpu()
        # A representative CPU optimizer update before any GPU work.
        opt=torch.optim.Adam(cpu.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8)
        start=time.perf_counter();opt.step();result['timings'][variant+'_cpu_step']=time.perf_counter()-start
        gpu,_=make(variant);gpu=gpu.cuda();device_data=on_device(raw,'cuda');gpu.zero_grad()
        gv=policy_loss(gpu,device_data,chunk=64);gg=grad(gpu).cpu();relative=float((gg-cg).norm()/cg.norm())
        if relative>1e-4 or abs(cv-gv)>1e-5*(1+abs(cv)):raise RuntimeError('Scaling copy CPU/GPU precision failed')
        result['precision'][variant]=dict(loss_absolute=abs(cv-gv),gradient_relative=relative)
        opt=torch.optim.Adam(gpu.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8);times=[]
        for _ in range(2):
            start=time.perf_counter();gpu.zero_grad();policy_loss(gpu,device_data,chunk=64);opt.step();torch.cuda.synchronize();times.append(time.perf_counter()-start)
        result['timings'][variant+'_gpu_updates']=times
        del gpu,opt,device_data
    result.update(status='PASS',peak_GPU_MiB=torch.cuda.max_memory_allocated()/2**20,source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest())
    rt.dump(OUT/'step2_preflight.json',result);print(json.dumps(result),flush=True)


def run(variant,lr):
    check=json.loads((OUT/'step2_preflight.json').read_text())
    if check['status']!='PASS' or check['source_sha256']!=hashlib.sha256(open(__file__,'rb').read()).hexdigest():raise RuntimeError('Current CPU/GPU preflight required')
    folder=OUT/f'{variant}_lr{lr:.0e}'
    if (folder/'result.json').exists():raise RuntimeError('Preserve completed experiment')
    actor,state=make(variant);actor=actor.cuda();data=on_device(prepare(),'cuda')
    settings=state['optimizer']['param_groups'][0]
    optimizer=torch.optim.Adam(actor.parameters(),lr=lr,betas=tuple(settings['betas']),eps=settings['eps'])
    config=dict(variant=variant,lr=lr,steps=2000,loss='exact-policy KL only',full_batch=64,gradient_clipping=False,
        target_TV=.02,Adam_betas=settings['betas'],Adam_epsilon=settings['eps'],production_changed=False)
    rt.dump(folder/'configuration.json',config);start=time.perf_counter();rows=[metrics(actor,data,0)];times=[]
    rt.dump(folder/'metrics_000000.json',rows[0])
    for step in range(1,2001):
        tick=time.perf_counter();actor.zero_grad();value=policy_loss(actor,data,chunk=64)
        if not bool(torch.isfinite(grad(actor)).all()):raise RuntimeError('Nonfinite copy gradient')
        optimizer.step();torch.cuda.synchronize();times.append(time.perf_counter()-tick)
        if step%100==0:rt.dump(folder/'progress.json',dict(step=step,seconds=time.perf_counter()-start,loss=value))
        if step in (500,1000,2000):
            row=metrics(actor,data,step);rows.append(row);rt.dump(folder/f'metrics_{step:06d}.json',row)
            save_torch(folder/f'checkpoint_{step:06d}.pt',dict(state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),step=step,configuration=config,torch_rng_state=torch.get_rng_state()))
            print(json.dumps(dict(variant=variant,lr=lr,**row)),flush=True)
    result=dict(status='COMPLETE',configuration=config,metrics=rows,seconds=time.perf_counter()-start,median_update_seconds=float(np.median(times)))
    rt.dump(folder/'result.json',result)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('architecture','preflight','run'),required=True)
    p.add_argument('--variant',default='2a');p.add_argument('--lr',type=float,default=1e-3);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    if args.stage=='architecture':architecture()
    elif args.stage=='preflight':preflight()
    else:run(args.variant,args.lr)
