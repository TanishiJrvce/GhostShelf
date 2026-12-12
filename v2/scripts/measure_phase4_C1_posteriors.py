"""C1: fixed-history backend measurement; guard changes are never applied here."""
import argparse
import copy
import json
import time
import numpy as np
import torch
from diagnose_phase4_fresh_recovery15000 import ROOT,RUN,DATA,setup,sha,terminal
from phase4_information_models import model
from phase4_fp64_copy import Float64Head4,double_world
from phase4_observed_history import compile_observations,query_logs,score_observations
from phase4_conditioned_runout import single_conditions
from phase4_basket import take_world
from phase4_background_budget import register
from preflight_phase4_head4_full_objective import nvidia,PacedGPU
from prepare_phase4_generalisation import dump

OUT=RUN/'followup_ABC/C1'


def original():
    a=model('Bhead4')[0];a.load_state_dict(torch.load(RUN/'checkpoints/step_015000.pt',map_location='cpu',weights_only=True)['state_dict'])
    a.eval();return a


def registry():
    rows=[dict(products=j,seed=base+i,history=(i-1)%8) for j,base,ids in
        [(2,830000000,range(1,9)),(3,840000000,[1,2,3,4,5,6,7,14])] for i in ids]
    path=OUT/'manifest.json'
    value=dict(histories=rows,checkpoint=15000,checkpoint_sha256=sha(RUN/'checkpoints/step_015000.pt'),
        mean_K_limit=.01,KL_limit=.001,KL_direction='CPU float64 || GPU float32',initial_stock_prior='Uniform',
        parameter_prior='Uniform joint usage x K; marginalize usage before K comparison',
        guard_changed=False,shared_GPU_timing_provisional=True,full_objective_training_authorized=False,
        sources={s:sha(ROOT/'scripts'/s) for s in ('measure_phase4_C1_posteriors.py','phase4_fp64_copy.py')})
    if path.exists() and json.loads(path.read_text())!=value:raise RuntimeError('C1 immutable measurement manifest changed')
    dump(path,value);return rows


@torch.no_grad()
def dry():
    a=original();b=Float64Head4(a).eval();errors=[]
    for j,seed in ((2,830000001),(3,840000014)):
        grid=torch.load(DATA/f'policies/fresh_{j}_{seed}.pt',map_location='cpu',weights_only=True,mmap=True)
        for ci in (0,4):
            r=grid['records'][ci];single_conditions(r['world']);ids=torch.tensor([0,len(r['stocks'])//2])
            w=double_world(take_world(r['world'],torch.zeros(len(ids),dtype=torch.long)),'cpu')
            tick=time.perf_counter();d=b.distribution(w,r['stocks'][ids].double(),r['prices'][ids]);p=b.log_prob(d,r['actions'][None].expand(len(ids),-1,-1)).exp()
            norm=float(abs(p.sum(-1)-1).max())
            if norm>1e-8 or not torch.isfinite(p).all():raise RuntimeError('FP64 reference policy normalization failed')
            k0=None
            if ci==0:
                base=torch.stack([d['logw'][:,item,r['actions'][:,item]] for item in range(j)],-1).sum(-1).exp()
                k0=float(abs(base-p).max())
                if k0>1e-10:raise RuntimeError('FP64 K0 identity failed')
            errors.append(dict(products=j,seed=seed,candidate=ci,normalization_error=norm,K0_error=k0,seconds=time.perf_counter()-tick))
    identity=max(float((v.double()-b.state_dict()[k]).abs().max()) for k,v in a.state_dict().items() if v.is_floating_point() and torch.isfinite(v).all())
    if identity!=0:raise RuntimeError('FP64 reference changed checkpoint values')
    dump(OUT/'cpu_check.json',dict(status='PASS',checks=errors,checkpoint_value_error=identity,guard_changed=False))


@torch.no_grad()
def scores(a,r,plan,device,fp64,pace=None):
    world=double_world(r['world'],device) if fp64 else {k:v.to(device) for k,v in r['world'].items()}
    pieces=[];active=0.
    for first in range(0,plan['query_count'],4):
        ids=torch.arange(first,min(first+4,plan['query_count']));sub=dict(plan,query_stock=plan['query_stock'][ids],query_price=plan['query_price'][ids],
            query_quantities=plan['query_quantities'][ids],query_count=len(ids))
        if fp64:sub['query_stock']=sub['query_stock'].double()
        tick=time.perf_counter();v=query_logs(a,world,sub,device,4).detach().cpu()
        if device=='cuda':torch.cuda.synchronize()
        active+=time.perf_counter()-tick;pieces.append(v)
        if pace:pace(tick)
    result=torch.cat(pieces) if pieces else torch.empty(0,dtype=torch.float64)
    return terminal(result.numpy(),plan),active


def compare(cpu,gpu,usages,ks):
    if not np.array_equal(np.isfinite(cpu),np.isfinite(gpu)):raise RuntimeError('Backend likelihood support differs')
    c=torch.tensor(cpu).reshape(len(usages),len(ks));g=torch.tensor(gpu).reshape_as(c)
    cm=torch.logsumexp(c,0)-np.log(len(usages));gm=torch.logsumexp(g,0)-np.log(len(usages))
    cp=cm.log_softmax(0);gp=gm.log_softmax(0);positive=cp.isfinite()
    kl=float((cp[positive].exp()*(cp[positive]-gp[positive])).sum());k=torch.tensor(ks)
    return dict(CPU_mean_K=float(cp.exp()@k),GPU_mean_K=float(gp.exp()@k),mean_K_difference=float((gp.exp()-cp.exp())@k),
        KL_CPU_to_GPU=kl,max_joint_loglikelihood_difference=float(abs(c-g)[c.isfinite()].max()),
        max_K_marginal_loglikelihood_difference=float(abs(cm-gm)[cm.isfinite()].max()),
        CPU_K_posterior=cp.exp().tolist(),GPU_K_posterior=gp.exp().tolist())


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');args=p.parse_args();setup();OUT.mkdir(parents=True,exist_ok=True);rows=registry()
    if args.dry_run:dry();return
    if json.loads((OUT/'cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('CPU check required')
    register('C1_precision_measurement');torch.cuda.init();remaining=5800-nvidia()-64
    if remaining<=0:raise RuntimeError('No GPU diagnostic memory margin')
    torch.cuda.set_per_process_memory_fraction(remaining*2**20/torch.cuda.get_device_properties(0).total_memory)
    raw=original();cpu=Float64Head4(raw).eval();gpu=copy.deepcopy(raw).cuda().eval();pace=PacedGPU();results=[]
    # Finish all16 histories before deciding whether an FP64 GPU measurement is needed.
    for mode in ('GPU_float32','GPU_float64'):
        if mode=='GPU_float64':
            if all(abs(r['mean_K_difference'])<=.01 and r['KL_CPU_to_GPU']<=.001 for r in results):break
            del gpu;torch.cuda.empty_cache();gpu=Float64Head4(raw).cuda().eval();results=[]
        for row in rows:
            directory=OUT/f"{row['products']}_{row['seed']}_{row['history']}";directory.mkdir(exist_ok=True)
            g=torch.load(DATA/f"policies/fresh_{row['products']}_{row['seed']}.pt",map_location='cpu',weights_only=True,mmap=True)
            with np.load(RUN/f"background/exact_histories/{row['products']}_{row['seed']}.npz",allow_pickle=False) as z:
                q=z['quantities'][row['history']:row['history']+1];pr=z['prices'][row['history']:row['history']+1];ks=z['K_grid'];usages=z['usage_grid']
            curves=[];cpu_curves=[];cpu_seconds=0.;gpu_seconds=0.
            for ci,r in enumerate(g['records']):
                cache=directory/f'candidate_{ci:03d}_{mode}.npz'
                if cache.exists():
                    with np.load(cache,allow_pickle=False) as z:cc=z['cpu'];gg=z['gpu'];cs=float(z['cpu_seconds']);gs=float(z['gpu_seconds'])
                else:
                    single_conditions(r['world']);plan,e=compile_observations(r,q,pr,prefixes=(156,))
                    if mode=='GPU_float64':
                        with np.load(directory/f'candidate_{ci:03d}_GPU_float32.npz',allow_pickle=False) as z:cc=z['cpu'];cs=float(z['cpu_seconds'])
                    else:cc,cs=scores(cpu,r,plan,'cpu',True)
                    gg,gs=scores(gpu,r,plan,'cuda',mode=='GPU_float64',pace)
                    with cache.with_suffix('.pending').open('wb') as f:np.savez_compressed(f,cpu=cc,gpu=gg,cpu_seconds=np.array(cs),gpu_seconds=np.array(gs))
                    cache.with_suffix('.pending').replace(cache)
                cpu_curves.append(cc);curves.append(gg);cpu_seconds+=cs;gpu_seconds+=gs
                dump(OUT/'progress.json',dict(status='RUNNING',mode=mode,history=row,candidates_done=ci+1,candidates_total=len(g['records']),guard_changed=False))
            result=dict(**row,mode=mode,**compare(np.stack(cpu_curves,-1)[0],np.stack(curves,-1)[0],usages,ks),CPU_active_seconds=cpu_seconds,GPU_active_seconds=gpu_seconds,
                shared_timing_provisional=True,combined_GPU_MiB=nvidia())
            if result['combined_GPU_MiB']>5800:raise RuntimeError('GPU diagnostic exceeded5800MiB')
            dump(directory/f'{mode}.json',result);results.append(result)
        dump(OUT/f'{mode}_summary.json',dict(status='COMPLETE',histories=results,all_mean_differences_le_001=all(abs(r['mean_K_difference'])<=.01 for r in results),
            all_KL_le_0001=all(r['KL_CPU_to_GPU']<=.001 for r in results),guard_changed=False))
    original_results=json.loads((OUT/'GPU_float32_summary.json').read_text())['histories']
    acceptable=all(abs(r['mean_K_difference'])<=.01 and r['KL_CPU_to_GPU']<=.001 for r in original_results)
    dump(OUT/'decision.json',dict(status='COMPLETE',propose_posterior_gradient_limit=.001 if acceptable else None,
        proposed_only=True,guard_changed=False,owner_confirmation_required=True,FP64_GPU_measured=not acceptable,
        note='Posterior fidelity on these16 fixed histories is evidence, not proof of optimizer equivalence or universal precision.'))


if __name__=='__main__':main()
