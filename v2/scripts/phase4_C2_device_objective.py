"""Device-selectable, streamed C2 objectives for disposable GPU preflight.

One history per distinct world; only the current world's plans are materialized.
The full candidate grid and exact float64 hidden-stock filter are retained.
"""
import json
import time
import numpy as np
import torch
import phase4_head4_full_objective as core
import measure_phase4_C2_grouping as added
from preflight_phase4_head4_full_objective import actor
from phase4_fp64_copy import Float64Head4,double_world
from phase4_observed_history import query_logs,score_observations
from phase4_posterior_supervision import posterior_kl

SEED=20270405


def make_actor(path,device):
    a=actor('cpu')
    if path=='full_fp64':a=Float64Head4(a)
    elif path!='existing_mixed':raise ValueError('Unrecognized confirmed precision path')
    return a.to(device)


def selected_worlds(index,rng,j,h):
    rows=sorted((k,p) for k,p in index.items() if int(k.split('_')[0])==j)
    # H8 andH16 use the same16-world draw; the first8 match exactly.
    chosen=rng.choice(len(rows),16,replace=False);ids=rng.integers(8,size=16)
    return [dict(seed=int(rows[int(i)][0].split('_')[1]),path=rows[int(i)][1],history=int(hh),products=j) for i,hh in zip(chosen[:h],ids[:h])]


def conditioned_records(batch,path):
    if path!='full_fp64':return batch
    return [dict(b,records=[dict(r,world=double_world(r['world'],'cpu')) for r in b['records']]) for b in batch]


def posterior_stream(a,selections,j,device,path):
    a.zero_grad();total=0.;details=[]
    for row in selections:
        g=added.group(row,[row['history']]);leaves=[];values=[]
        for r in g['records']:
            w=double_world(r['world'],'cpu') if path=='full_fp64' else r['world']
            with torch.no_grad():v=query_logs(a,w,r['plan'],device,4).detach().cpu()
            leaf=v.requires_grad_();leaves.append(leaf);values.append(score_observations(leaf,r['plan'],prefixes=(156,))[0])
        exact=torch.stack([r['exact'][156][0] for r in g['records']],-1).double();neural=torch.stack(values,-1)
        loss,per=posterior_kl(exact,neural,g.get('inference_log_prior'));weight=(1. if j==2 else 2.)/len(selections)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite posterior objective')
        (loss*weight).backward();total+=float(loss.detach())*weight
        nu,nk=map(len,g['coordinates']);ks=torch.tensor(g['coordinates'][1],dtype=torch.float64)
        curve=torch.logsumexp(exact[0].reshape(nu,nk),0)-np.log(nu);p=curve.softmax(0);mean=p@ks;sd=((p*(ks-mean).square()).sum()).sqrt();cdf=p.cumsum(0)
        interval=[float(ks[(cdf>=q).long().argmax()]) for q in (.05,.95)];finite=curve.isfinite()
        details.append(dict(seed=row['seed'],products=j,history=row['history'],true_K=float(g['truth'][1]),posterior_KL=float(per[0].detach()),
            exact_K_curve_range=float(curve[finite].max()-curve[finite].min()),exact_K_posterior_SD=float(sd),
            exact_SD_over_prior_SD=float(sd/ks.std(correction=0)),exact_interval90=interval,prior_span=float(ks[-1]-ks[0])))
        for r,leaf in zip(g['records'],leaves):
            w=double_world(r['world'],'cpu') if path=='full_fp64' else r['world']
            query_logs(a,w,r['plan'],device,4,gradient=leaf.grad.to(device))
    return core.snapshot(a),total,details


def compute(a,spec,index,step,plan,device,path,h_override=None):
    rng=np.random.default_rng(SEED+step);j=2+step%2;h=h_override or plan['history_settings'][str(j)]['histories'];tick=time.perf_counter()
    master=added.master_batch(spec,rng);batch=conditioned_records(added.variant(master,plan['pair_variant']),path)
    loading=time.perf_counter()-tick;pt=time.perf_counter();g,loss=core.policy_components(a,batch,device,4)
    if device=='cuda':torch.cuda.synchronize()
    policy_seconds=time.perf_counter()-pt;examples=sum(len(b['records'])*32 for b in batch);del batch,master
    selections=selected_worlds(index,rng,j,h);ht=time.perf_counter()
    pg,pl,details=posterior_stream(a,selections,j,device,path);g['posterior']=pg;loss['posterior']=pl
    if device=='cuda':torch.cuda.synchronize()
    if not np.isfinite(list(loss.values())).all():raise RuntimeError('Nonfinite objective component')
    return g,loss,dict(products=j,histories=h,grouping='distinct_worlds',history_worlds=[r['seed'] for r in selections],posterior_details=details,
        policy_examples=examples,loading_seconds=loading,
        policy_transfer_and_forward_backward_seconds=policy_seconds,posterior_filter_and_replay_seconds=time.perf_counter()-ht,
        compute_seconds=time.perf_counter()-tick,batch_seed=SEED+step,numpy_rng_end=rng.bit_generator.state,
        full_grids_and_horizons_retained=True,precision_path=path)
