"""Exact observed-basket scoring over deterministic initial-stock paths.

Compile only physically possible prefix paths. Never prune by model probability
or future observations. Query scores retain full parameter/filter gradients.
Equivalent pack compositions are marginalized by the actor's physical scorer.
"""
import math
import numpy as np
import torch
from phase4_basket import take_world,safe_logsumexp
from phase4_history_paths import stock_paths
from phase4_history_data import reference_from_record

PREFIXES=(1,2,4,13,52,156)


def compile_observations(record,quantities,prices,prefixes=PREFIXES):
    m=reference_from_record(record);old=stock_paths(m,quantities,prices)
    labels,ids=np.unique(m['quantities'],axis=0,return_inverse=True)
    valid=np.zeros((*record['teacher_logs'].shape[:2],len(labels)),bool)
    teacher=record['teacher_logs'].numpy()
    for label in range(len(labels)):valid[:,:,label]=np.isfinite(teacher[:,:,ids==label]).any(-1)
    n,t,s=old.stocks.shape[0],old.stocks.shape[1]-1,old.states
    before=old.stocks[:,:-1].numpy();observed=old.observations.numpy();price=old.prices.numpy()
    alive=(valid[price[:,:,None],before,observed[:,:,None]]&old.supported.numpy()[:,:,None]).cumprod(1).astype(bool)
    query=np.stack((np.broadcast_to(price[:,:,None],(n,t,s)),before,np.broadcast_to(observed[:,:,None],(n,t,s))),-1)
    unique,inverse=np.unique(query[alive],axis=0,return_inverse=True)
    lookup=np.zeros((n,t,s),dtype=np.int32)
    if len(unique)>=np.iinfo(np.int32).max:raise MemoryError('Observation query count exceeds the declared index representation.')
    lookup[alive]=inverse.astype(np.int32)+1
    true_scores=[]
    for r,state,label in unique:
        true_scores.append(np.logaddexp.reduce(teacher[r,state,ids==label]))
    plan=dict(states=s,lookup=torch.as_tensor(lookup),alive=torch.as_tensor(alive),
        destinations={p:old.stocks[:,p].to(torch.int32) for p in prefixes if p<=t},
        query_stock=record['inventory'][torch.as_tensor(unique[:,1],dtype=torch.long)],
        query_price=torch.as_tensor(unique[:,0],dtype=torch.long),
        query_quantities=torch.as_tensor(labels[unique[:,2]],dtype=torch.float64),
        query_count=len(unique),all_initial_paths=n*t*s,physical_step_queries=int(alive.sum()))
    return plan,torch.as_tensor(true_scores,dtype=torch.float64)


def score_observations(scores,plan,prefixes=PREFIXES):
    device=scores.device;lookup=plan['lookup'].to(device).long();alive=plan['alive'].to(device)
    values=torch.cat((scores.new_zeros(1),scores))[lookup].cumsum(1);n,t,s=lookup.shape;saved={}
    for p in sorted(set(prefixes)|{t}):
        if p>t:continue
        mask=alive[:,p-1];exists=mask.any(-1)
        logs=values[:,p-1].masked_fill(~mask,-torch.inf)
        safe=torch.where(exists[:,None],logs,torch.zeros_like(logs));partition=torch.logsumexp(safe,-1)
        score=torch.where(exists,partition-math.log(s),-torch.inf)
        weights=torch.where(exists[:,None],(safe-partition[:,None]).exp(),torch.zeros_like(safe))
        destination=plan['destinations'][p].to(device).long()
        belief=scores.new_zeros((n,s)).scatter_add(1,destination,weights)
        saved[p]=(score,belief)
    return saved[t][0],{p:v for p,v in saved.items() if p in prefixes}


def physical_logs(actor,distribution,quantities):
    if hasattr(actor,'log_physical_prob'):return actor.log_physical_prob(distribution,quantities)
    # Saved sequential comparator: later conditionals depend on physical
    # quantities, never the chosen same-quantity pack composition. Sum each
    # conditional over equivalent compositions and use a physical prefix.
    local=distribution['local']['quantities'];b,j,_=local.shape
    selected=torch.zeros((b,1,0),device=local.device,dtype=torch.long);result=local.new_zeros(b,dtype=torch.float64)
    for item in range(j):
        match=local[:,item]==quantities[:,item,None]
        conditional=actor.conditional(distribution,selected,item)[:,0]
        result=result+safe_logsumexp(conditional.masked_fill(~match,-torch.inf),-1)
        selected=torch.cat((selected,match.long().argmax(-1)[:,None,None]),-1)
    return result


def query_logs(actor,world,plan,device,chunk=128,gradient=None):
    world={k:v.to(device) for k,v in world.items()};pieces=[]
    for ids in torch.arange(plan['query_count'],device=device).split(chunk):
        w=take_world(world,torch.zeros(len(ids),device=device,dtype=torch.long))
        stocks=plan['query_stock'][ids.cpu()].to(device);prices=plan['query_price'][ids.cpu()].to(device)
        q=plan['query_quantities'][ids.cpu()].to(device)
        logs=physical_logs(actor,actor.distribution(w,stocks,prices),q)
        if not bool(torch.isfinite(logs).all()):raise RuntimeError('Actor removes physically possible observed-history support.')
        if gradient is None:pieces.append(logs)
        else:torch.autograd.backward(logs,gradient[ids])
    if gradient is None:return torch.cat(pieces) if pieces else torch.empty(0,device=device,dtype=torch.float64)


def compact_group(group):
    rows=[]
    for record in group['records']:
        plan,exact=compile_observations(record,group['quantities'].numpy(),group['prices'].numpy())
        rows.append(dict(world=record['world'],scenario=record['scenario'],menus=record['menus'],plan=plan,
                         exact=score_observations(exact,plan)[1]))
    return dict(records=rows,grid=group['grid'],coordinates=group['coordinates'],truth=group['truth'],
                seed=group['seed'],products=group['products'],histories=len(group['quantities']))
