"""Prepared three-term trainer core. No CLI training launch is provided.

Exact-teacher policy KL, matched-member conditional KL, terminal posterior KL.
The likelihood/filter adjoint stays float64 on CPU; neural VJPs are chunked on
the selected device. This is the same chain rule as the production replay.
"""
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np
import torch
from phase4_basket import take_world
from phase4_history_batches import collate,log_probabilities
from phase4_posterior_supervision import subset_histories,posterior_kl
from phase4_observed_history import query_logs,score_observations

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
DATA=ROOT/'results/p4/generalisation_copies'


@lru_cache(maxsize=4)
def grid(seed,j):
    return torch.load(DATA/f'policies/training_{j}_{seed}.pt',map_location='cpu',weights_only=True,mmap=True)


def select_batch(spec,rng):
    rows=[]
    for j in (2,3):
        eligible=[r for r in spec['training'] if r['products']==j]
        chosen=rng.choice(len(eligible),14,replace=False);records=[];selections=[];importance=[];pairs=[];identities=[]
        for position,index in enumerate(chosen):
            row=eligible[int(index)];g=grid(row['seed'],j);nu,nk=map(len,g['coordinates'])
            if position==0:
                u=int(rng.integers(nu));k=int(rng.integers(nk-1));ids=[u*nk+k,u*nk+k+1];mode='K_plus_0.5'
            elif position==1:
                u=int(rng.integers(nu-1));k=int(rng.integers(nk));ids=[u*nk+k,(u+1)*nk+k];mode='usage_plus_0.5'
            else:ids=[int(rng.integers(len(g['records'])))];mode='single'
            selected=[g['records'][i] for i in ids];sampling=torch.stack([r['occupancy'] for r in selected]).mean(0)
            state_ids=torch.tensor(rng.choice(len(sampling),32,p=sampling.numpy()),dtype=torch.long)
            if len(ids)==2:pairs.append((len(records),len(records)+1,mode))
            for ci,r in zip(ids,selected):
                records.append(r);selections.append(state_ids);importance.append(r['occupancy'][state_ids]/sampling[state_ids])
                identities.append(dict(seed=row['seed'],products=j,candidate=ci,mode=mode,states=state_ids.tolist()))
        rows.append(dict(products=j,records=records,selections=selections,importance=importance,pairs=pairs,identities=identities))
    return rows


def zeros(actor):return [torch.zeros_like(p) for p in actor.parameters()]
def snapshot(actor):return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in actor.parameters()]
def norm(g):return sum(float(v.detach().double().square().sum()) for v in g)**.5


def collate_conditioned(records,selections,device):
    # The exact-conditioning table has its stock axis at -2; align it with
    # the base-value grid. Padding is outside each product's physical capacity
    # and never changes a feasible conditioning lookup or an action mask.
    maximum=max(r['world']['base_values'].shape[-1] for r in records);prepared=[]
    for r in records:
        world=dict(r['world']);table=world['single_conditions']
        world['single_conditions']=torch.nn.functional.pad(table,(0,0,0,maximum-table.shape[-2]))
        prepared.append(dict(r,world=world))
    return collate(prepared,selections,device)


def policy_components(actor,batches,device,chunk=4,throttle=None):
    pp=zeros(actor);mm=zeros(actor);losses=[];pair_losses=[]
    parameters=list(actor.parameters())
    for raw in batches:
        b=collate_conditioned(raw['records'],raw['selections'],device)
        pieces=[]
        with torch.no_grad():
            for ids in torch.arange(len(b['stock']),device=device).split(chunk):
                tick=time.perf_counter();d=actor.distribution(take_world(b['world'],ids),b['stock'][ids],b['price'][ids])
                pieces.append(actor.log_prob(d,b['actions'][None].expand(len(ids),-1,-1)).detach())
                if throttle:throttle(tick)
        logs=torch.cat(pieces)
        logs.requires_grad_();target=b['target'];clean=torch.where(torch.isfinite(logs),logs,0)
        if ((target>0)&~torch.isfinite(logs)).any():raise RuntimeError('Positive teacher policy support lost')
        exact_logs=target.clamp(min=torch.finfo(target.dtype).tiny).log()
        policy=((target*(exact_logs-clean)).sum(-1)*torch.cat(raw['importance']).to(device)).mean()/2
        ratios=[]
        for first,second,mode in raw['pairs']:
            p=torch.stack([target[first*32:(first+1)*32],target[second*32:(second+1)*32]])
            q=torch.stack([logs[first*32:(first+1)*32],logs[second*32:(second+1)*32]])
            mass=p.sum(0);truth=torch.where(mass[None]>0,p/mass[None].clamp(min=torch.finfo(p.dtype).tiny),0)
            possible=torch.isfinite(q).any(0,keepdim=True);safe=torch.where(possible,q,0)
            predicted=safe-torch.logsumexp(safe,0,keepdim=True);predicted=torch.where(torch.isfinite(predicted),predicted,0)
            ratios.append((mass*.5*(truth*(truth.clamp(min=torch.finfo(p.dtype).tiny).log()-predicted)).sum(0)).sum(-1).mean())
        pair=torch.stack(ratios).mean()/2
        gp=torch.autograd.grad(policy,logs,retain_graph=True)[0];gm=torch.autograd.grad(pair,logs)[0]
        losses.append(float(policy.detach()));pair_losses.append(float(pair.detach()))
        for ids in torch.arange(len(logs),device=device).split(chunk):
            tick=time.perf_counter();d=actor.distribution(take_world(b['world'],ids),b['stock'][ids],b['price'][ids])
            value=actor.log_prob(d,b['actions'][None].expand(len(ids),-1,-1));value=torch.where(torch.isfinite(value),value,0)
            a=torch.autograd.grad(value,parameters,gp[ids],retain_graph=True,allow_unused=True)
            c=torch.autograd.grad(value,parameters,gm[ids],allow_unused=True)
            for dest,pgrad,mgrad,mdest in zip(pp,a,c,mm):
                if pgrad is not None:dest.add_(pgrad)
                if mgrad is not None:mdest.add_(mgrad)
            if throttle:throttle(tick)
        del b,logs,gp,gm
    return dict(policy=pp,matched_pair=mm),dict(policy=sum(losses),matched_pair=sum(pair_losses))


def select_histories(index,rng,j):
    eligible=[p for key,p in index.items() if int(key.split('_')[0])==j]
    chosen=rng.choice(len(eligible),1 if j==2 else 2,replace=False);groups=[]
    for i in chosen:
        g=torch.load(eligible[int(i)],map_location='cpu',weights_only=True,mmap=True)
        if g['histories']!=8:raise RuntimeError('Production full-history pool count changed')
        selected=subset_histories(g,[int(rng.integers(8))])
        from phase4_conditioned_runout import single_conditions
        for r in selected['records']:single_conditions(r['world'])
        groups.append(selected)
    return groups


def posterior_component(actor,groups,j,device,chunk=4,throttle=None):
    actor.zero_grad();total=0.
    for group in groups:
        leaves=[];values=[];weight=(1. if j==2 else 2.)/len(groups)
        for r in group['records']:
            # Neural scoring on device; float64 filter and its exact adjoint on
            # CPU avoid competing with the resident head4 GPU stock tables.
            if throttle:
                pieces=[];plan=r['plan']
                with torch.no_grad():
                    for first in range(0,plan['query_count'],chunk):
                        tick=time.perf_counter();ids=torch.arange(first,min(first+chunk,plan['query_count']))
                        sub=dict(plan,query_stock=plan['query_stock'][ids],query_price=plan['query_price'][ids],query_quantities=plan['query_quantities'][ids],query_count=len(ids))
                        pieces.append(query_logs(actor,r['world'],sub,device,chunk).detach().cpu());throttle(tick)
                scores=torch.cat(pieces) if pieces else torch.empty(0,dtype=torch.float64)
            else:
                with torch.no_grad():scores=query_logs(actor,r['world'],r['plan'],device,chunk).detach().cpu()
            leaf=scores.requires_grad_();leaves.append(leaf)
            values.append(score_observations(leaf,r['plan'],prefixes=(156,))[0])
        exact=torch.stack([r['exact'][156][0] for r in group['records']],-1).double()
        neural=torch.stack(values,-1);loss,_=posterior_kl(exact,neural,group.get('inference_log_prior'))
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite posterior component')
        (loss*weight).backward();total+=float(loss.detach())*weight
        for r,leaf in zip(group['records'],leaves):
            plan=r['plan'];world={k:v.to(device) for k,v in r['world'].items()}
            for first in range(0,len(leaf),chunk):
                tick=time.perf_counter();ids=torch.arange(first,min(first+chunk,len(leaf)))
                sub=dict(plan,query_stock=plan['query_stock'][ids],query_price=plan['query_price'][ids],query_quantities=plan['query_quantities'][ids],query_count=len(ids))
                query_logs(actor,world,sub,device,chunk,gradient=leaf.grad[ids].to(device))
                if throttle:throttle(tick)
    return snapshot(actor),total


def apply(actor,opt,components,weights):
    # No clipping, thresholding or projection is applied to any component or
    # their sum. Opposing directions are logged separately, not hidden.
    for i,p in enumerate(actor.parameters()):p.grad=sum(weights[name]*g[i] for name,g in components.items())
    if not all(torch.isfinite(p.grad).all() for p in actor.parameters()):raise RuntimeError('Nonfinite combined gradient')
    opt.step();actor.zero_grad()


def checkpoint(actor,opt,rng,weights,step):
    return dict(state_dict=actor.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if next(actor.parameters()).is_cuda else [],weights=weights,step=step,
                training_authorized=False,clipping=False)
