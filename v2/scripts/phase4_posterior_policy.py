"""Unchanged policy objective with actual per-basket scalar telemetry.

Copied from the preserved policy_loss implementation; only telemetry differs.
The CPU check compares losses, full parameter gradients and RNG consumption.
"""
import numpy as np
import torch
from phase4_basket import take_world
from phase4_history_batches import collate,log_probabilities

def policy_loss_logged(actor,pool,rng,device,states=32,chunk=128,fixture=False):
    stats=[];by_products={};pairs_total=0;worlds=0
    for j in (2,3):
        n_pairs=1 if fixture else 2;n_single=1 if fixture else 12
        if len(pool[j])<n_pairs+n_single:raise ValueError('Not enough distinct world pairs for the declared batch.')
        records=[];selections=[];importance=[];pair_rows=[]
        for position,index in enumerate(rng.choice(len(pool[j]),n_pairs+n_single,replace=False)):
            chosen=pool[j][int(index)]['records']
            matched=position<n_pairs
            if not matched:chosen=[chosen[int(rng.integers(2))]]
            sampling=torch.stack([r['occupancy'] for r in chosen]).mean(0)
            ids=torch.as_tensor(rng.choice(len(sampling),states,p=sampling.numpy()),dtype=torch.long)
            if matched:pair_rows.append((len(records),len(records)+1));pairs_total+=2
            for record in chosen:
                records.append(record);selections.append(ids);importance.append(record['occupancy'][ids]/sampling[ids])
        batch=collate(records,selections,device)
        with torch.no_grad():logs=log_probabilities(actor,batch,chunk).detach()
        logs.requires_grad_();target=batch['target'];clean=torch.where(torch.isfinite(logs),logs,0)
        if bool(((target>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Policy removes positive teacher support.')
        true_log=target.clamp(min=torch.finfo(target.dtype).tiny).log()
        kl=((target*(true_log-clean)).sum(-1)*torch.cat(importance).to(device)).mean()
        ratios=[]
        for first,second in pair_rows:
            p=torch.stack((target[first*states:(first+1)*states],target[second*states:(second+1)*states]))
            q=torch.stack((logs[first*states:(first+1)*states],logs[second*states:(second+1)*states]))
            mass=p.sum(0);truth=torch.where(mass[None]>0,p/mass[None].clamp(min=torch.finfo(p.dtype).tiny),0)
            possible=torch.isfinite(q).any(0,keepdim=True);safe=torch.where(possible,q,0)
            predicted=safe-torch.logsumexp(safe,0,keepdim=True);predicted=torch.where(torch.isfinite(predicted),predicted,0)
            ratio=(mass*.5*(truth*(truth.clamp(min=torch.finfo(p.dtype).tiny).log()-predicted)).sum(0)).sum(-1).mean();ratios.append(ratio)
        ratio=torch.stack(ratios).mean();loss=(kl+ratio)/2
        if not bool(torch.isfinite(loss)):raise RuntimeError('Policy/pair objective is nonfinite.')
        loss.backward()
        for ids in torch.arange(len(logs),device=device).split(chunk):
            d=actor.distribution(take_world(batch['world'],ids),batch['stock'][ids],batch['price'][ids])
            values=actor.log_prob(d,batch['actions'][None].expand(len(ids),-1,-1))
            torch.autograd.backward(torch.where(torch.isfinite(values),values,0),logs.grad[ids])
        stats.append((float(kl.detach()),float(ratio.detach())));worlds+=len(records)
        by_products[str(j)]=dict(policy_kl=float(kl.detach()),pair_kl=float(ratio.detach()),worlds=len(records))
    if not fixture and (worlds!=32 or pairs_total!=8):raise RuntimeError('Batch does not contain 32 worlds / eight explicitly paired worlds.')
    return dict(policy_kl=float(np.mean([r[0] for r in stats])),pair_kl=float(np.mean([r[1] for r in stats])),
        policy_worlds=worlds,matched_pair_worlds=pairs_total,states_per_world=states,by_products=by_products)

