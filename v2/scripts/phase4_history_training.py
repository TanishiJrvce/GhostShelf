"""Memory-bounded neural scoring and exact vector-Jacobian accumulation.

The filter graph contains leaf log-probability tables. After differentiating
THROUGH all filtering updates, recompute each small neural chunk and apply
its table gradient. This is the exact chain rule, not a detached-filter loss.
Both actors have deterministic feedforward layers, so recomputation preserves
the function. CPU gradient equivalence is required before scaling.
"""
import torch
from phase4_basket import take_world
from phase4_history_paths import StockPaths,path_log_history
from phase4_history_objective import history_agreement,belief_agreement

PREFIXES=(1,2,4,13,52,156)


def actor_log_table(actor,record,device,chunk=32):
    world={k:v.to(device) for k,v in record['world'].items()}
    stock=record['stocks'].to(device);price=record['prices'].to(device);actions=record['actions'].to(device)
    pieces=[]
    for ids in torch.arange(len(stock),device=device).split(chunk):
        expanded=take_world(world,torch.zeros(len(ids),device=device,dtype=torch.long))
        d=actor.distribution(expanded,stock[ids],price[ids])
        pieces.append(actor.log_prob(d,actions[None].expand(len(ids),-1,-1)))
    return torch.cat(pieces)


def accumulate_table_gradient(actor,record,gradient,device,chunk=32):
    world={k:v.to(device) for k,v in record['world'].items()}
    stock=record['stocks'].to(device);price=record['prices'].to(device);actions=record['actions'].to(device)
    for ids in torch.arange(len(stock),device=device).split(chunk):
        expanded=take_world(world,torch.zeros(len(ids),device=device,dtype=torch.long))
        logs=actor.log_prob(actor.distribution(expanded,stock[ids],price[ids]),actions[None].expand(len(ids),-1,-1))
        # Impossible actions have constant -inf logs. They have exactly zero
        # gradient; replace only these constants for a finite dot product.
        if bool((~torch.isfinite(logs)&(gradient[ids]!=0)).any()):
            raise RuntimeError('Nonzero gradient requested at an impossible action.')
        clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
        torch.autograd.backward(clean,gradient[ids])


def history_objective(actor,group,device,backward=False):
    leaves=[];filtered=[]
    for record,rawplan in zip(group['records'],group['plans']):
        with torch.no_grad():logs=actor_log_table(actor,record,device).detach()
        logs.requires_grad_(backward);leaves.append(logs)
        plan=StockPaths(**{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in rawplan.items()})
        filtered.append(path_log_history(logs.reshape_as(record['teacher_logs']),plan,PREFIXES)[1])
    curves=[];beliefs=[];diagnostics={}
    for t in PREFIXES:
        e=torch.stack([values[t][0].to(device) for values in group['exact']],-1)
        q=torch.stack([values[t][0] for values in filtered],-1)
        curve,parts=history_agreement(e,q,group['grid'],group['coordinates']);curves.append(curve)
        for index in range(len(filtered)):
            exact_score,belief=group['exact'][index][t];alive=torch.isfinite(exact_score).to(device)
            if bool(alive.any()):beliefs.append(belief_agreement(belief.to(device)[alive],filtered[index][t][1][alive]))
        diagnostics[str(t)]={k:float(v.detach()) for k,v in parts.items()}
    loss=torch.stack(curves).mean()+torch.stack(beliefs).mean()
    if not bool(torch.isfinite(loss)):raise RuntimeError('History training objective is nonfinite.')
    if backward:
        loss.backward()
        for record,leaf in zip(group['records'],leaves):accumulate_table_gradient(actor,record,leaf.grad,device)
    exact_scores=torch.stack([values[156][0] for values in group['exact']],-1)
    neural_scores=torch.stack([values[156][0].detach().cpu() for values in filtered],-1)
    return dict(history_loss=float(loss.detach()),prefixes=diagnostics),exact_scores,neural_scores


def policy_update(actor,pool,rng,device,states=32,fixture=False):
    """32 worlds: eight in matched pairs, 24 individually drawn, half each J.

    Paired-state sampling uses the mean of the two stationary/uniform mixtures;
    importance weights retain each world's own 70/30 policy expectation.
    The pair likelihood score uses the symmetric state mixture directly.
    """
    values=[];pair_values=[];worlds=0;paired_worlds=0
    for j in (2,3):
        size=len(pool[j])
        if not fixture and size<14:raise ValueError('A stream update needs 14 distinct source pairs per basket size.')
        pair_count=1 if fixture else 2;single_count=0 if fixture else 12
        chosen=rng.choice(size,pair_count+single_count,replace=False)
        for position,index in enumerate(chosen):
            records=pool[j][int(index)]['records'];is_pair=position<pair_count
            if not is_pair:records=[records[int(rng.integers(2))]]
            sampling=torch.stack([r['occupancy'] for r in records]).mean(0)
            ids=torch.as_tensor(rng.choice(len(sampling),states,p=sampling.numpy()),dtype=torch.long)
            leaves=[];selected=[];targets=[]
            for record in records:
                sub={**record,'stocks':record['stocks'][ids],'prices':record['prices'][ids]}
                with torch.no_grad():logs=actor_log_table(actor,sub,device).detach()
                logs.requires_grad_();leaves.append(logs);selected.append(sub)
                target=record['teacher'].reshape(len(record['stocks']),-1)[ids].to(device);targets.append(target)
                if bool(((target>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Policy removes positive exact action support.')
                clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
                tlogs=torch.where(target>0,target.clamp(min=torch.finfo(target.dtype).tiny).log(),torch.zeros_like(target))
                importance=(record['occupancy'][ids]/sampling[ids]).to(device)
                values.append(float(((target*(tlogs-clean)).sum(-1)*importance).mean().detach()))
            # Scale accumulated gradients by the actual fixed batch count.
            total_worlds=4 if fixture else 32
            loss=sum(((target*(torch.where(target>0,target.clamp(min=torch.finfo(target.dtype).tiny).log(),0)-
                               torch.where(torch.isfinite(logs),logs,0))).sum(-1)*
                      (record['occupancy'][ids]/sampling[ids]).to(device)).mean()/total_worlds
                     for target,logs,record in zip(targets,leaves,records))
            if is_pair:
                target=torch.stack(targets);logs=torch.stack(leaves);mass=target.sum(0)
                truth=torch.where(mass[None]>0,target/mass[None].clamp(min=torch.finfo(target.dtype).tiny),0)
                possible=torch.isfinite(logs).any(0,keepdim=True);safe=torch.where(possible,logs,0)
                predicted=safe-torch.logsumexp(safe,0,keepdim=True);predicted=torch.where(torch.isfinite(predicted),predicted,0)
                ratio=(mass*.5*(truth*(truth.clamp(min=torch.finfo(truth.dtype).tiny).log()-predicted)).sum(0)).sum(-1).mean()
                loss=loss+ratio/(2 if fixture else 4);pair_values.append(float(ratio.detach()));paired_worlds+=2
            loss.backward()
            for record,leaf in zip(selected,leaves):accumulate_table_gradient(actor,record,leaf.grad,device)
            worlds+=len(records)
    if not fixture and (worlds!=32 or paired_worlds!=8):raise RuntimeError('Incorrect fresh-world batch composition.')
    return dict(policy_kl=sum(values)/len(values),pair_kl=sum(pair_values)/len(pair_values),
                policy_worlds=worlds,matched_pair_worlds=paired_worlds,stationary_fraction=.7,uniform_fraction=.3)
