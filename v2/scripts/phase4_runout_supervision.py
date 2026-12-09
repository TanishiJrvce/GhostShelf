"""GPU-batched policy agreement and exact observed-history supervision."""
import itertools
import numpy as np
import torch
from phase4_basket import take_world
from phase4_history_batches import collate,log_probabilities
from phase4_history_objective import history_agreement,belief_agreement
from phase4_observed_history import query_logs,score_observations,PREFIXES
from phase4_logbeliefs import score_with_log_beliefs,log_belief_agreement
from calibrate_phase4_downstream import posterior


def history_loss(actor,group,device,backward=False,chunk=128):
    leaves=[];beliefs=[];filtered=[]
    for record in group['records']:
        with torch.no_grad():logs=query_logs(actor,record['world'],record['plan'],device,chunk).detach()
        logs.requires_grad_(backward);leaves.append(logs)
        filtered.append(score_with_log_beliefs(logs,record['plan'])[1])
    terms=[];details={}
    for t in PREFIXES:
        e=torch.stack([r['exact'][t][0].to(device) for r in group['records']],-1)
        q=torch.stack([f[t][0] for f in filtered],-1)
        loss,parts=history_agreement(e,q,group['grid'],group['coordinates']);terms.append(loss)
        for record,f in zip(group['records'],filtered):
            score,belief=record['exact'][t];valid=torch.isfinite(score).to(device)
            if bool(valid.any()):beliefs.append(log_belief_agreement(belief.to(device)[valid],f[t][2][valid]))
        details[str(t)]={k:float(v.detach()) for k,v in parts.items()}
    loss=torch.stack(terms).mean()+torch.stack(beliefs).mean()
    if not bool(torch.isfinite(loss)):raise RuntimeError('Observed-history objective is nonfinite.')
    if backward:
        loss.backward()
        for record,leaf in zip(group['records'],leaves):
            if len(leaf):query_logs(actor,record['world'],record['plan'],device,chunk,leaf.grad)
    exact=torch.stack([r['exact'][156][0] for r in group['records']],-1)
    neural=torch.stack([r[156][0].detach().cpu() for r in filtered],-1)
    return dict(history_loss=float(loss.detach()),prefixes=details),exact,neural


def policy_loss(actor,pool,rng,device,states=32,chunk=128,fixture=False):
    stats=[];pairs_total=0;worlds=0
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
    if not fixture and (worlds!=32 or pairs_total!=8):raise RuntimeError('Batch does not contain 32 worlds / eight explicitly paired worlds.')
    return dict(policy_kl=float(np.mean([r[0] for r in stats])),pair_kl=float(np.mean([r[1] for r in stats])),
        policy_worlds=worlds,matched_pair_worlds=pairs_total,states_per_world=states)


def inference_metrics(e,n,group):
    candidates=list(itertools.product(*group['coordinates']));truth=np.asarray(group['truth'])
    ep=posterior(e.numpy(),candidates,truth);np_=posterior(n.numpy(),candidates,truth)
    em=((ep['mean']-truth)**2).mean(0);nm=((np_['mean']-truth)**2).mean(0)
    shift=np.sqrt(((np_['mean']-ep['mean'])**2).mean(0));spans=np.array([max(c)-min(c) for c in group['coordinates']])
    width_e=ep['high']-ep['low'];width_n=np_['high']-np_['low']
    pe=torch.softmax(e,-1);pn=torch.softmax(n,-1)
    hellinger=float(((pe.sqrt()-pn.sqrt())**2).sum(-1).mean()/2)
    displacement=float(np.mean(shift/spans));width=float(np.mean(abs(width_n-width_e)/spans))
    return dict(seed=group['seed'],products=group['products'],histories=group['histories'],truth=truth.tolist(),
        exact_mse=em.tolist(),neural_mse=nm.tolist(),absolute_added_mse=(nm-em).tolist(),
        fractional_added_mse=[float((b-a)/a) if a>1e-12 else None for a,b in zip(em,nm)],
        signed_neural_minus_exact=(np_['mean']-ep['mean']).mean(0).tolist(),rms_displacement=shift.tolist(),
        exact_coverage90=ep['coverage'].mean(0).tolist(),neural_coverage90=np_['coverage'].mean(0).tolist(),
        exact_interval_width=width_e.mean(0).tolist(),neural_interval_width=width_n.mean(0).tolist(),
        displacement_score=displacement,posterior_hellinger=hellinger,interval_width_score=width,
        fidelity_score=(displacement+hellinger+width)/3)


def summarize(rows):
    groups={};passed=True
    for j in (2,3):
        r=[v for v in rows if v['products']==j];weights=np.array([v['histories'] for v in r],float);weights/=weights.sum()
        em=np.average([v['exact_mse'] for v in r],0,weights);nm=np.average([v['neural_mse'] for v in r],0,weights)
        coverage=np.average([v['neural_coverage90'] for v in r],0,weights)
        # Only a machine-roundoff allowance, recorded explicitly; no scientific
        # error tolerance is added when the exact benchmark MSE is tiny.
        rounding=100*np.finfo(float).eps*16
        mse_pass=bool(nm[1]-em[1]<=.1*em[1]+rounding)
        coverage_pass=bool((coverage>=.85).all());passed=passed and mse_pass and coverage_pass
        groups[str(j)]=dict(worlds=len(r),histories=int(sum(v['histories'] for v in r)),exact_rmse=np.sqrt(em).tolist(),
            neural_rmse=np.sqrt(nm).tolist(),absolute_added_mse=(nm-em).tolist(),
            fractional_added_mse=[float((b-a)/a) if a>1e-12 else None for a,b in zip(em,nm)],coverage90=coverage.tolist(),
            K_mse_budget_passed=mse_pass,coverage_budget_passed=coverage_pass,roundoff_mse_allowance=rounding)
    return dict(primary_gate_passed=passed,by_products=groups,worlds=rows,
        fidelity_score=float(np.mean([r['fidelity_score'] for r in rows])),
        selection_rule='Prefer primary-gate-passing selection checkpoint, then mean equal-weight normalized displacement, posterior Hellinger and interval-width agreement.')
