"""CPU replay of saved PRE-update weights and actual batches; NEVER steps Adam.

Reconstructs separately policy KL, matched-pair, globally weighted supervised,
and full156 posterior gradients. Original logged scalars and RNG validate the
replay. Results are diagnostic, not gradients that were recorded during training.
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

import phase4_runtime as rt
import train_phase4_extended_runout as base
from phase4_conditioned_runout import ConditionedRunoutPolicy
from phase4_distillation_data import Targets, prepare_pool, prepare_history, supervised_batch
from phase4_history_batches import collate, log_probabilities
from phase4_basket import take_world
from phase4_posterior_supervision import history_posterior_loss
from phase4_posterior_policy import policy_loss_logged
from phase4_runout_monotone import monotone_loss
from train_phase4_posterior_kl import draw_history
from run_phase4_sigma_test import peak_memory_mb

PARENT=rt.OUT/'projection_distillation'
OUT=PARENT/'stop_diagnostics'


def vector(actor):
    return torch.cat([(p.grad.detach().double().flatten() if p.grad is not None else torch.zeros(p.numel(),dtype=torch.float64)) for p in actor.parameters()])


def cosine(a,b):
    denominator=float(a.norm()*b.norm())
    return float(a@b/denominator) if denominator else None


def policy_gradients(actor,pool,rng):
    """Identical draws/objective to policy_loss_logged; separate KL/pair VJPs."""
    zeros=vector(actor)*0
    gradients={'KL':zeros.clone(),'pair':zeros.clone()}
    stats=[]
    for j in (2,3):
        records=[];selections=[];importance=[];pair_rows=[];states=32
        for position,index in enumerate(rng.choice(len(pool[j]),14,replace=False)):
            chosen=pool[j][int(index)]['records'];matched=position<2
            if not matched:chosen=[chosen[int(rng.integers(2))]]
            sampling=torch.stack([r['occupancy'] for r in chosen]).mean(0)
            ids=torch.as_tensor(rng.choice(len(sampling),states,p=sampling.numpy()),dtype=torch.long)
            if matched:pair_rows.append((len(records),len(records)+1))
            for record in chosen:
                records.append(record);selections.append(ids);importance.append(record['occupancy'][ids]/sampling[ids])
        batch=collate(records,selections,'cpu')
        with torch.no_grad():logs=log_probabilities(actor,batch,32).detach()
        logs.requires_grad_();target=batch['target'];clean=torch.where(torch.isfinite(logs),logs,0)
        true_log=target.clamp(min=torch.finfo(target.dtype).tiny).log()
        kl=((target*(true_log-clean)).sum(-1)*torch.cat(importance)).mean()
        ratios=[]
        for first,second in pair_rows:
            p=torch.stack((target[first*states:(first+1)*states],target[second*states:(second+1)*states]))
            q=torch.stack((logs[first*states:(first+1)*states],logs[second*states:(second+1)*states]))
            mass=p.sum(0);truth=torch.where(mass[None]>0,p/mass[None].clamp(min=torch.finfo(p.dtype).tiny),0)
            possible=torch.isfinite(q).any(0,keepdim=True);safe=torch.where(possible,q,0)
            predicted=safe-torch.logsumexp(safe,0,keepdim=True);predicted=torch.where(torch.isfinite(predicted),predicted,0)
            ratios.append((mass*.5*(truth*(truth.clamp(min=torch.finfo(p.dtype).tiny).log()-predicted)).sum(0)).sum(-1).mean())
        ratio=torch.stack(ratios).mean()
        dkl=torch.autograd.grad(kl/2,logs,retain_graph=True)[0]
        dpair=torch.autograd.grad(ratio/2,logs)[0]
        for ids in torch.arange(len(logs)).split(32):
            d=actor.distribution(take_world(batch['world'],ids),batch['stock'][ids],batch['price'][ids])
            values=actor.log_prob(d,batch['actions'][None].expand(len(ids),-1,-1))
            values=torch.where(torch.isfinite(values),values,0)
            actor.zero_grad();torch.autograd.backward(values,dkl[ids],retain_graph=True)
            gradients['KL']+=vector(actor)
            actor.zero_grad();torch.autograd.backward(values,dpair[ids])
            gradients['pair']+=vector(actor)
        stats.append((float(kl.detach()),float(ratio.detach())))
    return dict(policy_KL=float(np.mean([s[0] for s in stats])),matched_pair=float(np.mean([s[1] for s in stats]))),gradients


def close(label,observed,expected):
    difference=abs(observed-expected)
    if difference>1e-4*(1+abs(expected)):
        raise RuntimeError(f'CPU replay differs from logged {label}: {observed} versus {expected}')
    return difference


def replay(step,pool,targets,logged,verify_policy=False):
    target=OUT/'gradients'/f'{step:03d}.json'
    before_path=PARENT/f'checkpoints/step_{step-1:06d}.pt'
    sha=hashlib.sha256(before_path.read_bytes()).hexdigest()
    if target.exists():
        old=json.loads(target.read_text())
        if old['checkpoint_sha256']!=sha:raise RuntimeError('Saved pre-update checkpoint changed')
        return old
    tick=time.perf_counter();saved=torch.load(before_path,weights_only=True,map_location='cpu')
    actor=ConditionedRunoutPolicy(saved['width']);actor.load_state_dict(saved['state_dict'],strict=True)
    actor.eval();actor.zero_grad()
    rng=np.random.default_rng();rng.bit_generator.state=saved['rng_state']
    start_rng=json.loads(json.dumps(saved['rng_state']))
    policy,pg=policy_gradients(actor,pool,rng)
    if verify_policy:
        control=np.random.default_rng();control.bit_generator.state=start_rng
        actor.zero_grad();reference=policy_loss_logged(actor,pool,control,'cpu',chunk=32)
        gradient_error=float((vector(actor)-pg['KL']-pg['pair']).norm())
        relative=gradient_error/max(float((pg['KL']+pg['pair']).norm()),1e-12)
        if relative>1e-5 or control.bit_generator.state!=rng.bit_generator.state:
            raise RuntimeError('Separated diagnostic policy gradients/RNG differ from production')
    else:relative=None
    weight=saved['configuration']['global_supervised_weight']
    ids=targets.draw(rng)
    if ids!=[r['rowid'] for r in logged['supervised']['rows']]:
        raise RuntimeError('Supervised target draw differs from recorded actual batch')
    actor.zero_grad();supervised=supervised_batch(actor,targets,ids,'cpu',weight=weight)
    sg=vector(actor);actor.zero_grad()
    j=logged['history_products'];groups=draw_history(rng,j,True,1)
    if [g['seed'] for g in groups]!=logged['history_seeds']:
        raise RuntimeError('History worlds differ from actual update')
    histories=[]
    for group in groups:
        prepare_history(group)
        _,detail=history_posterior_loss(actor,group,'cpu',True,32,weight=(1. if j==2 else 2.)/len(groups))
        histories.append(detail['posterior_kl'])
    hg=vector(actor);actor.zero_grad()
    response=monotone_loss(actor,pool,rng,'cpu',32) if step%25==0 else None
    mg=vector(actor) if response else torch.zeros_like(hg)
    after=torch.load(PARENT/f'checkpoints/step_{step:06d}.pt',weights_only=True,map_location='cpu')
    if rng.bit_generator.state!=after['rng_state']:
        raise RuntimeError('Replay did not consume the same actual update RNG')
    errors=dict(policy_KL=close('policy KL',policy['policy_KL'],logged['policy']['policy_kl']),
        matched_pair=close('pair loss',policy['matched_pair'],logged['policy']['pair_kl']),
        supervised=close('supervised loss',supervised['unweighted_loss'],logged['supervised']['unweighted_loss']))
    for i,h in enumerate(histories):errors[f'history_{i}']=close('history KL',h,logged['history'][i]['posterior_kl'])
    total=pg['KL']+pg['pair']+sg+hg+mg
    errors['total_norm']=close('total gradient norm',float(total.norm()),logged['gradient_norm_before_clip'])
    value=dict(step=step,checkpoint_sha256=sha,checkpoint_used=step-1,history_products=j,
        policy_KL=policy['policy_KL'],matched_pair=policy['matched_pair'],
        actual_policy_component=policy['policy_KL']+policy['matched_pair'],
        posterior_KL_unweighted=float(np.mean(histories)),
        actual_posterior_component=float(np.mean(histories))*(1. if j==2 else 2.),
        weighted_supervised=weight*supervised['unweighted_loss'],
        gradient_norms=dict(policy_KL=float(pg['KL'].norm()),matched_pair=float(pg['pair'].norm()),
            actual_policy_component=float((pg['KL']+pg['pair']).norm()),
            posterior=float(hg.norm()),weighted_supervised=float(sg.norm()),
            monotone=float(mg.norm()),total=float(total.norm())),
        cosines=dict(supervised_policy_KL=cosine(sg,pg['KL']),
            supervised_actual_policy=cosine(sg,pg['KL']+pg['pair']),
            supervised_posterior=cosine(sg,hg),policy_posterior=cosine(pg['KL']+pg['pair'],hg)),
        scalar_absolute_errors_vs_training_log=errors,separated_policy_gradient_control_relative_error=relative,
        CPU_only=True,reconstructed_not_logged=True,optimizer_step_called=False,
        seconds=time.perf_counter()-tick,peak_CPU_MiB=peak_memory_mb())
    rt.dump(target,value);return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('pilot','all'),required=True)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    base.OUT=OUT
    # All100 pilot updates used the same saved policy block4.
    pool=prepare_pool(base.pool(4,32,'cpu'));targets=Targets()
    logged={r['step']:r for r in (json.loads(line) for line in (PARENT/'pilot_losses.jsonl').read_text().splitlines())}
    steps=(1,5) if args.stage=='pilot' else range(1,101)
    rows=[]
    for step in steps:
        row=replay(step,pool,targets,logged[step],verify_policy=step==1)
        rows.append(row)
        rt.dump(OUT/'gradient_progress.json',dict(stage=args.stage,completed=len(rows),total=len(steps),step=step,CPU_only=True,latest_seconds=row['seconds']))
        print(json.dumps(dict(step=step,seconds=row['seconds'],gradient_norms=row['gradient_norms'])),flush=True)
    result=dict(status='PASS' if args.stage=='pilot' else 'COMPLETE',rows=rows,
                CPU_only=True,reconstructed_not_logged=True,training_changed=False)
    if args.stage=='pilot':
        result['projected_minutes_all100']=(52*rows[0]['seconds']+48*rows[1]['seconds'])/60
    rt.dump(OUT/f'gradient_{args.stage}.json',result)


if __name__=='__main__':main()
