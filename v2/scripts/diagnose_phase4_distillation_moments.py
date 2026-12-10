"""CPU-only gradient reconstruction from immutable Adam first moments.

m_t=beta1*m_(t-1)+(1-beta1)*clipped_total_gradient.
Undo the recorded global clip, then subtract policy, supervised and scheduled
monotonicity gradients. This gives the posterior gradient without rerunning
100 full-history filters. Validate its NORMS against direct CPU replay first.
No optimizer is instantiated or stepped; no training artifact is written.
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
from phase4_distillation_data import Targets,prepare_pool,supervised_batch
from phase4_runout_monotone import monotone_loss
from train_phase4_posterior_kl import full_paths
from phase4_stream_pool import paths_for
from functools import lru_cache
from diagnose_phase4_distillation_gradients import vector,cosine,policy_gradients,close

PARENT=rt.OUT/'projection_distillation'
OUT=PARENT/'stop_diagnostics'


@lru_cache(maxsize=2)
def history_metadata(products):
    # Reproduce the immutable cache order used by draw_history, but read only
    # manifests. Gradient reconstruction never needs large inventory paths.
    rows=[]
    for full,window in zip(full_paths(products),paths_for(products)):
        if full.exists():
            source=json.loads(window.with_name('manifest.json').read_text())
            manifest=json.loads(full.with_name('manifest.json').read_text())
            if manifest['status']!='COMPLETE':raise RuntimeError('History cache not complete')
            rows.append((source['spec']['seed'],manifest['spec']['histories']))
    return rows


def history_rng_draw(rng,products):
    rows=history_metadata(products);count=1 if products==2 else 2;seeds=[]
    for index in rng.choice(len(rows),count,replace=False):
        seed,histories=rows[int(index)]
        rng.choice(histories,min(1,histories),replace=False)
        seeds.append(seed)
    return seeds


def invert_moment(actor,before,after,record):
    first=before['optimizer'];second=after['optimizer']
    if len(first['param_groups'])!=1 or len(second['param_groups'])!=1:
        raise RuntimeError('Expected the actual single-group pilot Adam')
    group=second['param_groups'][0]
    if group.get('weight_decay',0)!=0 or group.get('maximize',False):
        raise RuntimeError('Moment inversion requires the actual no-decay minimization Adam')
    if first['param_groups'][0]['betas']!=group['betas']:
        raise RuntimeError('Adam beta changed')
    beta=group['betas'][0]
    norm=record['gradient_norm_before_clip'];factor=min(1.,10./(norm+1e-6))
    gradients=[];bounds=[]
    params=list(actor.parameters());ids=group['params']
    if len(params)!=len(ids):raise RuntimeError('Adam parameter order/size differs')
    for p,index in zip(params,ids):
        old=first['state'].get(index);new=second['state'].get(index)
        if new is None or old is not None and float(new['step'])==float(old['step']):
            gradients.append(torch.zeros(p.numel(),dtype=torch.float64));bounds.append(torch.zeros(p.numel(),dtype=torch.float64));continue
        if new['exp_avg'].shape!=p.shape:raise RuntimeError('Adam moment shape mismatch')
        a=new['exp_avg'].double().flatten()
        b=old['exp_avg'].double().flatten() if old is not None else torch.zeros_like(a)
        gradients.append((a-beta*b)/((1-beta)*factor))
        # Conservative floating-point arithmetic bound for lerp/FMA and the
        # double-precision inverse; not a scientific acceptance threshold.
        eps=torch.finfo(new['exp_avg'].dtype).eps
        bounds.append(8*eps*(a.abs()+beta*b.abs()+(a-beta*b).abs())/((1-beta)*factor))
    total=torch.cat(gradients);bound=float(torch.cat(bounds).norm())
    close('moment-derived total norm',float(total.norm()),norm)
    return total,bound,factor


def reconstruct(step,pool,targets,logged):
    path=OUT/'moment_gradients'/f'{step:03d}.json'
    bpath=PARENT/f'checkpoints/step_{step-1:06d}.pt';apath=PARENT/f'checkpoints/step_{step:06d}.pt'
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (bpath,apath)]
    if path.exists():
        old=json.loads(path.read_text())
        if old['checkpoint_sha256']!=hashes:raise RuntimeError('Checkpoint changed')
        return old
    tick=time.perf_counter()
    before=torch.load(bpath,weights_only=True,map_location='cpu');after=torch.load(apath,weights_only=True,map_location='cpu')
    actor=ConditionedRunoutPolicy(before['width']);actor.load_state_dict(before['state_dict'],strict=True);actor.eval();actor.zero_grad()
    total,roundoff_bound,clip_factor=invert_moment(actor,before,after,logged)
    rng=np.random.default_rng();rng.bit_generator.state=before['rng_state']
    policy,pg=policy_gradients(actor,pool,rng)
    ids=targets.draw(rng)
    if ids!=[r['rowid'] for r in logged['supervised']['rows']]:raise RuntimeError('Supervised replay RNG differs')
    actor.zero_grad();weight=before['configuration']['global_supervised_weight']
    supervised=supervised_batch(actor,targets,ids,'cpu',weight=weight);sg=vector(actor);actor.zero_grad()
    # Consume the same history draws, but do not run their expensive filter.
    j=logged['history_products']
    if history_rng_draw(rng,j)!=logged['history_seeds']:raise RuntimeError('History draw differs')
    response=monotone_loss(actor,pool,rng,'cpu',32) if step%25==0 else None
    mg=vector(actor) if response else torch.zeros_like(total)
    if rng.bit_generator.state!=after['rng_state']:raise RuntimeError('End-of-update RNG mismatch')
    errors=dict(policy_KL=close('policy KL',policy['policy_KL'],logged['policy']['policy_kl']),
        matched_pair=close('pair',policy['matched_pair'],logged['policy']['pair_kl']),
        supervised=close('supervised',supervised['unweighted_loss'],logged['supervised']['unweighted_loss']))
    actual_policy=pg['KL']+pg['pair'];hg=total-actual_policy-sg-mg
    history=float(np.mean([h['posterior_kl'] for h in logged['history']]))
    row=dict(step=step,checkpoint_used=step-1,checkpoint_sha256=hashes,history_products=j,
        policy_KL=logged['policy']['policy_kl'],matched_pair=logged['policy']['pair_kl'],
        actual_policy_component=logged['policy']['policy_kl']+logged['policy']['pair_kl'],
        posterior_KL_unweighted=history,actual_posterior_component=history*(1. if j==2 else 2.),
        weighted_supervised=weight*logged['supervised']['unweighted_loss'],
        gradient_norms=dict(policy_KL=float(pg['KL'].norm()),matched_pair=float(pg['pair'].norm()),
            actual_policy_component=float(actual_policy.norm()),posterior=float(hg.norm()),
            weighted_supervised=float(sg.norm()),monotone=float(mg.norm()),total=float(total.norm())),
        cosines=dict(supervised_policy_KL=cosine(sg,pg['KL']),supervised_actual_policy=cosine(sg,actual_policy),
            supervised_posterior=cosine(sg,hg),policy_posterior=cosine(actual_policy,hg)),
        inverse_moment_roundoff_L2_bound=roundoff_bound,clip_factor=clip_factor,
        scalar_absolute_errors_vs_training_log=errors,CPU_only=True,optimizer_step_called=False,
        provenance='Loss scalars logged during training; policy/supervised gradients CPU-replayed on actual batches; posterior gradient derived from saved Adam moments after undoing clip and subtracting the other components',
        seconds=time.perf_counter()-tick)
    rt.dump(path,row);return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('pilot','all'),required=True);args=parser.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');base.OUT=OUT
    pool=prepare_pool(base.pool(4,32,'cpu'));targets=Targets()
    logs={r['step']:r for r in (json.loads(s) for s in (PARENT/'pilot_losses.jsonl').read_text().splitlines())}
    if args.stage=='all':
        check=json.loads((OUT/'moment_pilot.json').read_text())
        if check['status']!='PASS':raise RuntimeError('Validate moment-derived norms against direct CPU replay first')
    rows=[];comparisons=[]
    steps=(1,5) if args.stage=='pilot' else range(1,101)
    for step in steps:
        row=reconstruct(step,pool,targets,logs[step]);rows.append(row)
        if args.stage=='pilot':
            exact=json.loads((OUT/f'gradients/{step:03d}.json').read_text())
            difference=abs(row['gradient_norms']['posterior']-exact['gradient_norms']['posterior'])
            relative=difference/max(exact['gradient_norms']['posterior'],1e-12)
            if relative>1e-4:raise RuntimeError('Moment posterior norm differs materially from direct CPU replay')
            comparisons.append(dict(step=step,direct_posterior_norm=exact['gradient_norms']['posterior'],
                moment_posterior_norm=row['gradient_norms']['posterior'],absolute_difference=difference,relative_difference=relative))
        rt.dump(OUT/'moment_progress.json',dict(stage=args.stage,completed=len(rows),total=len(steps),step=step,latest_seconds=row['seconds'],CPU_only=True))
        print(json.dumps(dict(step=step,seconds=row['seconds'],gradient_norms=row['gradient_norms'])),flush=True)
    result=dict(status='PASS' if args.stage=='pilot' else 'COMPLETE',rows=rows,comparisons=comparisons,
                CPU_only=True,training_changed=False)
    if args.stage=='pilot':result['projected_minutes_all100']=(52*rows[0]['seconds']+48*rows[1]['seconds'])/60
    rt.dump(OUT/f'moment_{args.stage}.json',result)


if __name__=='__main__':main()
