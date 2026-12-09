"""Objective-only warm-start CPU experiment, identical data/budgets for both actors.

This is a small training-world learning check, not fresh-stream training or a
recovery gate. Validation uses independent histories from the same fixture.
No final calibration world is accessed. Actor representations are unchanged.
"""
import argparse,hashlib,time
from dataclasses import replace
import phase4_runtime as rt
import numpy as np
import torch
from phase4_exact import Item,Scenario
from phase4_complete_reference import solve_reference
from phase4_complete_world import complete_world,prepare_complete
from phase4_menu_inputs import scenario_menus
from phase4_basket import take_world
from phase4_sequential_actor import SequentialTripPolicy
from phase4_history_runout_base import RunoutPolicy
from phase4_history_objective import filter_plan,filtered_history,history_agreement,belief_agreement
from calibrate_phase4_downstream import histories
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'history_training'
PREFIXES=(1,2,4,13,52,156)


def fixture(j):
    items=(Item(2,.5,(1.,.9,1.1),line_cost=.1,holding_rate=.1,schedule='pack',packs=((1.,1.),(2.,1.7))),
           Item(2,.5,(.9,.85,1.),line_cost=.2,holding_rate=.07,schedule='incremental',breakpoint=1.,discount_fraction=.15))
    base=Scenario(items+((replace(items[1],usage=1.),) if j==3 else ()),1.,.2,
                  price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)))
    usages=(.5,1.);costs=(.5,1.,1.5);records=[]
    for usage in usages:
        for cost in costs:
            scenario=replace(base,items=(replace(base.items[0],usage=usage),)+base.items[1:],shared_order_cost=cost)
            menus=scenario_menus(scenario);reference=solve_reference(scenario,menus)
            w,_=complete_world(scenario,menus);m=prepare_complete(w)
            lookup={tuple(a):i for i,a in enumerate(m['actions'].tolist())}
            columns=[lookup[tuple(a)] for a in reference['action_indices']]
            discrepancy=float(abs(m['cost'][:,:,columns].numpy()-reference['cost'])[reference['valid']].max())
            if discrepancy>1e-5:raise RuntimeError('Shared full-menu/reference economics disagree.')
            records.append(dict(model=m,reference=reference,columns=columns))
    truth=records[1]['reference'];data={}
    for label,count,seed in (('train',2,120631+j),('validation',4,130631+j)):
        quantities,prices,_=histories(truth,truth['policy'],count,156,seed)
        plans=[];exact=[]
        for record in records:
            plan=filter_plan(record['reference'],quantities,prices)
            p=torch.as_tensor(record['reference']['policy'],dtype=torch.float64)
            plans.append(plan);exact.append(filtered_history(p,plan,PREFIXES)[1])
        data[label]=dict(plans=plans,exact=exact)
    return dict(records=records,data=data,grid=(len(usages),len(costs)),coordinates=(usages,costs),products=j)


def probabilities(actor,record):
    m=record['model'];pieces=[]
    for ids in torch.arange(len(m['stocks'])).split(32):
        distribution=actor.distribution(take_world(m['expanded'],ids),m['stocks'][ids],m['prices'][ids])
        pieces.append(actor.log_prob(distribution,m['actions'][None].expand(len(ids),-1,-1)))
    return torch.cat(pieces).reshape(3,m['s'],m['a'])[:,:,record['columns']]


def objective(actor,f,label):
    records=f['records'];data=f['data'][label];curves={t:[] for t in PREFIXES};belief=[];policies=[]
    for index,record in enumerate(records):
        logs=probabilities(actor,record);q=logs.exp();p=torch.as_tensor(record['reference']['policy'],dtype=q.dtype)
        if bool(((p>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Actor removes positive exact action support.')
        clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
        plogs=torch.where(p>0,p.clamp(min=torch.finfo(p.dtype).tiny).log(),torch.zeros_like(p))
        policies.append((p*(plogs-clean)).sum(-1).mean())
        _,filtered=filtered_history(q,data['plans'][index],PREFIXES)
        for t in PREFIXES:
            curves[t].append(filtered[t][0]);ep,eb=data['exact'][index][t]
            alive=torch.isfinite(ep)
            if bool(alive.any()):belief.append(belief_agreement(eb[alive],filtered[t][1][alive]))
    likelihood_losses=[];prefix_metrics={}
    for t in PREFIXES:
        exact=torch.stack([e[t][0] for e in data['exact']],-1);neural=torch.stack(curves[t],-1)
        loss,parts=history_agreement(exact,neural,f['grid'],f['coordinates'])
        likelihood_losses.append(loss)
        prefix_metrics[str(t)]={k:float(v.detach()) for k,v in parts.items()}
    policy=torch.stack(policies).mean();belief_loss=torch.stack(belief).mean();history=torch.stack(likelihood_losses).mean()
    total=policy+belief_loss+history
    if not bool(torch.isfinite(total)):raise RuntimeError('History objective is nonfinite.')
    metrics=dict(total=float(total.detach()),policy_kl=float(policy.detach()),history_loss=float(history.detach()),
                 belief_kl=float(belief_loss.detach()),prefixes=prefix_metrics)
    return total,metrics


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=3);ap.add_argument('--products',type=int,choices=[2,3],default=2)
    ap.add_argument('--actor',choices=['both','runout','sequential'],default='both');ap.add_argument('--tag',default='cpu_preflight')
    args=ap.parse_args();torch.set_num_threads(1);torch.manual_seed(140631);start=time.perf_counter()
    output=OUT/args.tag
    if output.exists():raise RuntimeError('Choose a new tag; preserve earlier experiment results.')
    output.mkdir(parents=True);manifest=dict(status='RUNNING',args=vars(args),decoder_frozen=False,final_worlds_used=False,
        scope='Objective-only CPU learning fixture; six grid worlds, not broad 32-world streaming.',representations_unchanged=True)
    rt.dump(output/'manifest.json',manifest)
    manifest['source_sha256']={name:hashlib.sha256((rt.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in
        ('fit_phase4_history_fixture.py','phase4_history_objective.py','phase4_sequential_actor.py','phase4_history_runout_base.py')}
    try:
        f=fixture(args.products);rows=[]
        for name,cls in (('runout',RunoutPolicy),('sequential',SequentialTripPolicy)):
            if args.actor not in ('both',name):continue
            snapshot=OUT/'warm_start'/(name+'.pt');saved=torch.load(snapshot,weights_only=True,map_location='cpu')
            actor=cls(saved['width']);actor.load_state_dict(saved['state_dict']);optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
            initial_validation=None;best=float('inf')
            for step in range(args.steps+1):
                if step:
                    optimizer.zero_grad();loss,_=objective(actor,f,'train');loss.backward()
                    if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):
                        raise RuntimeError('Actor history gradient is nonfinite.')
                    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step()
                with torch.no_grad():
                    _,train=objective(actor,f,'train');_,validation=objective(actor,f,'validation')
                if initial_validation is None:initial_validation=validation
                row=dict(actor=name,step=step,train=train,validation=validation,seconds=time.perf_counter()-start);rows.append(row)
                rt.dump(output/'history.json',rows);print(row,flush=True)
                state=dict(state_dict=actor.state_dict(),width=actor.width,version=actor.version,step=step,
                    source_checkpoint_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),optimizer=optimizer.state_dict())
                save_torch(output/(name+'_latest.pt'),state)
                if validation['total']<best:best=validation['total'];save_torch(output/(name+'_best.pt'),state)
        manifest.update(status='COMPLETE',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
            accuracy_pass=False,completion_meaning='Experiment completed; compare held-out history losses, not a decoder freeze.')
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(output/'manifest.json',manifest)


if __name__=='__main__':main()
