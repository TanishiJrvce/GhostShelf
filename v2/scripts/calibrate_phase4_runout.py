"""New-world conditional downstream recovery for the runout replacement.

Reuses the verified hidden-inventory filter and expected-outcome propagator,
not the earlier actor or its saved policies. Historical calibration is untouched.
"""
import argparse
import hashlib
import json
import time
import itertools
from dataclasses import replace,asdict
from pathlib import Path
import phase4_runtime as rt
import numpy as np
import torch
from phase4_runout_actor import RunoutPolicy
from phase4_runout_load import load
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare,as_numpy_policy
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_basket import take_world
from phase4_exact import build_mdp,solve
from calibrate_phase4_downstream import histories,likelihood,posterior,finite_outcomes,filter_controls,MASS_CHECKS
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'runout_actor/downstream'


@torch.no_grad()
def policies(s,actor,device):
    w=value_world([s],device,baseline='exact');m=prepare(w);v,_=control_target(m)
    p,_,_=soft_policy_from_table(m,v);exact,mdp=as_numpy_policy(m,p,s);columns=[]
    for ids in torch.arange(len(m['stocks']),device=device).split(128):
        part=take_world(m['expanded'],ids);d=actor.distribution(part,m['stocks'][ids],m['prices'][ids])
        columns.append(actor.log_prob(d,m['actions'][None].expand(len(ids),-1,-1)))
    neural,_=as_numpy_policy(m,torch.cat(columns).reshape_as(p).exp(),s)
    return mdp,exact,neural


def run_world(j,i,args,actor):
    start=time.perf_counter();seed=args.seed_base+(100000 if args.stage=='dry' else 0)
    base=scenarios(args.worlds+1,j,seed+j,small=True)[i+1]
    choices=list(itertools.product(np.arange(.5,base.items[0].capacity/2+.01,.5),np.arange(0,4.01,.5)))
    truth_index=int(np.random.default_rng(seed+1000000+j*100+i).integers(len(choices)));truth=np.array(choices[truth_index])
    def candidate(pair):return replace(base,items=(replace(base.items[0],usage=float(pair[0])),)+base.items[1:],shared_order_cost=float(pair[1]))
    s=candidate(truth);m,p,q=policies(s,actor,args.device)
    reference=solve(s);error=float(abs(reference['policy']-p).sum(-1).mean()/2)
    if error>1e-5:raise RuntimeError('Independent planning reference mismatch.')
    data,prices,states=histories(m,p,args.paths,156,seed+2000000+j*100+i);exact=[];neural=[]
    for k,pair in enumerate(choices):
        mm,pp,qq=(m,p,q) if k==truth_index else policies(candidate(pair),actor,args.device)
        exact.append(likelihood(mm,pp,data,prices));neural.append(likelihood(mm,qq,data,prices))
    ep=posterior(np.stack(exact,1),choices,truth);np_=posterior(np.stack(neural,1),choices,truth)
    mse_e=((ep['mean']-truth)**2).mean(0);mse_n=((np_['mean']-truth)**2).mean(0)
    flat=replace(s,items=tuple(replace(it,schedule='flat',order_multiple=1.,packs=(),breakpoint=0.,discount_fraction=0.) for it in s.items))
    expansion=replace(flat,items=tuple(replace(it,usage=min(it.capacity/2,it.usage+.5)) for it in flat.items))
    outcomes=[]
    for ss in (s,flat,expansion):
        mm,pp,qq=(m,p,q) if ss is s else policies(ss,actor,args.device)
        outcomes.append((finite_outcomes(mm,pp),finite_outcomes(mm,qq)))
    e=np.stack([x[0] for x in outcomes]);n=np.stack([x[1] for x in outcomes])
    row=dict(products=j,world=i,truth=truth.tolist(),scenario=asdict(s),candidates=len(choices),reference_tv=error,
        mean_policy_tv=float(abs(p-q).sum(-1).mean()/2),
        exact_mse=mse_e.tolist(),neural_mse=mse_n.tolist(),exact_coverage=ep['coverage'].mean(0).tolist(),neural_coverage=np_['coverage'].mean(0).tolist(),
        decoder_rms_shift=np.sqrt(((np_['mean']-ep['mean'])**2).mean(0)).tolist(),
        exact_outcomes=e.tolist(),neural_outcomes=n.tolist(),repackaging_error=((n[1]-n[0])-(e[1]-e[0])).tolist(),
        expansion_error=((n[2]-n[1])-(e[2]-e[1])).tolist(),numerical_mass_checks=MASS_CHECKS.copy(),seconds=time.perf_counter()-start)
    MASS_CHECKS.clear();folder=OUT/args.stage;rt.dump(folder/f'world_{j}_{i}.json',row)
    np.savez_compressed(folder/f'posterior_{j}_{i}.npz',truth=truth,exact_mean=ep['mean'],neural_mean=np_['mean'],exact_coverage=ep['coverage'],neural_coverage=np_['coverage'])
    print(json.dumps({k:row[k] for k in ('products','world','mean_policy_tv','exact_coverage','neural_coverage','seconds')}),flush=True)
    return row


def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','full'),default='dry');ap.add_argument('--worlds',type=int,default=8)
    ap.add_argument('--paths',type=int,default=64);ap.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    ap.add_argument('--checkpoint',default=str(rt.OUT/'runout_actor/stream/best.pt'))
    ap.add_argument('--seed-base',type=int,default=1830901)
    ap.add_argument('--run-name',choices=('first_runout','two_runouts'),default='first_runout');args=ap.parse_args()
    OUT=OUT/args.run_name
    torch.set_num_threads(1);start=time.perf_counter();folder=OUT/args.stage;folder.mkdir(parents=True,exist_ok=True)
    path=Path(args.checkpoint);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=dict(status='RUNNING',checkpoint=str(path),checkpoint_sha256=digest,args=vars(args),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),recovery_seeds={str(j):args.seed_base+(100000 if args.stage=='dry' else 0)+j for j in (2,3)},
        conditional_recovery=True,full_encoder_v2=False)
    rt.dump(folder/'manifest.json',manifest)
    try:
        if args.stage=='full':
            dry=json.loads((OUT/'dry/manifest.json').read_text())
            if dry['status']!='COMPLETE' or dry['checkpoint_sha256']!=digest or dry['source_sha256']!=manifest['source_sha256']:raise RuntimeError('Run CPU calibration for this exact checkpoint and code first.')
        elif args.device!='cpu':raise ValueError('The dry run must use CPU.')
        manifest['filter_control_error']=filter_controls()
        actor,saved=load(path,args.device);manifest['actor_version']=saved['version']
        rows=[run_world(j,i,args,actor) for j in (2,3) for i in range(1 if args.stage=='dry' else args.worlds)]
        summary={}
        for j in (2,3):
            group=[r for r in rows if r['products']==j];mse_e=np.mean([r['exact_mse'] for r in group],0);mse_n=np.mean([r['neural_mse'] for r in group],0)
            coverage=np.mean([r['neural_coverage'] for r in group],0);relative=[float((n-e)/e) if e>1e-12 else None for e,n in zip(mse_e,mse_n)]
            summary[str(j)]=dict(exact_rmse=np.sqrt(mse_e).tolist(),neural_rmse=np.sqrt(mse_n).tolist(),fractional_mse_increase=relative,
                exact_coverage=np.mean([r['exact_coverage'] for r in group],0).tolist(),neural_coverage=coverage.tolist(),
                mean_policy_tv=float(np.mean([r['mean_policy_tv'] for r in group])),
                conditional_cost_budget_passed=bool(relative[1] is not None and relative[1]<=.1 and coverage[1]>=.85),
                consumption_grid_resolution_limited=bool(mse_e[0]<1e-12))
        manifest.update(status='COMPLETE',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),summary=summary)
        print(json.dumps(summary),flush=True)
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(folder/'manifest.json',manifest)


if __name__=='__main__':main()
