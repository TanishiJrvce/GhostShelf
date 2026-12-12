"""New training-world data only. No actor or training launch; histories need approval."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from diagnose_phase4_fresh_recovery15000 import ROOT,RUN,setup
from phase4_background_budget import register
from phase4_history_data import independent_world,full_menus,reference_from_record
from phase4_complete_world import complete_world,prepare_complete
from phase4_batched_history_targets import batched_control
from prepare_phase4_generalisation import record,dump,sha
from phase4_io import save_torch
from calibrate_phase4_downstream import histories
from phase4_observed_history import compile_observations,score_observations

OUT=ROOT/'data/simulated/phase4/expanded_training_2000'
REPORT=RUN/'followup_ABC/B'


def registry():
    p=OUT/'registry.json'
    if p.exists():return json.loads(p.read_text())
    old=json.loads((ROOT/'results/p4/generalisation_copies/inventory.json').read_text())
    known=set(old['known_seed_registry'])|set(old['excluded_seeds'])
    for key in ('training','fresh','historical'):
        known.update(int(x['seed']) for x in old[key])
    # All saved manifest seed fields, including later diagnostic fixtures.
    def visit(value):
        if isinstance(value,dict):
            for key,v in value.items():
                if key=='seed' and isinstance(v,int):known.add(v)
                elif isinstance(v,(dict,list)):visit(v)
        elif isinstance(value,list):
            for v in value:visit(v)
    for base in (ROOT/'data/simulated/phase4',ROOT/'results/p4'):
        for path in base.rglob('*manifest.json'):
            try:visit(json.loads(path.read_text()))
            except (json.JSONDecodeError,UnicodeError):continue
    rows=[dict(products=j,seed=base+10*i,generator_seed=base+10*i+j) for i in range(1000) for j,base in ((2,1000000001),(3,1100000001))]
    ids={r['seed'] for r in rows};gen={r['generator_seed'] for r in rows}
    if len(ids)!=2000 or len(gen)!=2000 or ids&known or gen&known or ids&gen:raise RuntimeError('Expanded-world seed collision')
    result=dict(worlds=rows,counts={'2':1000,'3':1000},known_seeds_checked=len(known),existing_overlap=0,
         generator='independent_world(seed+products,products); full_menus(index0); same full0.5-step usage and K0:0.5:4 grid',
         sigma_prior='Uniform0.05–0.30',histories_per_world=8,source={n:sha(ROOT/'scripts'/n) for n in ('phase4_history_data.py','phase4_complete_world.py','phase4_batched_history_targets.py','phase4_scenarios.py')},history_build_authorized=False)
    dump(p,result);return result


@torch.no_grad()
def build(row,validate=False):
    seed,j=row['seed'],row['products'];folder=OUT/f'J{j}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    end=folder/'manifest.json'
    if end.exists():
        v=json.loads(end.read_text())
        if v['status']!='COMPLETE':raise RuntimeError('World manifest incomplete')
        for c in v['candidates']:
            if sha(folder/c['file'])!=c['sha256']:raise RuntimeError('Policy shard checksum mismatch')
        return v
    tick=time.perf_counter();rng=np.random.default_rng(seed);base=independent_world(seed+j,j);menus=full_menus(base,0,rng)
    usages=np.arange(.5,base.items[0].capacity/2+.01,.5).tolist();ks=np.arange(0,4.01,.5).tolist();entries=[];identity_error=0.;scalar_TV=None
    for ui,usage in enumerate(usages):
        s=replace(base,items=(replace(base.items[0],usage=usage),)+base.items[1:],shared_order_cost=0.)
        independent,_=complete_world(s,menus,'cpu')
        if validate and ui==0:
            comparison,_=complete_world(replace(s,shared_order_cost=.5),menus,'cpu');clone=dict(independent);clone['shared']=torch.tensor([.5],dtype=independent['shared'].dtype)
            if set(clone)!=set(comparison):raise RuntimeError('Independent baseline reuse changed world contract')
            identity_error=max(float((clone[k].double()-comparison[k].double()).abs().max()) for k in clone)
            if identity_error>1e-12:raise RuntimeError('K-independent baseline reuse is not exact')
        for ki,k in enumerate(ks):
            ci=ui*len(ks)+ki;dest=folder/f'candidate_{ci:03d}.pt';meta=dest.with_suffix('.json')
            if dest.exists() and meta.exists():
                v=json.loads(meta.read_text())
                if sha(dest)!=v['sha256']:raise RuntimeError('Saved candidate checksum mismatch')
                entries.append(v);continue
            start=time.perf_counter();w=dict(independent);w['shared']=torch.tensor([k],dtype=independent['shared'].dtype)
            m=prepare_complete(w);[(p,l)],iterations=batched_control([m]);r=record(w,m,p,l)
            if validate and ui==0 and ki==1:
                from phase4_train_joint_value import control_target
                from phase4_joint_value import soft_policy_from_table
                value,_=control_target(m);pp,_,_=soft_policy_from_table(m,value);columns=torch.nonzero(m['valid'].any((0,1)))[:,0]
                scalar_TV=float((r['teacher']-pp[:,:,columns]).abs().sum(-1).max()/2)
                if scalar_TV>1e-8:raise RuntimeError('New CPU exact-policy path disagrees with scalar solver')
            save_torch(dest,r);v=dict(candidate=ci,usage=usage,K=k,file=dest.name,sha256=sha(dest),bytes=dest.stat().st_size,
                seconds=time.perf_counter()-start,iterations=iterations,states=len(r['stocks']),actions=len(r['actions']),
                stationary_residual=r['stationary_check']['residual'],normalization_error=float((r['teacher'].sum(-1)-1).abs().max()))
            if v['stationary_residual']>1e-9 or v['normalization_error']>1e-10:raise RuntimeError('Exact policy/occupancy accuracy check failed')
            dump(meta,v);entries.append(v);dump(REPORT/'policy_progress.json',dict(status='RUNNING',seed=seed,products=j,candidates_done=len(entries),candidates_total=len(usages)*len(ks)))
    result=dict(status='COMPLETE',seed=seed,products=j,coordinates=[usages,ks],scenario=asdict(base),menus=menus,
        candidates=entries,seconds=time.perf_counter()-tick,bytes=sum(x['bytes'] for x in entries),CPU_only=True,priority='IDLE',
        baseline_reuse_max_error=identity_error,scalar_reference_max_TV=scalar_TV,all_states_and_candidates_retained=True)
    dump(end,result);return result


@torch.no_grad()
def history_estimate(world):
    tick=time.perf_counter();folder=OUT/f"J{world['products']}_{world['seed']}";rng=np.random.default_rng(world['seed']+7000000)
    truth=int(rng.integers(len(world['candidates'])));r=torch.load(folder/world['candidates'][truth]['file'],map_location='cpu',weights_only=True,mmap=True)
    q,p,stocks=histories(reference_from_record(r),r['teacher'].numpy(),8,156,world['seed']+8000000)
    ll=[];plan_tensor_bytes=0
    for c in world['candidates']:
        r=torch.load(folder/c['file'],map_location='cpu',weights_only=True,mmap=True);plan,query=compile_observations(r,q,p,prefixes=(156,));ll.append(score_observations(query,plan,prefixes=(156,))[0].numpy())
        plan_tensor_bytes+=sum(v.numel()*v.element_size() for v in plan.values() if isinstance(v,torch.Tensor))
    ll=np.stack(ll,-1);posterior=np.exp(ll-np.logaddexp.reduce(ll,axis=-1,keepdims=True))
    if not np.isfinite(ll[:,truth]).all() or not np.allclose(posterior.sum(-1),1,atol=1e-12):raise RuntimeError('Exact history target check failed')
    dest=REPORT/f"history_estimate_J{world['products']}.npz"
    with dest.open('wb') as f:np.savez_compressed(f,quantities=q,prices=p,true_stock=stocks,exact_loglikelihood=ll,exact_posterior=posterior,truth_candidate=np.array(truth))
    return dict(products=world['products'],seed=world['seed'],histories=8,weeks=156,seconds=time.perf_counter()-tick,
         compact_target_bytes=dest.stat().st_size,uncompressed_production_plan_tensor_bytes=plan_tensor_bytes,sha256=sha(dest),
         scope='Two estimation fixtures only; bulk history generation is not authorized and is not launched')


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('estimate','build_policies'),required=True);args=p.parse_args();setup();register('expanded_worlds_'+args.stage);OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);spec=registry()
    if args.stage=='estimate':
        worlds=[build(next(r for r in spec['worlds'] if r['products']==j),True) for j in (2,3)]
        history=[history_estimate(w) for w in worlds]
        result=dict(status='CPU_CHECK_PASS',policy_worlds=worlds,history_estimates=history,free_disk_bytes=shutil.disk_usage(OUT).free,
                    target_worlds_per_size=1000,histories_per_world=8,histories_bulk_authorized=False,
                    projected_policy_seconds=sum(w['seconds']*1000 for w in worlds),projected_policy_bytes=sum(w['bytes']*1000 for w in worlds),
                    projected_history_seconds=sum(w['seconds']*1000 for w in history),projected_compact_history_bytes=sum(w['compact_target_bytes']*1000 for w in history),
                    projected_production_plan_tensor_bytes=sum(w['uncompressed_production_plan_tensor_bytes']*1000 for w in history),
                    estimate_limit='One full candidate-grid world per basket size; timings/disk vary materially with capacities and pack menus. Existing32 fresh-world policy sizes provide a broader disk comparison.')
        dump(REPORT/'estimates.json',result);print(json.dumps({k:v for k,v in result.items() if k!='policy_worlds'}),flush=True);return
    estimates=json.loads((REPORT/'estimates.json').read_text())
    if estimates['status']!='CPU_CHECK_PASS':raise RuntimeError('CPU estimation/correctness run must pass')
    if not (REPORT/'estimates_reported.json').exists():raise RuntimeError('Report estimates to owner before starting expanded policy build')
    from hold_phase4_system_awake import SystemAwake
    done=0
    with SystemAwake() as awake:
        dump(REPORT/'awake_request.json',dict(record=awake.record,scope='Prevent sleep during authorized data-only build; forced shutdown/power loss still possible'))
        for row in spec['worlds']:
            build(row);done+=1;dump(REPORT/'build_status.json',dict(status='RUNNING',worlds_done=done,worlds_total=2000,CPU_only=True,history_build_started=False))
    dump(REPORT/'build_status.json',dict(status='COMPLETE',worlds_done=2000,worlds_total=2000,history_build_started=False))


if __name__=='__main__':main()
