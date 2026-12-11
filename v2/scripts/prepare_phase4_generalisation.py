"""Copy-only full-policy data preparation. This script never trains an actor.

Existing history grids are materialised without changing their candidate worlds.
New evaluation grids and sample draws are pinned before any training. Each world
is independently saved so an interruption does not discard completed solves.
"""
import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from phase4_io import save_torch
from phase4_complete_world import complete_world, prepare_complete
from phase4_batched_history_targets import batched_control
from phase4_history_data import independent_world, full_menus, stationary_weights, reference_from_record
from phase4_conditioned_runout import single_conditions
from hold_phase4_system_awake import SystemAwake

OUT=rt.OUT/'generalisation_copies'
HISTORICAL=set(range(1550931,1550935))|set(range(1551931,1551935))
SELECTION=set(range(1740831,1740847))|set(range(1740931,1740947))
FORBIDDEN=HISTORICAL|SELECTION|{1740946}


def dump(path,value):
    # Unlike an ordinary buffered status write, fsync before the atomic replace
    # preserves the completed preparation record through a sudden power loss.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending')
    with pending.open('w',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    pending.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory():
    if (OUT/'inventory.json').exists():return json.loads((OUT/'inventory.json').read_text())
    OUT.mkdir(parents=True,exist_ok=True);rows={};known=set(FORBIDDEN);excluded=[]
    sources=[]
    for folder in ('history_windows_v2','history_windows_two_v2','extended_runout_history/training_history'):
        for manifest in sorted((rt.DATA/folder).rglob('manifest.json')):
            meta=json.loads(manifest.read_text());spec=meta.get('spec',{})
            if 'seed' not in spec:continue
            known.add(int(spec['seed']))
            if meta.get('status')!='COMPLETE':
                excluded.append(dict(path=str(manifest),reason='not COMPLETE'));continue
            if (manifest.parent/'data.pt').exists():sources.append(manifest.parent/'data.pt')
    for source in sources:
        g=torch.load(source,weights_only=True,map_location='cpu');seed=int(g['seed']);j=int(g['products']);known.add(seed)
        if seed in FORBIDDEN:continue
        key=(j,seed)
        if key in rows:continue
        rows[key]=store_grid(g,source,'training')
        del g
    for source in sorted((rt.DATA/'history_training/stream').glob('*/data.pt')):
        data=torch.load(source,weights_only=True,map_location='cpu')
        for g in data.get('groups',[]):
            seed=int(g['seed']);j=int(g['products']);known.add(seed)
            if seed not in FORBIDDEN and (j,seed) not in rows:rows[j,seed]=store_grid(g,source,'training')
        del data
    # Search seed metadata, not outcomes, to prevent new evaluation seeds being
    # reused from older phases/fixtures. No result value selects these worlds.
    for base in (rt.DATA,rt.OUT):
        for path in base.rglob('manifest.json'):
            try:meta=json.loads(path.read_text())
            except (ValueError,UnicodeError):continue
            def visit(value):
                if isinstance(value,dict):
                    for k,v in value.items():
                        if k=='seed' and isinstance(v,int):known.add(v)
                        elif isinstance(v,(dict,list)):visit(v)
                elif isinstance(value,list):
                    for v in value:visit(v)
            visit(meta)
    fresh=[]
    for j,base in ((2,830000001),(3,840000001)):
        for offset in range(16):
            seed=base+offset
            if seed in known or seed+j in known:raise RuntimeError('Fresh seed collides with existing metadata')
            rng=np.random.default_rng(seed);scenario=independent_world(seed+j,j);menus=full_menus(scenario,0,rng)
            usages=np.arange(.5,scenario.items[0].capacity/2+.01,.5).tolist();costs=np.arange(0,4.01,.5).tolist()
            candidates=[]
            for usage in usages:
                for k in costs:
                    s=replace(scenario,items=(replace(scenario.items[0],usage=usage),)+scenario.items[1:],shared_order_cost=k)
                    w,_=complete_world(s,menus,'cpu');candidates.append(dict(world=w))
            g=dict(seed=seed,products=j,coordinates=(usages,costs),records=candidates)
            fresh.append(store_grid(g,None,'fresh'))
    historical=[]
    for manifest in sorted((rt.DATA/'extended_runout_history/training_history').glob('*/manifest.json')):
        spec=json.loads(manifest.read_text()).get('spec',{})
        if spec.get('seed') in HISTORICAL:
            g=torch.load(manifest.with_name('data.pt'),weights_only=True,map_location='cpu')
            historical.append(store_grid(g,manifest.with_name('data.pt'),'historical_seen_by_step400_trunk'))
    if len(historical)!=8:raise RuntimeError('Historical reference must contain exactly the eight excluded worlds')
    training=sorted(rows.values(),key=lambda r:(r['products'],r['seed']))
    seeds={r['seed'] for r in training};fresh_seeds={r['seed'] for r in fresh}
    if seeds&FORBIDDEN or seeds&fresh_seeds or fresh_seeds&known:raise RuntimeError('World split overlap')
    result=dict(status='FIXED_BEFORE_TRAINING',training=training,fresh=fresh,historical=historical,
                training_counts={str(j):sum(r['products']==j for r in training) for j in (2,3)},
                training_state_cells={str(j):sum(r['state_cells'] for r in training if r['products']==j) for j in (2,3)},
                fresh_seeds={str(j):[r['seed'] for r in fresh if r['products']==j] for j in (2,3)},
                excluded_seeds=sorted(FORBIDDEN),training_exclusion_overlap=0,fresh_existing_seed_overlap=0,
                incomplete_sources=excluded,known_seed_registry=sorted(known),
                retained_policy_note='Full action policies are rebuilt for likelihood-only grids; no fitted projection is an exact target.',
                source_sha256=sha(__file__),cap_hours=None,training_started=False,
                training_initialisation='Requested update0 trunk only, reinitialised tanh G/phi heads; no later pilot weights',
                baseline_exception='Owner explicitly requests step400 as a frozen reporting baseline, never as a training target or initializer')
    dump(OUT/'inventory.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('training','fresh','historical','known_seed_registry')}),flush=True)
    return result


def store_grid(g,source,role):
    seed=int(g['seed']);j=int(g['products']);coordinates=[list(map(float,c)) for c in g['coordinates']]
    if coordinates[1]!=[i*.5 for i in range(9)] or len(g['records'])!=len(coordinates[0])*9:
        raise RuntimeError(f'Incomplete candidate grid: {seed}')
    records=[dict(world={k:v.cpu() for k,v in r['world'].items()}) for r in g['records']]
    path=OUT/'grids'/f'{role}_{j}_{seed}.pt'
    save_torch(path,dict(seed=seed,products=j,coordinates=coordinates,records=records,role=role))
    w=records[0]['world'];stocks=int(torch.prod((w['context'][0,:,5]*2+1).long()))
    return dict(seed=seed,products=j,role=role,grid=str(path),coordinates=coordinates,candidates=len(records),
                stocks_per_candidate=stocks,state_cells=stocks*3*len(records),
                source=str(source) if source else 'fresh independent_world(seed+products), full_menus(index0)',grid_sha256=sha(path))


def record(w,m,p,logs):
    j=w['money'].shape[1];columns=torch.nonzero(m['valid'].any((0,1)))[:,0];actions=m['actions'][columns]
    physical=torch.stack([w['quantities'][0,k,actions[:,k]] for k in range(j)],-1)
    transition=w['transition'][0].double();transition=transition/transition.sum(-1,keepdim=True)
    r=dict(world={k:v.cpu() for k,v in w.items()},stocks=m['stocks'].cpu(),prices=m['prices'].cpu(),
           inventory=m['inventory'].cpu(),actions=actions.cpu(),physical_quantities=physical.cpu(),
           next_indices=m['next'][:,columns].cpu(),transition=transition.cpu(),teacher=p[:,:,columns].cpu(),
           teacher_logs=logs[:,:,columns].cpu())
    mass_error=float((r['teacher'].sum(-1)-1).abs().max())
    if mass_error>1e-10:raise RuntimeError('Full teacher policy failed normalization')
    occupancy,diagnostic=stationary_weights(reference_from_record(r),r['teacher'].numpy())
    r.update(occupancy=occupancy,stationary_check=diagnostic,teacher_mass_error=mass_error)
    single_conditions(r['world'])
    return r


def sample_indices(r,seed,candidate):
    # Fixed 32 uniforms and 32 true-occupancy draws per candidate. Every K/
    # consumption candidate is represented. Same samples for both actors and
    # the frozen baseline. 70/30 is training only; report pure measures apart.
    rng=np.random.default_rng([20261231,seed,candidate]);n=len(r['stocks'])
    uniform=np.full(n,1/n);stationary=(r['occupancy'].numpy()-.3/n)/.7
    if stationary.min() < -1e-14:raise RuntimeError('Invalid exact stationary weights')
    stationary=np.maximum(stationary,0);stationary/=stationary.sum()
    ids={name:rng.choice(n,32,replace=True,p=weights).tolist() for name,weights in [('uniform',uniform),('occupancy',stationary)]}
    # Strata labels are derived once; they never alter training weights.
    cover=r['stocks'].double()/r['world']['context'][0,:,4].double()
    tied=torch.isclose(cover,cover.min(-1,keepdim=True).values,atol=1e-10,rtol=0).sum(-1)>=2
    return dict(indices=ids,tied=tied.tolist())


@torch.no_grad()
def build_world(row,device):
    path=OUT/'policies'/f"{row['role']}_{row['products']}_{row['seed']}.pt"
    if path.exists():
        meta=json.loads(path.with_suffix('.json').read_text())
        if meta['status']!='COMPLETE' or meta['grid_sha256']!=row['grid_sha256']:raise RuntimeError('Policy provenance mismatch')
        return meta
    started=time.perf_counter();group=torch.load(row['grid'],weights_only=True,map_location='cpu');records=[];samples=[]
    for first in range(0,len(group['records']),2):
        worlds=[{k:v.to(device) for k,v in item['world'].items()} for item in group['records'][first:first+2]]
        models=[prepare_complete(w) for w in worlds];targets,iterations=batched_control(models)
        for offset,(w,m,(p,logs)) in enumerate(zip(worlds,models,targets)):
            index=first+offset;r=record(w,m,p,logs);records.append(r);samples.append(sample_indices(r,row['seed'],index))
        del models,targets,worlds
        dump(OUT/'data_progress.json',dict(status='BUILDING_POLICIES',seed=row['seed'],products=row['products'],role=row['role'],
                                         candidates_done=len(records),candidates_total=len(group['records']),seconds=time.perf_counter()-started))
    save_torch(path,dict(**{k:group[k] for k in ('seed','products','coordinates','role')},records=records,samples=samples))
    meta=dict(status='COMPLETE',seed=row['seed'],products=row['products'],role=row['role'],grid_sha256=row['grid_sha256'],
              candidates=len(records),seconds=time.perf_counter()-started,bytes=path.stat().st_size,device=device,
              evaluation_draws_per_candidate_per_measure=32,policy_sha256=sha(path))
    dump(path.with_suffix('.json'),meta);return meta


def dry_run(spec):
    from phase4_train_joint_value import control_target
    from phase4_joint_value import soft_policy_from_table
    rows=[]
    for j in (2,3):
        source=next(r for r in spec['fresh'] if r['products']==j)
        g=torch.load(source['grid'],weights_only=True,map_location='cpu');w=g['records'][4]['world']
        tick=time.perf_counter();m=prepare_complete(w);[(p,l)],_=batched_control([m]);value,_=control_target(m);q,_,_=soft_policy_from_table(m,value)
        error=float((p-q).abs().sum(-1).max()/2)
        if error>1e-8:raise RuntimeError('Batched/scalar CPU target mismatch')
        r=record(w,m,p,l);rows.append(dict(products=j,seconds=time.perf_counter()-tick,max_policy_TV=error,
             states=len(r['stocks']),stationary_residual=r['stationary_check']['residual'],normalization_error=r['teacher_mass_error']))
    result=dict(status='PASS',rows=rows,source_sha256=sha(__file__),scope='Data correctness/runtime only; no actor training')
    dump(OUT/'data_cpu_check.json',result);print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('inventory','cpu','data'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--fresh-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with SystemAwake():
        spec=inventory()
        if a.stage=='cpu':dry_run(spec)
        elif a.stage=='data':
            check=json.loads((OUT/'data_cpu_check.json').read_text())
            if check['status']!='PASS' or check['source_sha256']!=sha(__file__):raise RuntimeError('Current data CPU dry run required')
            rows=spec['fresh']+([] if a.fresh_only else spec['historical']+spec['training']);start=time.perf_counter()
            done=[]
            for row in rows:
                done.append(build_world(row,a.device))
                dump(OUT/'data_manifest.json',dict(status='RUNNING',worlds_done=len(done),worlds_total=len(rows),last=done[-1],training_started=False))
            dump(OUT/'data_manifest.json',dict(status='COMPLETE',worlds_done=len(done),worlds_total=len(rows),seconds=time.perf_counter()-start,
                 fresh_generation_seconds=sum(r['seconds'] for r in done if r['role']=='fresh'),training_started=False))


if __name__=='__main__':main()
