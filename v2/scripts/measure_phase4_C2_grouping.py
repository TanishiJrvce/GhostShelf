"""CPU-only stored single-history gradients and additive-pair measurements.

The running original timing sweep is not edited. Every gradient uses the same
checkpoint15000, with no optimizer movement. Stored gradients allow the
bootstrap to run without further decoder evaluations.
"""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
import preflight_phase4_C2_balanced as old
import phase4_head4_full_objective as core
from diagnose_phase4_fresh_recovery15000 import setup,sha
from phase4_background_budget import register
from phase4_conditioned_runout import single_conditions
from phase4_posterior_supervision import subset_histories
from preflight_phase4_head4_full_objective import actor
from prepare_phase4_generalisation import dump

OUT=old.OUT/'additions'
SEED=20270303
DRAWS=10000


def registry(spec,index):
    sets={j:{r['seed'] for r in spec['training'] if r['products']==j} for j in (2,3)};rows=[]
    rng=np.random.default_rng(SEED)
    for j in (2,3):
        candidates=[]
        for key,path in sorted(index.items()):
            jj,seed=map(int,key.split('_'))
            if jj==j and seed in sets[j]:candidates.append(dict(products=j,seed=seed,path=path))
        if len(candidates)<16:raise RuntimeError('Need16 genuine existing training worlds per size')
        for i in rng.choice(len(candidates),16,replace=False):
            rows.append(dict(candidates[int(i)],histories=rng.choice(8,4,replace=False).tolist()))
    manifest=dict(checkpoint=15000,checkpoint_sha256=sha(core.RUN/'checkpoints/step_015000.pt'),worlds=rows,
        seed=SEED,bootstrap_draws=DRAWS,optimizer_movement=False,single_history_gradient_count=128,
        source={s:sha(core.ROOT/'scripts'/s) for s in ('measure_phase4_C2_grouping.py','preflight_phase4_C2_balanced.py','phase4_head4_full_objective.py')})
    p=OUT/'manifest.json'
    if p.exists() and json.loads(p.read_text())!=manifest:raise RuntimeError('Grouping measurement manifest changed')
    dump(p,manifest);return rows


def group(row,ids):
    g=torch.load(row['path'],map_location='cpu',weights_only=True,mmap=True);g=subset_histories(g,ids);g['_history_ids']=ids
    for r in g['records']:single_conditions(r['world'])
    return g


def gradient_file(row,h):return OUT/f"gradients/J{row['products']}_{row['seed']}_h{h}.npz"


def gradient(a,row,h):
    path=gradient_file(row,h);meta=path.with_suffix('.json')
    if meta.exists():
        v=json.loads(meta.read_text())
        if sha(path)!=v['sha256']:raise RuntimeError('Stored posterior gradient checksum mismatch')
        return v
    start=time.perf_counter();g=group(row,[h]);grad,value,detail=old.posterior(a,[g],row['products'])
    vector=torch.cat([v.detach().cpu().double().flatten() for v in grad]).numpy()
    if not np.isfinite(vector).all():raise RuntimeError('Nonfinite individual history gradient')
    path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.pending')
    with tmp.open('wb') as f:np.savez_compressed(f,gradient=vector)
    tmp.replace(path)
    v=dict(seed=row['seed'],products=row['products'],history=h,seconds=time.perf_counter()-start,
        posterior_loss=value,raw_norm=float(np.linalg.norm(vector)),parameters=len(vector),sha256=sha(path),
        checkpoint=15000,optimizer_movement=False,J3_aggregate_multiplier=2 if row['products']==3 else 1,posterior_details=detail)
    dump(meta,v);return v


def resample_indices(rng,h,draws,distinct):
    if distinct:
        worlds=np.array([rng.choice(16,h,replace=False) for _ in range(draws)])
    else:worlds=np.broadcast_to(rng.integers(16,size=(draws,1)),(draws,h))
    histories=rng.integers(4,size=(draws,h))
    return worlds*4+histories


def errors(gram,indices):
    weights=np.zeros((len(indices),64));np.add.at(weights,(np.arange(len(indices))[:,None],indices),1/indices.shape[1])
    squared=np.einsum('bi,ij,bj->b',weights,gram,weights,optimize=True)
    if squared.min() < -1e-8*max(float(abs(gram).max()),1.):raise RuntimeError('Invalid bootstrap Gram quadratic')
    return np.sqrt(np.maximum(squared,0))


def bootstrap(rows,j):
    selected=[r for r in rows if r['products']==j];vectors=[]
    for row in selected:
        for h in row['histories']:
            with np.load(gradient_file(row,h),allow_pickle=False) as z:vectors.append(z['gradient'])
    v=np.stack(vectors);mean=v.mean(0);denom=float(np.linalg.norm(mean))
    if denom==0:raise RuntimeError('Overall posterior gradient mean is zero; relative error undefined')
    centered=v-mean;gram=centered@centered.T;results={}
    for h in (4,8):
        rng=np.random.default_rng(SEED+j*100+h)
        same=errors(gram,resample_indices(rng,h,DRAWS,False))/denom
        distinct=errors(gram,resample_indices(rng,h,DRAWS,True))/denom
        delta=distinct-same;se=float(delta.std(ddof=1)/np.sqrt(DRAWS));difference=float(delta.mean())
        clear='distinct_worlds' if difference+1.96*se<0 else 'one_world' if difference-1.96*se>0 else None
        results[str(h)]=dict(one_world=old.dist(same),distinct_worlds=old.dist(distinct),
            expected_relative_error_one_world=float(same.mean()),expected_relative_error_distinct_worlds=float(distinct.mean()),
            difference_distinct_minus_one=difference,Monte_Carlo_SE_of_difference=se,Monte_Carlo_95interval=[difference-1.96*se,difference+1.96*se],
            clearly_lower_variance_grouping=clear,draws=DRAWS)
    result=dict(products=j,overall_mean_norm=denom,gradient_count=64,world_count=16,histories_per_world=4,results=results,
        same_world_resampling='Bootstrap WITH replacement from4 observed histories; H8 is not8 distinct stored histories',
        distinct_world_resampling='H distinct worlds sampled without replacement; one of4 stored histories per world',
        interpretation='Empirical16-world gradient population. Monte Carlo interval measures resampling error, not uncertainty about all possible worlds.',
        optimizer_movement=False)
    dump(OUT/f'variance_J{j}.json',result);return result


def master_batch(spec,rng):
    batches=[]
    for j in (2,3):
        pool=[r for r in spec['training'] if r['products']==j];chosen=rng.choice(len(pool),16,replace=False)
        records=[];selections=[];importance=[];pairs=[];identities=[];parents=[]
        modes=['K_plus_0.5']*4+['usage_plus_0.5']*2+['single']*10
        for parent,index in enumerate(chosen):
            row=pool[int(index)];g=core.grid(row['seed'],j);nu,nk=map(len,g['coordinates']);mode=modes[parent]
            if mode=='K_plus_0.5':
                u=int(rng.integers(nu));k=int(rng.integers(nk-1));ids=[u*nk+k,u*nk+k+1]
            elif mode=='usage_plus_0.5':
                u=int(rng.integers(nu-1));k=int(rng.integers(nk));ids=[u*nk+k,(u+1)*nk+k]
            else:ids=[int(rng.integers(len(g['records'])))]
            rs=[g['records'][i] for i in ids];mu=torch.stack([r['occupancy'] for r in rs]).mean(0)
            states=torch.tensor(rng.choice(len(mu),32,p=mu.numpy()),dtype=torch.long)
            if len(ids)==2:pairs.append((len(records),len(records)+1,mode))
            for ci,r in zip(ids,rs):
                records.append(r);selections.append(states);importance.append(r['occupancy'][states]/mu[states]);parents.append(parent)
                identities.append(dict(seed=row['seed'],products=j,candidate=ci,mode=mode,states=states.tolist(),parent=parent))
        batches.append(dict(products=j,records=records,selections=selections,importance=importance,pairs=pairs,identities=identities,parents=parents))
    return batches


def variant(master,name):
    kept=set(range(16)) if name=='additive' else {0,4,*range(6,16)} if name=='small' else set(range(8))
    output=[]
    for raw in master:
        ids=[i for i,parent in enumerate(raw['parents']) if parent in kept];mapping={old_id:new for new,old_id in enumerate(ids)}
        row={key:[raw[key][i] for i in ids] for key in ('records','selections','importance','identities')}
        row.update(products=raw['products'],pairs=[(mapping[a],mapping[b],mode) for a,b,mode in raw['pairs'] if a in mapping and b in mapping])
        expected={'small':(14,2,12),'replacement':(14,6,8),'additive':(22,6,16)}[name]
        if (len(ids),len(row['pairs']),len({x['seed'] for x in row['identities']}))!=expected:raise RuntimeError('Pair variant world contract failed')
        output.append(row)
    return output


def timing_groups(rows,j,h,mode,repeat):
    eligible=[r for r in rows if r['products']==j];rng=np.random.default_rng(SEED+50000+j*100+repeat)
    chosen=rng.choice(16,h if mode=='distinct_worlds' else 1,replace=False)
    return [group(eligible[int(i)],[repeat%8] if mode=='distinct_worlds' else rng.choice(8,h,replace=False).tolist()) for i in chosen]


def measure_times(a,spec,rows):
    policy=[];hist=[]
    for repeat in range(3):
        master=master_batch(spec,np.random.default_rng(SEED+90000+repeat))
        for name in ('small','replacement','additive'):
            path=OUT/f'pair_time_{name}_{repeat}.json'
            if path.exists():policy.append(json.loads(path.read_text()));continue
            tick=time.perf_counter();g,l=core.policy_components(a,variant(master,name),'cpu',4)
            value=dict(variant=name,repeat=repeat,seconds=time.perf_counter()-tick,loss=l,
                logical_worlds_per_size=22 if name=='additive' else 14,distinct_worlds_per_size={'small':12,'replacement':8,'additive':16}[name],
                state_draws_retained_between_variants=True)
            dump(path,value);policy.append(value)
        for j in (2,3):
            for h in (4,8):
                for mode in ('one_world','distinct_worlds'):
                    path=OUT/f'history_time_J{j}_H{h}_{mode}_{repeat}.json'
                    if path.exists():hist.append(json.loads(path.read_text()));continue
                    tick=time.perf_counter();gs=timing_groups(rows,j,h,mode,repeat);g,l,d=old.posterior(a,gs,j)
                    value=dict(products=j,histories=h,grouping=mode,repeat=repeat,seconds=time.perf_counter()-tick,
                        raw_norm=core.norm(g),loss=l,history_worlds=[x['seed'] for x in gs],actual_distinct_histories=True)
                    dump(path,value);hist.append(value)
                    dump(OUT/'progress.json',dict(stage='ADDED_TIMINGS',policy_cases_done=len(policy),history_cases_done=len(hist),history_cases_total=24,last=value))
    dump(OUT/'timing_summary.json',dict(status='COMPLETE',policy=policy,histories=hist,
        scope='Separate measured policy and posterior gradient components; sum is update estimate until selected combined-update verification'))
    return policy,hist


def choose(variances,policy,hist):
    settings={};costs={}
    for j in (2,3):
        options=[]
        for h in (8,4):
            v=variances[j]['results'][str(h)];preferred=v['clearly_lower_variance_grouping']
            for name in ('additive','replacement','small'):
                ps=max(r['seconds'] for r in policy if r['variant']==name)
                for mode in ('distinct_worlds','one_world'):
                    hs=max(r['seconds'] for r in hist if r['products']==j and r['histories']==h and r['grouping']==mode)
                    costs[f'J{j}_H{h}_{mode}_{name}']=ps+hs
                    if ps+hs<600 and preferred is not None:
                        error=v['expected_relative_error_'+mode]
                        options.append(dict(histories=h,grouping=mode,pair_variant=name,estimated_max_update_seconds=ps+hs,
                            expected_relative_gradient_error=error,variance_preferred=(mode==preferred)))
        if not options:settings[str(j)]=None;continue
        # Additive pairs are required whenever a measured configuration fits.
        additive=[o for o in options if o['pair_variant']=='additive'];pool=additive or [o for o in options if o['pair_variant']=='replacement'] or options
        preferred=[o for o in pool if o['variance_preferred']];pool=preferred or pool
        settings[str(j)]=min(pool,key=lambda x:x['expected_relative_gradient_error'])
    result=dict(status='CHOICES_REQUIRE_COMBINED_CPU_CHECK' if all(settings.values()) else 'NO_CLEAR_FEASIBLE_CHOICE_REPORT',settings=settings,
        measured_component_sum_seconds=costs,ten_minute_limit_seconds=600,variance_clarity_rule='95% Monte Carlo interval for expected-error difference excludes0; MC uncertainty only',
        pair_rule='Prefer additive if under600s, otherwise replacement; retain measured cost of all3 options',production_training_authorized=False)
    dump(OUT/'proposed_settings.json',result);return result


def check(spec,index,rows):
    rng=np.random.default_rng(SEED);v=rng.normal(size=(64,7));mean=v.mean(0);center=v-mean;gram=center@center.T
    ids=resample_indices(rng,8,25,True);fast=errors(gram,ids);slow=np.linalg.norm(v[ids].mean(1)-mean,axis=-1)
    err=float(abs(fast-slow).max())
    if err>1e-12:raise RuntimeError('Bootstrap Gram calculation changed gradient norm')
    master=master_batch(spec,np.random.default_rng(SEED))
    for name in ('small','replacement','additive'):
        for raw in variant(master,name):
            for r,ids,weight,identity in zip(raw['records'],raw['selections'],raw['importance'],raw['identities']):
                match=next(i for i,x in enumerate(master[raw['products']-2]['identities']) if x==identity)
                if not torch.equal(ids,master[raw['products']-2]['selections'][match]) or not torch.equal(weight,master[raw['products']-2]['importance'][match]):raise RuntimeError('Variant changed retained states or importance')
    a=actor('cpu');pilots=[gradient(a,next(r for r in rows if r['products']==j),next(r for r in rows if r['products']==j)['histories'][0]) for j in (2,3)]
    dump(OUT/'cpu_check.json',dict(status='PASS',bootstrap_norm_max_error=err,pair_state_importance_identity='EXACT',single_history_gradients=pilots))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('check','run'),required=True);args=p.parse_args();setup();register('C2_grouping_variance');OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads((core.DATA/'inventory.json').read_text());index=json.loads((core.RUN/'aligned_training_tv/full_history_index.json').read_text());rows=registry(spec,index)
    if args.stage=='check':check(spec,index,rows);return
    if json.loads((OUT/'cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Added CPU check required')
    a=actor('cpu');done=0
    for row in rows:
        for h in row['histories']:
            value=gradient(a,row,h);done+=1;dump(OUT/'progress.json',dict(stage='SINGLE_HISTORY_GRADIENTS',done=done,total=128,last=value))
    variances={j:bootstrap(rows,j) for j in (2,3)};p,h=measure_times(a,spec,rows);choose(variances,p,h)


if __name__=='__main__':main()
