"""Fixed historical-query weighting of saved training worlds; CPU-only diagnostic."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from diagnose_phase4_fresh_recovery15000 import ROOT,RUN,DATA,actors,setup
from phase4_basket import take_world
from phase4_observed_history import compile_observations
from prepare_phase4_generalisation import dump

OUT=RUN/'aligned_training_tv'


def full_index():
    saved=OUT/'full_history_index.json'
    if saved.exists():return json.loads(saved.read_text())
    index={}
    for path in (ROOT/'data/simulated/phase4/history_full_posterior_v1').glob('*/data.pt'):
        if json.loads(path.with_name('manifest.json').read_text())['status']!='COMPLETE':continue
        g=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        key=f"{g['products']}_{g['seed']}"
        if key in index:raise RuntimeError('Duplicate full-history world')
        index[key]=str(path);del g
    dump(saved,index);return index


def history(row,index):
    key=f"{row['products']}_{row['seed']}"
    source=index.get(key,row['source']);g=torch.load(source,map_location='cpu',weights_only=True,mmap=True)
    if 'groups' in g:
        g=next(x for x in g['groups'] if x['seed']==row['seed'] and x['products']==row['products'])
    if int(g['seed'])!=row['seed']:raise RuntimeError('Source seed mismatch')
    if 'quantities' in g:
        q=np.asarray(g['quantities']);p=np.asarray(g['prices'])
        return g,q,p,dict(source=source,histories=len(q),weeks=q.shape[1],protocol='Original saved156 histories',plans_reused=False)
    plan=g['records'][0].get('plan')
    if plan is None:raise RuntimeError('No saved observations or physical query plan')
    if plan['lookup'].shape[1]==156:
        return g,None,None,dict(source=source,histories=plan['lookup'].shape[0],weeks=156,protocol='Saved full156 uniform-stock inference query plan',plans_reused=True)
    # The only remaining window probe retains the original three consecutive
    # windows of each simulated history; reconstruct them, never simulate anew.
    truth=g['truth'];ci=g['coordinates'][0].index(truth[0])*len(g['coordinates'][1])+g['coordinates'][1].index(truth[1])
    plan=g['records'][ci]['plan'];ids=plan['lookup'].max(-1).values.long()-1
    if (ids<0).any():raise RuntimeError('True saved history lost physical support')
    q=plan['query_quantities'][ids].numpy();p=plan['query_price'][ids].numpy()
    if q.shape[1]!=52 or len(q)%3:raise RuntimeError('Unexpected saved window protocol')
    n=len(q)//3;q=np.concatenate([q[i*n:(i+1)*n] for i in range(3)],axis=1);p=np.concatenate([p[i*n:(i+1)*n] for i in range(3)],axis=1)
    return g,q,p,dict(source=source,histories=n,weeks=156,protocol='Rejoined original saved consecutive52 windows; original simulation starts stationary, not uniform',plans_reused=False)


@torch.no_grad()
def tv(actor,r,flat):
    values=[]
    for first in range(0,len(flat),32):
        ids=torch.tensor(flat[first:first+32]);w=take_world(r['world'],torch.zeros(len(ids),dtype=torch.long))
        d=actor.distribution(w,r['stocks'][ids],r['prices'][ids]);logs=actor.log_prob(d,r['actions'][None].expand(len(ids),-1,-1))
        p=logs.exp();target=r['teacher'].reshape(len(r['stocks']),-1)[ids]
        if not torch.isfinite(p).all():raise RuntimeError('Nonfinite diagnostic probability')
        values.extend(((p-target).abs().sum(-1)/2).tolist())
    return np.array(values)


def one(row,index,aa,provenance,pilot=False):
    started=time.perf_counter();j=row['products'];seed=row['seed'];folder=OUT/f'world_{j}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    g=torch.load(DATA/'policies'/f'training_{j}_{seed}.pt',map_location='cpu',weights_only=True,mmap=True)
    source,q,p,protocol=history(row,index)
    if len(source['coordinates'])!=len(g['coordinates']) or any(not np.array_equal(x,y) for x,y in zip(source['coordinates'],g['coordinates'])):
        raise RuntimeError('History and policy candidate grids differ')
    # Original source records can omit exact condition inputs but physical
    # capacity, usage, quantities, prices and menu cash must remain identical.
    for x,y in zip(source['records'],g['records']):
        for key in ('context','quantities','cash','transition','shared','sigma'):
            if not torch.equal(x['world'][key],y['world'][key]):raise RuntimeError(f'Saved source/policy mismatch in {key}')
    metrics=[];indices=[4] if pilot else range(len(g['records']))
    plans={}
    for ci in indices:
        dest=folder/f'candidate_{ci:03d}.npz'
        if dest.exists() and not pilot:
            with np.load(dest,allow_pickle=False) as z:meta=json.loads(str(z['metadata_json']))
            if meta['checkpoints']!=provenance:raise RuntimeError('Saved diagnostic checkpoint changed')
            metrics.append(meta);continue
        r=g['records'][ci]
        if protocol['plans_reused']:plan=source['records'][ci]['plan']
        else:
            # Physical observation support is independent of K. Verify the
            # teacher finite-mask equality before sharing an already compiled plan.
            usage=float(r['world']['context'][0,0,4])
            support=torch.isfinite(r['teacher_logs'])
            if usage in plans:
                plan,oldmask=plans[usage]
                if not torch.equal(support,oldmask):raise RuntimeError('K changed physical support')
            else:
                plan,_=compile_observations(r,q,p,prefixes=(156,));plans[usage]=(plan,support)
        lookup={tuple(s.tolist()):i for i,s in enumerate(r['inventory'])}
        flat=np.unique([int(price)*len(r['inventory'])+lookup[tuple(s.tolist())] for s,price in zip(plan['query_stock'],plan['query_price'])])
        if not len(flat):raise RuntimeError('History query support is empty')
        arrays={};means={};times={}
        for step,actor in aa.items():
            tick=time.perf_counter();values=tv(actor,r,flat);arrays[f'TV_{step}']=values;means[str(step)]=float(values.mean());times[str(step)]=time.perf_counter()-tick
        meta=dict(seed=seed,products=j,candidate=ci,distinct_state_prices=len(flat),TV=means,seconds=times,checkpoints=provenance)
        arrays.update(flat_state_ids=flat,metadata_json=np.array(json.dumps(meta)))
        if not pilot:
            pending=dest.with_suffix('.pending')
            with pending.open('wb') as f:np.savez_compressed(f,**arrays)
            pending.replace(dest);dump(OUT/'progress.json',dict(status='RUNNING',seed=seed,products=j,candidates_done=ci+1,candidates_total=len(g['records'])))
        metrics.append(meta)
    if pilot:return dict(seed=seed,products=j,candidates=len(g['records']),seconds=time.perf_counter()-started,protocol=protocol,metrics=metrics)
    result=dict(seed=seed,products=j,checkpoints=provenance,protocol=protocol,candidates=metrics,
       aligned_TV={str(step):float(np.mean([m['TV'][str(step)] for m in metrics])) for step in aa},seconds=time.perf_counter()-started)
    dump(folder/'report.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',action='store_true');p.add_argument('--pilot',action='store_true');args=p.parse_args();setup();OUT.mkdir(exist_ok=True)
    index=full_index()
    if args.index:print(json.dumps(dict(indexed_full156_worlds=len(index))));return
    aa,provenance=actors();inv=json.loads((DATA/'inventory.json').read_text());rows=inv['training']
    if args.pilot:
        chosen=[next(r for r in rows if r['products']==2 and 'history_windows' in r['source']),next(r for r in rows if r['products']==3 and 'history_windows' in r['source'])]
        result=dict(status='CPU_CHECK_PASS',rows=[one(r,index,aa,provenance,True) for r in chosen],checkpoints=provenance)
        result['projected_seconds']=sum(sum(r['products']==v['products'] for r in rows)*v['candidates']*v['seconds'] for v in result['rows'])
        dump(OUT/'cpu_preflight.json',result);print(json.dumps(result),flush=True);return
    check=json.loads((OUT/'cpu_preflight.json').read_text());assert check['status']=='CPU_CHECK_PASS'
    results=[]
    for row in rows:
        dest=OUT/f"world_{row['products']}_{row['seed']}/report.json"
        if dest.exists():r=json.loads(dest.read_text());assert r['checkpoints']==provenance
        else:r=one(row,index,aa,provenance)
        results.append(r);dump(OUT/'world_progress.json',dict(status='RUNNING',worlds_done=len(results),worlds_total=len(rows)))
        print(json.dumps({k:r[k] for k in ('products','seed','aligned_TV','seconds')}),flush=True)
    pooled={str(j):{str(step):float(np.mean([r['aligned_TV'][str(step)] for r in results if r['products']==j])) for step in aa} for j in (2,3)}
    dump(OUT/'summary.json',dict(status='COMPLETE',pooled=pooled,worlds=results,checkpoints=provenance,
      weighting='Exactly the noise-calibration rule: uniform distinct physically prefix-queried stock/price states per candidate, uniform candidates per world, uniform worlds. Historical observation counts/origins explicitly reported per world; no new histories generated.'))
    dump(OUT/'world_progress.json',dict(status='COMPLETE',worlds_done=len(results),worlds_total=len(rows)));print(json.dumps(pooled),flush=True)


if __name__=='__main__':main()
