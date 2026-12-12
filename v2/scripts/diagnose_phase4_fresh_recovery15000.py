"""CPU-only diagnostic inference at fixed checkpoints. Never changes training."""
import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from phase4_basket import take_world
from phase4_information_models import model
from phase4_observed_history import compile_observations, score_observations, physical_logs
from phase4_runout_product import RunoutProductPolicy
from prepare_phase4_generalisation import dump

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
DATA=ROOT/'results/p4/generalisation_copies'
OUT=RUN/'fresh_recovery15000'


def setup():
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.GetCurrentProcess.restype=ctypes.c_void_p
    api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError(ctypes.get_last_error())
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def actors():
    result={};provenance={}
    paths={400:ROOT/'results/p4/posterior_kl_history/checkpoints/step_000400.pt',
           7500:RUN/'checkpoints/step_007500.pt',15000:RUN/'checkpoints/step_015000.pt'}
    for step,path in paths.items():
        state=torch.load(path,map_location='cpu',weights_only=True)
        actor=RunoutProductPolicy(state['width']) if step==400 else model('Bhead4')[0]
        actor.load_state_dict(state['state_dict']);actor.eval()
        for p in actor.parameters():p.requires_grad_(False)
        result[step]=actor;provenance[str(step)]=dict(path=str(path),sha256=sha(path))
    return result,provenance


def same_finite(a,b,tolerance=1e-9):
    a,b=np.asarray(a),np.asarray(b)
    if not np.array_equal(np.isfinite(a),np.isfinite(b)):raise RuntimeError('Likelihood support mismatch')
    finite=np.isfinite(a);error=float(np.max(abs(a[finite]-b[finite]))) if finite.any() else 0.
    if error>tolerance:raise RuntimeError(f'Likelihood replay difference {error}')
    return error


@torch.no_grad()
def candidate(actor,record,plan,check=False):
    start=time.perf_counter();stock_lookup={tuple(v.tolist()):i for i,v in enumerate(record['inventory'])}
    query_flat=np.array([stock_lookup[tuple(v.tolist())]+int(p)*len(record['inventory'])
                         for v,p in zip(plan['query_stock'],plan['query_price'])],dtype=np.int64)
    flat,inverse=np.unique(query_flat,return_inverse=True)
    if not len(flat):return np.empty(0),np.empty(0),flat,0.,0.
    all_logs=[];tvs=[];check_error=0.;mass_error=0.
    for first in range(0,len(flat),32):
        ids=torch.tensor(flat[first:first+32]);batch=len(ids)
        w=take_world(record['world'],torch.zeros(batch,dtype=torch.long))
        d=actor.distribution(w,record['stocks'][ids],record['prices'][ids])
        actions=record['actions'][None].expand(batch,-1,-1)
        logs=actor.log_prob(d,actions);target=record['teacher'].reshape(len(record['stocks']),-1)[ids]
        prob=logs.exp()
        if not torch.isfinite(prob).all():raise RuntimeError('Nonfinite diagnostic basket probability')
        mass_error=max(mass_error,float(abs(prob.sum(-1)-1).max()))
        tvs.extend(((prob-target).abs().sum(-1)/2).tolist());all_logs.append(logs)
        if check and first==0:
            q=record['physical_quantities'][record['teacher'].reshape(len(record['stocks']),-1)[ids].argmax(-1)]
            direct=physical_logs(actor,d,q)
            mask=(record['physical_quantities'][None]==q[:,None]).all(-1)
            enum=torch.logsumexp(logs.masked_fill(~mask,-torch.inf),-1)
            check_error=float(abs(direct-enum).max())
            if check_error>1e-10:raise RuntimeError('Physical pack marginalization mismatch')
    logs=torch.cat(all_logs);qscore=[]
    for index,q in zip(inverse,plan['query_quantities']):
        mask=(record['physical_quantities']==q).all(-1)
        qscore.append(torch.logsumexp(logs[int(index)].masked_fill(~mask,-torch.inf),-1))
    qscore=torch.stack(qscore)
    if not torch.isfinite(qscore).all():raise RuntimeError('Neural decoder removed physically possible observation support')
    return qscore.numpy(),np.array(tvs),flat,time.perf_counter()-start,check_error


def terminal(scores,plan):
    # Exact sum over all full-history-surviving initial stocks. Discarded paths
    # have physically impossible observations, never low neural probabilities.
    h,s=torch.nonzero(plan['alive'][:,-1],as_tuple=True)
    lookup=plan['lookup'][h,:,s].numpy().astype(np.int64)-1
    if lookup.size and lookup.min()<0:raise RuntimeError('Incomplete surviving stock path')
    result=np.full(plan['lookup'].shape[0],-np.inf)
    values=np.asarray(scores)[lookup].sum(-1)
    for i in range(len(result)):
        selected=values[h.numpy()==i]
        if len(selected):result[i]=np.logaddexp.reduce(selected)-np.log(plan['states'])
    return result


def posterior(curve,usage,k):
    norm=np.logaddexp.reduce(curve,axis=-1,keepdims=True)
    if not np.isfinite(norm).all():raise RuntimeError('Every candidate lost history support')
    joint=np.exp(curve-norm);p=joint.reshape(len(curve),len(usage),len(k)).sum(1)
    cdf=p.cumsum(-1);mean=p@k
    interval=np.stack([k[(cdf>=.05).argmax(-1)],k[(cdf>=.95).argmax(-1)]],-1)
    return dict(joint=joint,K_posterior=p,mean=mean,interval=interval,width=interval[:,1]-interval[:,0])


def world(row,aa,provenance,pilot=False):
    tick=time.perf_counter();seed=row['seed'];j=row['products']
    path=DATA/'policies'/f'fresh_{j}_{seed}.pt';g=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    with np.load(RUN/f'background/exact_histories/{j}_{seed}.npz',allow_pickle=False) as z:
        q=z['quantities'];prices=z['prices'];exact_ll=z['exact_loglikelihood'];truth=float(z['truth_K']);k=z['K_grid'];usage=z['usage_grid']
    directory=OUT/f'world_{j}_{seed}';directory.mkdir(parents=True,exist_ok=True)
    indices=[4] if pilot else range(len(g['records']));rows=[];curves={s:[] for s in aa}
    for ci in indices:
        cache=directory/f'candidate_{ci:03d}.npz'
        if cache.exists() and not pilot:
            with np.load(cache,allow_pickle=False) as z:
                rows.append(json.loads(str(z['metadata_json'])))
                for s in aa:curves[s].append(z[f'curve_{s}'])
            continue
        r=g['records'][ci];plan,e=compile_observations(r,q,prices,prefixes=(156,))
        error=same_finite(score_observations(e,plan,prefixes=(156,))[0].numpy(),exact_ll[:,ci])
        compact_error=same_finite(terminal(e.numpy(),plan),exact_ll[:,ci])
        arrays={};metrics={}
        for s,a in aa.items():
            qs,tv,flat,seconds,physical_error=candidate(a,r,plan,pilot)
            curve=terminal(qs,plan);curves[s].append(curve)
            arrays.update({f'curve_{s}':curve,f'TV_{s}':tv})
            metrics[str(s)]=dict(noise_aligned_TV=float(tv.mean()),queried_distinct_state_prices=len(flat),seconds=seconds,physical_identity_error=physical_error)
        meta=dict(candidate=ci,products=j,seed=seed,metrics=metrics,exact_replay_error=error,terminal_replay_error=compact_error)
        arrays.update(flat_state_ids=flat,metadata_json=np.array(json.dumps(meta)))
        if not pilot:
            temp=cache.with_suffix('.pending')
            with temp.open('wb') as f:np.savez_compressed(f,**arrays)
            temp.replace(cache)
            dump(OUT/'progress.json',dict(status='RUNNING',products=j,seed=seed,candidates_done=ci+1,candidates_total=len(g['records']),seconds=time.perf_counter()-tick))
        rows.append(meta)
    if pilot:return dict(products=j,seed=seed,candidates=len(g['records']),seconds=time.perf_counter()-tick,checks=rows)
    e=posterior(exact_ll,usage,k);result=dict(seed=seed,products=j,truth_K=truth,checkpoints=provenance,candidate_metrics=rows,metrics={})
    for s in aa:
        if s==7500:
            result['metrics'][str(s)]=dict(noise_aligned_TV=float(np.mean([r['metrics'][str(s)]['noise_aligned_TV'] for r in rows])))
            continue
        scores=np.stack(curves[s],axis=-1);n=posterior(scores,usage,k);shift=n['mean']-e['mean']
        result['metrics'][str(s)]=dict(noise_aligned_TV=float(np.mean([r['metrics'][str(s)]['noise_aligned_TV'] for r in rows])),
           RMS_displacement=float(np.sqrt(np.mean(shift**2))),signed_bias=float(shift.mean()),
           coverage90=float(((n['interval'][:,0]<=truth)&(truth<=n['interval'][:,1])).mean()),
           mean_width=float(n['width'].mean()),exact_coverage90=float(((e['interval'][:,0]<=truth)&(truth<=e['interval'][:,1])).mean()),
           exact_mean_width=float(e['width'].mean()),per_history_exact_mean=e['mean'].tolist(),per_history_neural_mean=n['mean'].tolist(),
           per_history_shift=shift.tolist(),interval90=n['interval'].tolist(),exact_interval90=e['interval'].tolist(),
           zero_boundary_mode_histories=int((n['K_posterior'].argmax(-1)==0).sum()),
           zero_mass_over_half_histories=int((n['K_posterior'][:,0]>.5).sum()),
           mean_zero_mass=float(n['K_posterior'][:,0].mean()),zero_mean_histories=int((n['mean']==0).sum()),
           collapse_rule='Report boundary mode and mass>0.5 separately; flag attraction only when exact mass<0.1',
           collapse_vs_exact_histories=int(((n['K_posterior'][:,0]>.5)&(e['K_posterior'][:,0]<.1)).sum()))
    result['seconds']=time.perf_counter()-tick;dump(directory/'report.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');args=p.parse_args();setup();OUT.mkdir(exist_ok=True)
    inv=json.loads((DATA/'inventory.json').read_text());aa,provenance=actors()
    if args.pilot:
        chosen=[next(r for r in inv['fresh'] if r['products']==2),next(r for r in inv['fresh'] if r['seed']==840000011)]
        result=dict(status='CPU_CHECK_PASS',CPU_only=True,priority='IDLE',rows=[world(r,aa,provenance,True) for r in chosen],checkpoints=provenance)
        result['projected_fresh_seconds']=sum(16*r['candidates']*r['seconds'] for r in result['rows'])
        dump(OUT/'cpu_preflight.json',result);print(json.dumps(result),flush=True);return
    if not (OUT/'cpu_preflight.json').exists():raise RuntimeError('CPU preflight required')
    results=[]
    for r in inv['fresh']:
        saved=OUT/f"world_{r['products']}_{r['seed']}/report.json"
        if saved.exists():v=json.loads(saved.read_text());assert v['checkpoints']==provenance
        else:v=world(r,aa,provenance)
        results.append(v);dump(OUT/'world_progress.json',dict(status='RUNNING',worlds_done=len(results),worlds_total=32,last_seed=r['seed']))
        print(json.dumps(dict(products=r['products'],seed=r['seed'],seconds=v['seconds'],metrics={s:{k:d[k] for k in ('RMS_displacement','signed_bias','coverage90','mean_width','collapse_vs_exact_histories')} for s,d in v['metrics'].items() if s!='7500'})),flush=True)
    pooled={}
    for j in (2,3):
        subset=[r for r in results if r['products']==j];pooled[str(j)]={}
        for s in aa:
            if s==7500:
                pooled[str(j)][str(s)]=dict(noise_aligned_TV=float(np.mean([r['metrics'][str(s)]['noise_aligned_TV'] for r in subset])))
                continue
            d=[r['metrics'][str(s)] for r in subset];shifts=np.concatenate([x['per_history_shift'] for x in d])
            pooled[str(j)][str(s)]=dict(RMS_displacement=float(np.sqrt(np.mean(shifts**2))),signed_bias=float(shifts.mean()),
                 coverage90=float(np.mean([x['coverage90'] for x in d])),mean_width=float(np.mean([x['mean_width'] for x in d])),
                 exact_coverage90=float(np.mean([x['exact_coverage90'] for x in d])),exact_mean_width=float(np.mean([x['exact_mean_width'] for x in d])),
                 noise_aligned_TV=float(np.mean([x['noise_aligned_TV'] for x in d])),collapse_vs_exact_histories=sum(x['collapse_vs_exact_histories'] for x in d))
    dump(OUT/'summary.json',dict(status='COMPLETE',diagnostic_only=True,checkpoints=provenance,pooled=pooled,worlds=results,
         protocol='Same saved eight156-week histories; uniform candidate K/usage prior; uniform hidden starting-stock integration. Noise-aligned TV is equal distinct physically prefix-queried state/price weight per candidate and equal candidate/world weight. No new histories or worlds.'))
    dump(OUT/'world_progress.json',dict(status='COMPLETE',worlds_done=32,worlds_total=32));print(json.dumps(pooled),flush=True)


if __name__=='__main__':main()
