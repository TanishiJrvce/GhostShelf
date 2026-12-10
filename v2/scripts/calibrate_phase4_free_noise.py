"""Step0: CPU Gaussian-potential stress test; no neural or selection weights.

Eight exact156-week histories per named world, uniform starting stock and
unchanged joint K/usage prior/filter. Sparse terminal paths are verified
against the existing exact filter; no model-probability path pruning.
"""
import argparse
import hashlib
import io
import itertools
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
import torch

import phase4_runtime as rt
from phase4_complete_world import prepare_complete
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_history_data import reference_from_record
from phase4_observed_history import compile_observations,score_observations
from phase4_free_history_projection import fit,logsum
from phase4_menu_economics import local_economics
from calibrate_phase4_downstream import histories,posterior
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'projection_distillation/scaling_copies/step0_noise'
SEEDS=tuple(range(1550931,1550935))+tuple(range(1551931,1551935))
NOISE_SEED=20261219


def design():
    path=OUT/'design.json'
    spec=dict(worlds=list(SEEDS),histories=8,weeks=156,noise_seed=NOISE_SEED,
        levels=[.005,.01,.02,.05],first_stop='Stop all subsequent experiments if .005 pooled K displacement exceeds .25',
        success='Largest requested TV level whose pooled K RMS displacement from exact is <=.25',
        noise='Independent N(0,1) per G/phi category and candidate/state/price; multiplied by a TV-calibrated amplitude. The SAME field is reused across all histories and TV levels. Gaussian increments are in realized sigma-unit energy coordinates. Global energy constants are immaterial.',
        K0='No perturbation at K0, preserving the exact independent limit',
        pack_identity='Noise depends only on runout/own-cover categories, so equivalent physical packs retain their odds',
        TV_weighting='Equal candidate weight within each world; equal distinct physically queried state/price weight within each candidate; per-world amplitudes calibrated from TV only, before recovery. Worlds equally weighted.',
        parameter_prior='Unchanged uniform discrete joint K/usage prior',initial_stock_prior='Uniform over every candidate stock grid; physically impossible paths remain zero',
        scope='One fixed Gaussian field; conditional noise experiment, not a worst-case guarantee for every neural-error shape. No production weights/pilot checkpoints/selection-world results used.')
    if path.exists() and json.loads(path.read_text())!=spec:raise RuntimeError('Noise design changed')
    rt.dump(path,spec);return spec


def registry():
    path=OUT/'worlds.json'
    if path.exists():return json.loads(path.read_text())['worlds']
    found={}
    for p in (rt.DATA/'extended_runout_history/training_history').glob('*/manifest.json'):
        m=json.loads(p.read_text());s=m['spec']
        if s.get('seed') in SEEDS and s.get('paths')==4 and m['status']=='COMPLETE':
            g=torch.load(p.with_name('data.pt'),weights_only=True,map_location='cpu')
            w=g['records'][0]['world'];states=int(torch.prod((w['context'][0,:,5]*2+1).long()))
            found[s['seed']]=dict(seed=s['seed'],source=str(p.with_name('data.pt')),candidates=len(g['records']),
                states=states,truth=g['truth'],coordinates=g['coordinates'],source_histories=4)
    if set(found)!=set(SEEDS):raise RuntimeError('Expected exactly the eight named source worlds')
    rows=[found[s] for s in SEEDS];rt.dump(path,dict(worlds=rows));return rows


@torch.no_grad()
def exact_record(w):
    m=prepare_complete(w);v,_=control_target(m);p,logs,_=soft_policy_from_table(m,v)
    physical=torch.stack([w['quantities'][0,j,m['actions'][:,j]] for j in range(3)],-1)
    transition=w['transition'][0].double();transition=transition/transition.sum(-1,keepdim=True)
    return dict(world=w,inventory=m['inventory'],actions=m['actions'],physical_quantities=physical,
        teacher=p,teacher_logs=logs,next_indices=m['next'],transition=transition)


def observations(spec,group):
    path=OUT/f'world_{spec["seed"]}/observations.pt'
    if path.exists():return torch.load(path,weights_only=True,map_location='cpu')
    index=group['coordinates'][0].index(group['truth'][0])*len(group['coordinates'][1])+group['coordinates'][1].index(group['truth'][1])
    r=exact_record(group['records'][index]['world'])
    compact=history_record(r)
    q,p,_=histories(reference_from_record(compact),compact['teacher'].numpy(),8,156,spec['seed']+100000)
    result=dict(quantities=torch.tensor(q),prices=torch.tensor(p),truth=group['truth'],histories=8,
        seed=spec['seed']+100000,source_world=spec['seed'])
    save_torch(path,result);return result


def history_record(record):
    # Match make_record's established physical-history interface. Padded
    # menu columns are impossible in every state/regime, and can share a
    # physical label while containing placeholder transitions. Keep all
    # feasible pack identities; retain full indices for stored free fits.
    columns=torch.nonzero(torch.isfinite(record['teacher_logs']).any((0,1)))[:,0]
    result=dict(record)
    for key in ('actions','physical_quantities'):result[key]=record[key][columns]
    for key in ('teacher','teacher_logs'):result[key]=record[key][:,:,columns]
    result['next_indices']=record['next_indices'][:,columns]
    return result


def open_databases():
    p=next((rt.OUT/'free_projection_recovery400').glob('fits_*.sqlite'))
    old=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
    OUT.mkdir(parents=True,exist_ok=True);new=sqlite3.connect(OUT/'additional_free_fits.sqlite')
    new.execute('PRAGMA synchronous=FULL');new.execute('CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY,arrays BLOB,metrics TEXT)');new.commit()
    return old,new


def state_policy(old,new,key,r,price,state):
    for db,source in ((old,'stored'),(new,'additional_cached')):
        cached=db.execute('SELECT arrays,metrics FROM fits WHERE id=?',(key,)).fetchone()
        if cached:
            with np.load(io.BytesIO(cached[0]),allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
            return arrays,json.loads(cached[1]),source
    w=r['world'];stock=r['inventory'][state];target=r['teacher_logs'][price,state].numpy()
    valid=np.flatnonzero(np.isfinite(target));local=local_economics(w,stock[None].float(),torch.tensor([price]));actions=r['actions']
    base=sum(local['base_q'][0,j,actions[:,j]].numpy() for j in range(3))
    base+=float(w['shared'][0])*(actions>0).any(-1).numpy();base=-base/float(w['sigma'][0])
    cover=(stock.numpy()[None]+r['physical_quantities'].numpy())/w['context'][0,:,4].numpy()[None]
    f=fit(target[valid],base[valid],cover[valid],zero_K=float(w['shared'][0])==0)
    arrays=dict(valid=valid,logs=f['logs'])
    for i,feature in enumerate(f['features']):
        for name in ('values','inverse','potential'):arrays[f'{i}_{name}']=feature[name]
    stream=io.BytesIO();np.savez_compressed(stream,**arrays)
    metrics={k:f[k] for k in ('TV','cycles','marginal_residual','log_marginal_residual','converged','zero_K')}
    new.execute('INSERT INTO fits VALUES(?,?,?)',(key,stream.getvalue(),json.dumps(metrics)));new.commit()
    return arrays,metrics,'new_fit'


def terminal(scores,lookup,hist_ids,states):
    output=np.full(8,-np.inf)
    values=scores[lookup].sum(-1)
    for h in range(8):
        v=values[hist_ids==h]
        if len(v):output[h]=logsum(v)-np.log(states)
    return output


def prepare_candidate(spec,index,group,obs,old,new):
    folder=OUT/f'world_{spec["seed"]}';path=folder/f'candidate_{index:03d}.npz'
    if path.exists():return json.loads(path.with_suffix('.json').read_text())
    tick=time.perf_counter();r=exact_record(group['records'][index]['world'])
    plan,exact_scores=compile_observations(history_record(r),obs['quantities'].numpy(),obs['prices'].numpy(),prefixes=(156,))
    exact_ll=score_observations(exact_scores,plan,prefixes=(156,))[0].numpy()
    h,s=torch.nonzero(plan['alive'][:,-1],as_tuple=True)
    lookup=plan['lookup'][h,:,s].numpy().astype(np.int64)-1
    if lookup.size and lookup.min()<0:raise RuntimeError('Surviving stock path has missing query')
    replay=terminal(exact_scores.numpy(),lookup,h.numpy(),plan['states'])
    finite=np.isfinite(exact_ll)
    error=float(abs(replay[finite]-exact_ll[finite]).max()) if finite.any() else 0.
    if not np.array_equal(finite,np.isfinite(replay)) or error>1e-9:raise RuntimeError('Compact terminal filter differs from existing exact filter')
    inventory={tuple(stock.tolist()):i for i,stock in enumerate(r['inventory'])}
    state_map={};states=[];qmatches=[];qstarts=[];logs=[];targets=[];noise=[];starts=[];rowids=[]
    counts=dict(stored=0,additional_cached=0,new_fit=0);metrics=[];total=0
    for q,(stock,price,quantity) in enumerate(zip(plan['query_stock'],plan['query_price'],plan['query_quantities'])):
        identity=(int(price),tuple(stock.tolist()))
        if identity not in state_map:
            state_map[identity]=len(states);state=inventory[identity[1]]
            key=json.dumps([spec['seed'],index,'runout_phi',int(price),stock.tolist()])
            a,detail,source=state_policy(old,new,key,r,int(price),state);counts[source]+=1;metrics.append(detail)
            exact=r['teacher_logs'][int(price),state].numpy();valid=np.flatnonzero(np.isfinite(exact))
            if not np.array_equal(valid,a['valid']):raise RuntimeError('Stored policy support differs from exact world')
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256((str(NOISE_SEED)+key).encode()).digest()[:8],'little'))
            delta=np.zeros(len(valid))
            if float(r['world']['shared'][0])!=0:
                for feature in range(4):delta+=rng.normal(size=len(a[f'{feature}_values']))[a[f'{feature}_inverse']]
                delta-=delta.mean() # Only a global energy constant; same policy/noise law.
            starts.append(total);logs.extend(a['logs']);targets.extend(exact[valid]);noise.extend(delta)
            rowids.extend([len(states)]*len(valid));states.append((total,valid));total+=len(valid)
        offset,valid=states[state_map[identity]]
        selected=np.flatnonzero((abs(r['physical_quantities'][valid].numpy()-quantity.numpy()[None])<1e-9).all(-1))
        if not len(selected):raise RuntimeError('Observed physical basket absent from free support')
        qstarts.append(len(qmatches));qmatches.extend((selected+offset).tolist())
    arrays=dict(free_logs=np.asarray(logs),exact_logs=np.asarray(targets),noise_energy=np.asarray(noise),
        starts=np.asarray(starts,dtype=np.int64),rowids=np.asarray(rowids,dtype=np.int32),
        query_starts=np.asarray(qstarts,dtype=np.int64),query_matches=np.asarray(qmatches,dtype=np.int64),
        terminal_lookup=lookup,terminal_history=h.numpy(),states=np.array(plan['states']),exact_ll=exact_ll)
    if not len(starts):raise RuntimeError('No physically reachable prefix query states')
    folder.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.pending.npz');np.savez_compressed(pending,**arrays);pending.replace(path)
    meta=dict(seed=spec['seed'],candidate=index,seconds=time.perf_counter()-tick,query_states=len(starts),
        queries=plan['query_count'],surviving_initial_paths=len(h),action_entries=total,
        reused_and_new=counts,filter_max_error=error,mean_unperturbed_TV=float(np.mean([m['TV'] for m in metrics])),
        unconverged_fits=sum(not m['converged'] and not m['zero_K'] for m in metrics),bytes=path.stat().st_size)
    rt.dump(path.with_suffix('.json'),meta);return meta


def candidate_arrays(spec):
    return [{k:a[k] for k in a.files} for a in (np.load(OUT/f'world_{spec["seed"]}/candidate_{i:03d}.npz',allow_pickle=False) for i in range(spec['candidates']))]


def noisy(a,scale):
    logits=a['free_logs']-scale*a['noise_energy'];starts=a['starts'];rows=a['rowids']
    maximum=np.maximum.reduceat(logits,starts)
    partition=maximum+np.log(np.add.reduceat(np.exp(logits-maximum[rows]),starts))
    logs=logits-partition[rows]
    tv=np.add.reduceat(abs(np.exp(logs)-np.exp(a['exact_logs'])),starts).mean()/2
    return logs,float(tv)


def level_world(spec,target):
    path=OUT/f'level_{target:.3f}'/f'{spec["seed"]}.json'
    if path.exists():return json.loads(path.read_text())
    arrays=candidate_arrays(spec)
    def mean_tv(scale):return float(np.mean([noisy(a,scale)[1] for a in arrays]))
    baseline=mean_tv(0.)
    if baseline>=target:raise RuntimeError('Unperturbed free fit already exceeds requested TV level')
    low=0.;high=.01
    while mean_tv(high)<target:
        high*=2
        if high>1e8:raise RuntimeError('Could not bracket the requested TV amplitude')
    for _ in range(40):
        scale=(low+high)/2;value=mean_tv(scale)
        if abs(value-target)<1e-6:break
        if value<target:low=scale
        else:high=scale
    exact=[];perturbed=[];free=[]
    for a in arrays:
        for factor,collection in ((scale,perturbed),(0.,free)):
            logs,_=noisy(a,factor)
            query=np.logaddexp.reduceat(logs[a['query_matches']],a['query_starts'])
            collection.append(terminal(query,a['terminal_lookup'],a['terminal_history'],int(a['states'])))
        exact.append(a['exact_ll'])
    exact=np.stack(exact,-1);perturbed=np.stack(perturbed,-1);free=np.stack(free,-1)
    candidates=list(itertools.product(*spec['coordinates']));truth=np.asarray(spec['truth'])
    e=posterior(exact,candidates,truth);n=posterior(perturbed,candidates,truth);f=posterior(free,candidates,truth)
    shift=n['mean'][:,1]-e['mean'][:,1]
    result=dict(seed=spec['seed'],histories=8,target_TV=target,achieved_TV=value,noise_scale_sigma=scale,
        baseline_free_TV=baseline,K_RMS_displacement=float(np.sqrt(np.mean(shift**2))),signed_bias=float(shift.mean()),
        coverage90=float(n['coverage'][:,1].mean()),exact_coverage90=float(e['coverage'][:,1].mean()),
        baseline_free_K_RMS=float(np.sqrt(np.mean((f['mean'][:,1]-e['mean'][:,1])**2))),
        per_history_exact_K=e['mean'][:,1].tolist(),per_history_noisy_K=n['mean'][:,1].tolist(),
        per_history_K_displacement=shift.tolist(),truth_K=float(truth[1]))
    rt.dump(path,result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('pilot','prepare','level'),required=True)
    parser.add_argument('--level',type=float,default=.005);args=parser.parse_args()
    torch.set_num_threads(1);design();worlds=registry()
    if args.stage=='level':
        rows=[level_world(w,args.level) for w in worlds]
        shifts=np.concatenate([r['per_history_K_displacement'] for r in rows]);d=float(np.sqrt(np.mean(shifts**2)))
        result=dict(status='COMPLETE',level=args.level,worlds=rows,K_RMS_displacement=d,
            signed_bias=float(shifts.mean()),coverage90=float(np.mean([r['coverage90'] for r in rows])),
            achieved_mean_TV=float(np.mean([r['achieved_TV'] for r in rows])),passes_recorded_cutoff=d<=.25,
            STOP=args.level==.005 and d>.25,CPU_only=True,neural_weights_used=False,selection_worlds_used=False)
        rt.dump(OUT/f'level_{args.level:.3f}/summary.json',result);print(json.dumps(result),flush=True);return
    old,new=open_databases();start=time.perf_counter();reports=[]
    selected=[max(worlds,key=lambda w:w['states'])] if args.stage=='pilot' else worlds
    for spec in selected:
        group=torch.load(spec['source'],weights_only=True,map_location='cpu');obs=observations(spec,group)
        indices=[len(group['coordinates'][1])*(len(group['coordinates'][0])//2)+group['coordinates'][1].index(2.)] if args.stage=='pilot' else range(spec['candidates'])
        for index in indices:
            row=prepare_candidate(spec,index,group,obs,old,new);reports.append(row)
            rt.dump(OUT/'prepare_progress.json',dict(stage=args.stage,seed=spec['seed'],candidate=index,completed=len(reports),total_candidates=sum(w['candidates'] for w in worlds),seconds=time.perf_counter()-start))
    result=dict(status='PASS' if args.stage=='pilot' else 'COMPLETE',reports=reports,seconds=time.perf_counter()-start,
        peak_CPU_MiB=peak_memory_mb(),CPU_only=True,neural_weights_used=False)
    if args.stage=='pilot':result['projected_prepare_minutes']=reports[0]['seconds']*sum(w['candidates'] for w in worlds)/60
    rt.dump(OUT/f'{args.stage}.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
