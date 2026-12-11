"""Low-priority CPU exact-history references and unchanged free projections.

Neither task reads neural checkpoints or influences selection/training.
"""
import argparse
import ctypes
import io
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
import torch
import prepare_phase4_generalisation as data
from scipy.special import logsumexp
from phase4_head4_engine import compressed
from phase4_free_history_projection import fit
from phase4_projection_gauge import canonical,quality
from generate_phase4_distillation_targets import baselines
from phase4_history_data import reference_from_record,independent_world,full_menus
from calibrate_phase4_downstream import histories
from phase4_observed_history import compile_observations,score_observations

OUT=data.rt.OUT/'head4_generalisation_30000/background'


def low_priority():
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.GetCurrentProcess.restype=ctypes.c_void_p
    api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint];api.SetPriorityClass.restype=ctypes.c_int
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError(ctypes.get_last_error())


def load(row):
    return torch.load(data.OUT/'policies'/f"{row['role']}_{row['products']}_{row['seed']}.pt",map_location='cpu',weights_only=True,mmap=True)


def exact(row,short=False):
    destination=OUT/'exact_histories'/f"{row['products']}_{row['seed']}.npz"
    if destination.exists() and not short:return
    start=time.perf_counter();g=load(row);seed=20270118+row['seed'];rng=np.random.default_rng(seed);truth=int(rng.integers(len(g['records'])))
    r=g['records'][truth];count=1 if short else 8;weeks=4 if short else 156
    q,p,stocks=histories(reference_from_record(r),r['teacher'].numpy(),count,weeks,seed+1000000)
    curves=[]
    for candidate in g['records']:
        plan,query=compile_observations(candidate,q,p,prefixes=(weeks,));score=score_observations(query,plan,prefixes=(weeks,))[0]
        curves.append(score.numpy())
    curves=np.stack(curves,-1)
    if not np.isfinite(curves[:,truth]).all():raise RuntimeError('True exact candidate lost simulated history support')
    posterior=np.exp(curves-logsumexp(curves,axis=-1,keepdims=True));nusage,nk=map(len,g['coordinates']);k=np.array(g['coordinates'][1])
    marginal=posterior.reshape(count,nusage,nk).sum(1);cdf=marginal.cumsum(-1);mean=marginal@k
    intervals=np.stack((k[(cdf>=.05).argmax(-1)],k[(cdf>=.95).argmax(-1)]),-1)
    result=dict(quantities=q,prices=p,true_stock_states=stocks,exact_loglikelihood=curves,exact_joint_posterior=posterior,
                exact_K_posterior=marginal,K_mean=mean,K_interval90=intervals,usage_grid=np.array(g['coordinates'][0]),K_grid=k,
                truth_candidate=np.array(truth),truth_K=np.array(k[truth%nk]),history_seed=np.array(seed+1000000),
                metadata_json=np.array(json.dumps(dict(seed=row['seed'],products=row['products'],histories=count,weeks=weeks,hidden_starting_stock='uniform candidate grid',parameter_prior='uniform joint K/usage cells',seconds=time.perf_counter()-start))))
    compressed(OUT/'cpu_check_exact.npz' if short else destination,result)
    return dict(seed=row['seed'],products=row['products'],true_candidate=truth,seconds=time.perf_counter()-start,finite_true_likelihood=True)


def projections(row,db,short=False):
    g=load(row);start=time.perf_counter();seed=row['seed']
    candidates=[4] if short else range(len(g['records']))
    for ci in candidates:
        r=g['records'][ci];base,covers=baselines(r);k=float(r['world']['shared'][0]);prices=[0] if short else range(3)
        for price in prices:
            states=[len(r['inventory'])//2] if short else range(len(r['inventory']))
            for si in states:
                key=f'{seed}:{ci}:{price}:{si}'
                if db.execute('SELECT 1 FROM fits WHERE id=?',(key,)).fetchone():continue
                target=r['teacher_logs'][price,si].numpy();valid=np.flatnonzero(np.isfinite(target))
                result=fit(target[valid],base[price][si,valid],covers[si,valid],zero_K=k==0,max_cycles=1000)
                accepted=result['TV']<=1e-6 if k==0 else quality(result)
                if k==0 and not accepted:raise RuntimeError('K0 free projection identity failed')
                gauge=canonical(result,base[price][si,valid]) if accepted else None
                cover=r['inventory'][si].numpy()/r['world']['context'][0,:,4].numpy()
                tied=int(np.isclose(cover,cover.min(),atol=1e-10,rtol=0).sum())>=2
                payload=io.BytesIO();arrays=dict(free_logs=result['logs'],valid_actions=valid,minimums=result['features'][0]['values'])
                if accepted:
                    arrays['G']=gauge['G']
                    for item in range(3):arrays[f'phi{item}']=gauge['phi'][item];arrays[f'phi_values{item}']=result['features'][item+1]['values']
                np.savez_compressed(payload,**arrays)
                n=len(r['stocks']);occupancy=float((r['occupancy'][price*len(r['inventory'])+si]-.3/n)/.7)
                db.execute('INSERT INTO fits VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(key,seed,ci,price,si,k,int(tied),int(accepted),result['TV'],result['cycles'],result['marginal_residual'],result['log_marginal_residual'],occupancy,payload.getvalue()))
                db.commit()
            data.dump(OUT/'free_progress.json',dict(seed=seed,candidate=ci,price=price,candidates=len(g['records']),seconds=time.perf_counter()-start))
    rows=list(db.execute('SELECT candidate,accepted,TV,occupancy FROM fits WHERE seed=?',(seed,)))
    candidates_set=sorted({x[0] for x in rows});uniform=[];occupancy=[]
    for ci in candidates_set:
        selected=[x for x in rows if x[0]==ci];uniform.append(float(np.mean([x[2] for x in selected])))
        weights=np.array([max(0,x[3]) for x in selected]);values=np.array([x[2] for x in selected])
        occupancy.append(float(weights@values/weights.sum()) if weights.sum()>0 else None)
    report=dict(seed=seed,states=len(rows),accepted=sum(x[1] for x in rows),rejected=sum(1-x[1] for x in rows),
                free_exact_TV_uniform=float(np.mean(uniform)),free_exact_TV_occupancy=float(np.mean([x for x in occupancy if x is not None])),
                maximum_state_TV=float(max(x[2] for x in rows)),seconds=time.perf_counter()-start,
                scope='Achieved free-projection error; all fits including rejected ones are reported. Rejected fits are not certified achievable floors.',
                rule='Unchanged1000-cycle IPF; acceptance residual<=1e-8/log-residual<=1e-5; K0 TV<=1e-6; original canonical gauge')
    data.dump(OUT/('cpu_check_free.json' if short else f'free_worlds/{seed}.json'),report);return report


def parameter_table(spec):
    rows=[]
    for row in spec['fresh']:
        g=load(row);base=independent_world(row['seed']+row['products'],row['products']);menus=full_menus(base,0,np.random.default_rng(row['seed']))
        for ci,r in enumerate(g['records']):
            rows.append(dict(seed=row['seed'],products=row['products'],candidate=ci,capacities=r['world']['context'][0,:,5].tolist(),
                 usage=r['world']['context'][0,:,4].tolist(),K=float(r['world']['shared'][0]),sigma=float(r['world']['sigma'][0]),menus=menus,
                 price_transition=r['world']['transition'][0].tolist(),money=r['world']['money'][0].tolist()))
    data.dump(OUT/'fresh_world_parameters.json',dict(rows=rows,scope='Every candidate, not just the selected history-simulation truth'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();low_priority();torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True);spec=json.loads((data.OUT/'inventory.json').read_text())
    db=sqlite3.connect(OUT/('cpu_check_free.sqlite' if a.check else 'fresh_free_projections.sqlite'))
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY,seed INTEGER,candidate INTEGER,price INTEGER,state INTEGER,K REAL,tied INTEGER,accepted INTEGER,TV REAL,cycles INTEGER,residual REAL,log_residual REAL,occupancy REAL,payload BLOB)')
    if a.check:
        parameter_table(spec)
        report=dict(status='PASS',exact=[exact(next(r for r in spec['fresh'] if r['products']==j),True) for j in (2,3)],
                    free=projections(next(r for r in spec['fresh'] if r['products']==3),db,True),priority='IDLE',CUDA_used=False)
        report['full156_reference_checks']=[exact(next(r for r in spec['fresh'] if r['products']==j)) for j in (2,3)]
        data.dump(OUT/'cpu_check.json',report);print(json.dumps(report));return
    if json.loads((OUT/'cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Background CPU check required')
    data.dump(OUT/'status.json',dict(status='RUNNING',priority='IDLE',CUDA_used=False));parameter_table(spec)
    for row in spec['fresh']:exact(row)
    data.dump(OUT/'exact_reference_status.json',dict(status='COMPLETE',worlds=32,histories_per_world=8,weeks=156,neural_used=False))
    for row in spec['fresh']:
        if row['products']==3:
            if not (OUT/f"free_worlds/{row['seed']}.json").exists():projections(row,db)
    data.dump(OUT/'status.json',dict(status='COMPLETE',exact_reference_worlds=32,free_projection_worlds=16,priority='IDLE',CUDA_used=False))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        import traceback
        data.dump(OUT/'status.json',dict(status='FAILED',error=repr(error),traceback=traceback.format_exc(),priority='IDLE',neural_used=False))
        raise
