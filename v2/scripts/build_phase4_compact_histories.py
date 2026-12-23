"""Authorized compact targets, consuming COMPLETE policy worlds without stopping producer."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from build_phase4_expanded_worlds import OUT, REPORT, registry, sha
from phase4_atomic_progress import dump
from calibrate_phase4_downstream import histories
from phase4_history_data import reference_from_record
from phase4_observed_history import compile_observations, score_observations
from diagnose_phase4_fresh_recovery15000 import setup
from phase4_background_budget import register
from hold_phase4_system_awake import SystemAwake

TARGET=OUT/'compact_histories'


@torch.no_grad()
def build(row):
    folder=OUT/f"J{row['products']}_{row['seed']}"; manifest=folder/'manifest.json'
    world=json.loads(manifest.read_text()); dest=TARGET/f"J{row['products']}_{row['seed']}.npz";meta=dest.with_suffix('.json')
    if meta.exists():
        old=json.loads(meta.read_text())
        if old['policy_manifest_sha256']!=sha(manifest) or old['sha256']!=sha(dest):raise RuntimeError('Compact history checksum/source mismatch')
        return old
    if world['status']!='COMPLETE':raise RuntimeError('History requires complete policy world')
    tick=time.perf_counter();rng=np.random.default_rng(row['seed']+7000000)
    truth=int(rng.integers(len(world['candidates'])));chosen=world['candidates'][truth]
    for candidate in world['candidates']:
        if sha(folder/candidate['file'])!=candidate['sha256']:raise RuntimeError('Policy checksum failed before history inference')
    record=torch.load(folder/chosen['file'],map_location='cpu',weights_only=True,mmap=True)
    q,prices,stocks=histories(reference_from_record(record),record['teacher'].numpy(),8,156,row['seed']+8000000)
    curves=[]
    for candidate in world['candidates']:
        record=torch.load(folder/candidate['file'],map_location='cpu',weights_only=True,mmap=True)
        plan,query=compile_observations(record,q,prices,prefixes=(156,))
        curves.append(score_observations(query,plan,prefixes=(156,))[0].numpy())
        del plan,query,record
    ll=np.stack(curves,-1);posterior=np.exp(ll-np.logaddexp.reduce(ll,axis=-1,keepdims=True))
    if not np.isfinite(ll[:,truth]).all() or not np.allclose(posterior.sum(-1),1,atol=1e-12):raise RuntimeError('Invalid exact history posterior')
    TARGET.mkdir(exist_ok=True);temp=dest.with_suffix('.pending')
    with temp.open('wb') as f:
        np.savez_compressed(f,quantities=q,prices=prices,true_stock=stocks,exact_loglikelihood=ll,exact_posterior=posterior,
            truth_candidate=np.array(truth),truth_K=np.array(chosen['K']),truth_usage=np.array(chosen['usage']),
            usage_grid=np.array(world['coordinates'][0]),K_grid=np.array(world['coordinates'][1]),
            simulation_seed=np.array(row['seed']+8000000))
        f.flush();os.fsync(f.fileno())
    temp.replace(dest)
    result=dict(status='COMPLETE',**row,histories=8,weeks=156,seconds=time.perf_counter()-tick,bytes=dest.stat().st_size,
        sha256=sha(dest),policy_manifest_sha256=sha(manifest),file=str(dest),truth_candidate=truth,truth_K=chosen['K'],truth_usage=chosen['usage'],
        starting_stock_prior='Uniform over each candidate inventory grid',candidate_prior='Uniform joint K x usage',
        compiled_observation_plans_retained=False,simulation_seed=row['seed']+8000000,truth_seed=row['seed']+7000000)
    dump(meta,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');args=p.parse_args();setup();register('expanded_compact_histories')
    spec=registry();rows=spec['worlds'];counts={'2':0,'3':0};checksums={}
    if args.dry_run:
        results=[]
        for j in (2,3):
            row=next(x for x in rows if x['products']==j);result=build(row)
            with np.load(result['file'],allow_pickle=False) as new,np.load(REPORT/f'history_estimate_J{j}.npz',allow_pickle=False) as old:
                for key in ('quantities','prices','true_stock','exact_loglikelihood','exact_posterior','truth_candidate'):
                    if not np.array_equal(new[key],old[key]):raise RuntimeError('Compact generator differs from validated pilot: '+key)
            results.append(result)
        dump(REPORT/'compact_cpu_check.json',dict(status='PASS',worlds=results,pilot_arrays_bitwise_equal=True));return
    if json.loads((REPORT/'compact_cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Compact CPU check required')
    with SystemAwake():
        for row in rows:
            manifest=OUT/f"J{row['products']}_{row['seed']}/manifest.json"
            while not manifest.exists():
                dump(REPORT/'compact_history_progress.json',dict(status='WAITING_FOR_POLICY',counts=counts,histories_done=sum(counts.values())*8,
                    next_world=row,compiled_plans_retained=False))
                time.sleep(60)
            result=build(row);counts[str(row['products'])]+=1;checksums[f"{row['products']}_{row['seed']}"]=result['sha256']
            dump(REPORT/'compact_history_checksums.json',checksums)
            dump(REPORT/'compact_history_progress.json',dict(status='RUNNING',counts=counts,worlds_done=sum(counts.values()),histories_done=sum(counts.values())*8,
                total_worlds=2000,last_world=row,last_sha256=result['sha256'],compiled_plans_retained=False))
    dump(REPORT/'compact_history_progress.json',dict(status='COMPLETE',counts=counts,worlds_done=2000,histories_done=16000,compiled_plans_retained=False))


if __name__=='__main__':main()
