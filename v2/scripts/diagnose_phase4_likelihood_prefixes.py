"""Recompute only requested saved histories at fixed15000, CPU IDLE."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from diagnose_phase4_fresh_recovery15000 import ROOT,RUN,DATA,setup,candidate,same_finite,sha
from diagnose_phase4_likelihood_curves import curves,metrics
from phase4_information_models import model
from phase4_observed_history import compile_observations,score_observations
from phase4_background_budget import register
from prepare_phase4_generalisation import dump

OUT=RUN/'followup_ABC/A/prefixes'
SEEDS=(840000007,840000014,840000004,840000010,840000005,840000011)
PREFIXES=(13,26,52,104,156)


def scale_fit(y):
    x=np.array(PREFIXES,dtype=float);y=np.asarray(y);fits={}
    for name,basis in [('linear_weeks',x),('sqrt_weeks',np.sqrt(x))]:
        a=float(y@basis/(basis@basis));res=float(np.sum((y-a*basis)**2));fits[name]=dict(coefficient=a,SSE=res)
    positive=y>0
    fits['log_log_exponent']=float(np.polyfit(np.log(x[positive]),np.log(y[positive]),1)[0]) if positive.sum()>1 else None
    fits['closer_of_two']=min(('linear_weeks','sqrt_weeks'),key=lambda key:fits[key]['SSE'])
    fits['scope']='Descriptive five-prefix fits; neither shape is a causal proof. Transients and hidden-stock integration can also change scaling.'
    return fits


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');args=p.parse_args();setup();register('six_world_likelihood_prefixes');OUT.mkdir(parents=True,exist_ok=True)
    checkpoint=RUN/'checkpoints/step_015000.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=True);actor=model('Bhead4')[0];actor.load_state_dict(state['state_dict']);actor.eval()
    provenance=dict(checkpoint_sha256=sha(checkpoint),prefixes=list(PREFIXES),histories=8,CPU_only=True,priority='IDLE')
    start=time.perf_counter();reports=[]
    for seed in (SEEDS[:1] if args.pilot else SEEDS):
        folder=OUT/str(seed);folder.mkdir(exist_ok=True);g=torch.load(DATA/f'policies/fresh_3_{seed}.pt',map_location='cpu',weights_only=True,mmap=True)
        with np.load(RUN/f'background/exact_histories/3_{seed}.npz',allow_pickle=False) as z:q=z['quantities'];prices=z['prices'];k=z['K_grid'];usage=z['usage_grid']
        rows=[];exact=[];neural=[];tick=time.perf_counter()
        for ci in ([4] if args.pilot else range(len(g['records']))):
            dest=folder/f'candidate_{ci:03d}.npz'
            if dest.exists() and not args.pilot:
                with np.load(dest,allow_pickle=False) as z:exact.append(z['exact']);neural.append(z['neural']);rows.append(json.loads(str(z['metadata_json'])))
                continue
            started=time.perf_counter();record=g['records'][ci];plan,scores=compile_observations(record,q,prices,prefixes=PREFIXES)
            e=score_observations(scores,plan,prefixes=PREFIXES)[1]
            qs,_,_,_,_=candidate(actor,record,plan,check=args.pilot)
            n=score_observations(torch.tensor(qs),plan,prefixes=PREFIXES)[1]
            ee=np.stack([e[t][0].numpy() for t in PREFIXES]);nn=np.stack([n[t][0].numpy() for t in PREFIXES])
            with np.load(RUN/f'fresh_recovery15000/world_3_{seed}/candidate_{ci:03d}.npz',allow_pickle=False) as z:err=same_finite(nn[-1],z['curve_15000'],tolerance=1e-9)
            meta=dict(seed=seed,candidate=ci,seconds=time.perf_counter()-started,terminal_replay_error=err,provenance=provenance)
            if not args.pilot:
                pending=dest.with_suffix('.pending')
                with pending.open('wb') as f:np.savez_compressed(f,exact=ee,neural=nn,metadata_json=np.array(json.dumps(meta)))
                pending.replace(dest);dump(OUT/'progress.json',dict(status='RUNNING',seed=seed,candidates_done=ci+1,candidates_total=len(g['records'])))
            exact.append(ee);neural.append(nn);rows.append(meta)
        if args.pilot:
            result=dict(status='CPU_CHECK_PASS',candidate_seconds=rows[0]['seconds'],terminal_replay_error=rows[0]['terminal_replay_error'],provenance=provenance)
            dump(OUT/'cpu_check.json',result);print(json.dumps(result));return
        exact=np.stack(exact,-1);neural=np.stack(neural,-1);prefix=[]
        for i,t in enumerate(PREFIXES):
            _,ec=curves(exact[i],len(usage),len(k));_,nc=curves(neural[i],len(usage),len(k));delta,slope,rms,maximum=metrics(ec,nc,k)
            prefix.append(dict(weeks=t,RMS_pooled=float(np.sqrt(np.mean(delta**2))),mean_slope=float(slope.mean()),RMS_slope=float(np.sqrt(np.mean(slope**2))),
                per_history_RMS=rms.tolist(),per_history_slope=slope.tolist(),centred_neural_minus_exact=delta.tolist()))
        report=dict(seed=seed,provenance=provenance,prefixes=prefix,RMS_scaling=scale_fit([v['RMS_pooled'] for v in prefix]),slope_scaling=scale_fit([v['RMS_slope'] for v in prefix]),seconds=time.perf_counter()-tick,candidate_times=rows)
        dump(folder/'report.json',report);reports.append(report);dump(OUT/'world_progress.json',dict(status='RUNNING',worlds_done=len(reports),worlds_total=6))
    dump(OUT/'summary.json',dict(status='COMPLETE',worlds=reports,seconds=time.perf_counter()-start,provenance=provenance));dump(OUT/'world_progress.json',dict(status='COMPLETE',worlds_done=6,worlds_total=6))
    lines=['# Prefix likelihood error at checkpoint15000','','Same six requested worlds and saved8 histories, no simulation/training changes. Each K curve marginalizes usage with the uniform prior and is separately centred over K. Terminal curves verified against saved156-week inference.','',
           '| World | Weeks | Centred delta RMS | Mean slope | RMS slope |','|---|---:|---:|---:|---:|']
    for w in reports:
        for v in w['prefixes']:lines.append(f"| {w['seed']} | {v['weeks']} | {v['RMS_pooled']:.6f} | {v['mean_slope']:+.6f} | {v['RMS_slope']:.6f} |")
        lines+=['',f"World{w['seed']}: RMS growth fits {json.dumps(w['RMS_scaling'])}; slope growth fits {json.dumps(w['slope_scaling'])}. Wall seconds (including intentional pauses){w['seconds']:.2f}.",'']
    (ROOT/'docs/phase4_likelihood_prefix_diagnostic.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(dict(status='COMPLETE',seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__':main()
