"""Untouched probability/sequence V1; never used for checkpoint selection."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import phase4_runtime as rt
import numpy as np
import torch
from phase4_runout_actor import RunoutPolicy
from phase4_runout_load import load
from phase4_worlds import scenarios
from phase4_runout_menus import prepare_complete
from phase4_joint import prepare
from phase4_basket import take_world
from stream_phase4_runout import record
from phase4_score_sequences import simulate,metrics
from phase4_sequences import GATE,summarize
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'runout_actor/sequence_validation'


def mdp_from_record(r,s,device):
    w={k:v.to(device) for k,v in r['world'].items()};m=prepare_complete(w) if 'cash' in w else prepare(w)
    q=torch.stack([w['quantities'][0,k,m['actions'][:,k]] for k in range(r['products'])],-1).cpu().numpy()
    inventory=m['inventory'].cpu().numpy();available=inventory[:,None,:]+q[None]
    usage=np.array([i.usage for i in s.items]);after=np.maximum(available-usage,0)
    return dict(scenario=s,inventory=inventory,quantities=q,trip=(q>0).any(-1),
        next_stock=after,shortage=np.maximum(usage-available,0),next_indices=m['next'].cpu().numpy(),
        price_transition=np.array(s.price_transition)),m


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','final'),default='dry')
    ap.add_argument('--checkpoint',default=str(rt.OUT/'runout_actor/stream/best.pt'));args=ap.parse_args()
    torch.set_num_threads(1);start=time.perf_counter();path=Path(args.checkpoint);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True);actor,saved=load(path,'cpu')
    if args.stage=='final':
        dry=json.loads((OUT/'dry.json').read_text())
        if dry['status']!='PASS' or dry['checkpoint_sha256']!=digest:raise RuntimeError('Run CPU sequence controls for this exact checkpoint first.')
        variant='two_runouts' if saved['version']=='continuous_two_runouts_v1' else 'first_runout'
        recovery=json.loads((rt.OUT/f'runout_actor/downstream/{variant}/full/manifest.json').read_text())
        if recovery['status']!='COMPLETE' or recovery['checkpoint_sha256']!=digest:raise RuntimeError('Finish recovery for this exact checkpoint before final V1.')
        if not all(x['conditional_cost_budget_passed'] for x in recovery['summary'].values()):raise RuntimeError('Recovery cost gate has not passed; preserve the untouched final worlds.')
        seed_base=1050901;count=32
    else:seed_base=1150901;count=4
    rows=[]
    for j in (2,3):
        for i,s in enumerate(scenarios(count,j,seed_base+j,small=True)):
            if args.stage=='dry' and i not in (1,3):continue
            r=record(s,'cpu',complete=(i%4==3));mdp,m=mdp_from_record(r,s,'cpu');parts=[]
            with torch.no_grad():
                for ids in torch.arange(len(m['stocks'])).split(128):
                    w=take_world(m['expanded'],ids);d=actor.distribution(w,m['stocks'][ids],m['prices'][ids])
                    parts.append(actor.log_prob(d,m['actions'][None].expand(len(ids),-1,-1)).exp().numpy())
            q=np.concatenate(parts).reshape(3,m['s'],m['a']);p=r['log_teacher'].exp().numpy().reshape(q.shape)
            uniforms=np.random.default_rng(1530901+j*100+i).random((GATE['paths'],GATE['weeks'],2))
            a,visits,_=simulate(mdp,p,uniforms);b,_,_=simulate(mdp,q,uniforms)
            if args.stage=='dry':
                if any(metrics(a,a,mdp).values()):raise RuntimeError('Identity sequence control failed.')
                wrong=np.zeros_like(p);wrong[:,:,0]=1;empty,_,_=simulate(mdp,wrong,uniforms)
                if metrics(a,empty,mdp)['absolute_trip_frequency_error']<=.05:raise RuntimeError('Wrong-policy sequence control was not detected.')
            tv=abs(p-q).sum(-1)/2
            row=dict(products=j,world=i,complete_menu='cash' in r['world'],mean_policy_tv=float(tv.mean()),
                occupied_policy_tv=float((tv*visits).sum()/visits.sum()),**metrics(a,b,mdp))
            rows.append(row);print(json.dumps(row),flush=True)
    summary={str(j):summarize([r for r in rows if r['products']==j]) for j in (2,3)}
    result=dict(status='PASS' if args.stage=='dry' else 'SCORED',checkpoint_sha256=digest,checkpoint_step=saved['step'],
        records=rows,by_products=summary,stage=args.stage,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
        final_worlds_used=args.stage=='final',seeds={str(j):seed_base+j for j in (2,3)},gate=GATE)
    rt.dump(OUT/(args.stage+'.json'),result)


if __name__=='__main__':main()
