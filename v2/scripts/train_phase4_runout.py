"""Measured CPU fit and fresh-pool policy/matched-parameter replay training."""
import argparse
import hashlib
import json
import time
from dataclasses import replace
import phase4_runtime as rt
import numpy as np
import torch
from phase4_runout_actor import RunoutPolicy
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_basket import take_world
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'runout_actor';DATA=rt.DATA/'runout_actor'


def source_hashes():
    return {name:hashlib.sha256((rt.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in
        ('phase4_runout_actor.py','train_phase4_runout.py','phase4_menu_economics.py','phase4_value_worlds.py','phase4_joint.py')}


@torch.no_grad()
def record(s,device):
    start=time.perf_counter();w=value_world([s],device,baseline='surrogate');m=prepare(w)
    target,n=control_target(m);p,logs,_=soft_policy_from_table(m,target)
    out=dict(world={k:v.cpu() for k,v in w.items()},stocks=m['stocks'].cpu(),prices=m['prices'].cpu(),
        actions=m['actions'].cpu(),teacher=p.reshape(-1,m['a']).float().cpu(),log_teacher=logs.reshape(-1,m['a']).cpu(),products=len(s.items),
        planner_iterations=n,seconds=time.perf_counter()-start)
    out['target_cast_tv']=float(abs(p-out['teacher'].to(device).double().reshape_as(p)).sum(-1).max()/2)
    if out['target_cast_tv']>1e-5:raise RuntimeError('Target cast exceeds numerical budget.')
    return out


def prediction(actor,r,rows,device):
    w={k:v.to(device).expand(len(rows),*v.shape[1:]) for k,v in r['world'].items()}
    d=actor.distribution(w,r['stocks'][rows].to(device),r['prices'][rows].to(device))
    logs=actor.log_prob(d,r['actions'].to(device)[None].expand(len(rows),-1,-1))
    target=r['teacher'][rows].double().to(device)
    clean=torch.where(torch.isfinite(logs),logs,0)
    kl=(target*(target.clamp(min=1e-300).log()-clean)).sum(-1).mean()
    return logs,target,kl


def update(actor,records,optimizer,rng,device,states=64,matched=()):
    optimizer.zero_grad();objective=0.;selected=[]
    # Paired worlds have identical stock grids and menu identities.
    paired={b:a for a,b in matched}
    for i,r in enumerate(records):
        ids=selected[paired[i]] if i in paired else torch.tensor(rng.integers(len(r['stocks']),size=states))
        selected.append(ids)
        _,_,loss=prediction(actor,r,ids,device)
        (loss/len(records)).backward();objective+=float(loss.detach())/len(records)
    pair_loss=0.
    for a,b in matched:
        la,pa,_=prediction(actor,records[a],selected[a],device)
        lb,pb,_=prediction(actor,records[b],selected[b],device)
        valid=torch.isfinite(la)&torch.isfinite(lb)
        ta=records[a]['log_teacher'][selected[a]].to(device);tb=records[b]['log_teacher'][selected[b]].to(device)
        exact_change=torch.where(valid,tb-ta,torch.zeros_like(ta))
        change=torch.where(valid,lb-la,torch.zeros_like(la))
        # Midpoint exact weighting treats both parameter settings symmetrically.
        penalty=((pa+pb)/2*(change-exact_change).square()).sum(-1).mean()/len(matched)
        if not torch.isfinite(penalty):raise RuntimeError('Matched likelihood-change loss is nonfinite.')
        penalty.backward();pair_loss+=float(penalty.detach())
    if not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite runout training gradient.')
    norm=float(torch.nn.utils.clip_grad_norm_(actor.parameters(),10));optimizer.step()
    return objective,pair_loss,norm


@torch.no_grad()
def assess(actor,records,device):
    rows=[]
    for i,r in enumerate(records):
        total=0.
        for ids in torch.arange(len(r['stocks'])).split(128):
            logs,p,_=prediction(actor,r,ids,device);total+=float(abs(logs.exp()-p).sum()/2)
        rows.append(dict(world=i,products=r['products'],mean_tv=total/len(r['stocks'])))
    return dict(mean_tv=float(np.mean([r['mean_tv'] for r in rows])),worst_tv=max(r['mean_tv'] for r in rows),records=rows)


def fixed():
    path=DATA/'eight_worlds_v2.pt'
    if path.exists():return torch.load(path,weights_only=True,map_location='cpu')
    result=[record(s,'cpu') for j in (2,3) for i,s in enumerate(scenarios(5,j,107314+j,small=True)) if i in (1,2,3,4)]
    save_torch(path,result);return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','fit8','benchmark'),default='dry')
    ap.add_argument('--steps',type=int,default=1500);args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(450901);OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    manifest=dict(status='RUNNING',stage=args.stage,source=source_hashes());rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage in ('dry','fit8'):
            records=fixed();actor=RunoutPolicy(64);opt=torch.optim.Adam(actor.parameters(),lr=.001);rng=np.random.default_rng(450901)
            if args.stage=='fit8':
                check=json.loads((OUT/'dry_manifest.json').read_text())
                if check['status']!='PASS' or check['source']!=source_hashes():raise RuntimeError('Run current CPU dry training before fit8.')
            history=[];best=float('inf')
            for step in range(1,(3 if args.stage=='dry' else args.steps)+1):
                loss,pair,norm=update(actor,records,opt,rng,'cpu')
                if step==1 or step%100==0 or step==args.steps:
                    score=assess(actor,records,'cpu');row=dict(step=step,kl=loss,gradient_norm=norm,score=score,seconds=time.perf_counter()-start)
                    history.append(row);rt.dump(OUT/(args.stage+'_history.json'),history);print(json.dumps(row),flush=True)
                    saved=dict(state_dict=actor.state_dict(),width=64,version=actor.version,step=step,source=source_hashes())
                    save_torch(OUT/(args.stage+'_latest.pt'),saved)
                    if score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/(args.stage+'_best.pt'),saved)
            manifest['best_worst_tv']=best
        else:
            check=json.loads((OUT/'dry_manifest.json').read_text())
            if check['status']!='PASS' or check['source']!=source_hashes():raise RuntimeError('CPU dry training is required before GPU benchmarking.')
            torch.cuda.reset_peak_memory_stats();rows=[]
            for j in (2,3):
                for i,s in enumerate(scenarios(4,j,650901+j,small=True)):
                    torch.cuda.synchronize();tick=time.perf_counter();r=record(s,'cuda');torch.cuda.synchronize()
                    rows.append(dict(products=j,index=i,seconds=time.perf_counter()-tick,states=len(r['stocks']),joint_actions=len(r['actions'])))
                    print(json.dumps(rows[-1]),flush=True)
            manifest.update(records=rows,peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
        manifest.update(status='PASS',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()
