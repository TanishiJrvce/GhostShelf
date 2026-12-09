"""Policy-only CPU preflight and fixed-world fit for sequential basket scores."""
import argparse,json,time
from pathlib import Path
import phase4_runtime as rt
import numpy as np
import torch
from phase4_sequential_actor import SequentialTripPolicy
from phase4_sigma_batch import WorkspaceCache
from phase4_basket import take_world,local_economics
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'sequential_actor'


def data():
    source=Path('C:/Users/jtani/Downloads/POME_EL_v2/v2/data/simulated/phase4/joint_value')
    result={}
    for j in (2,3):
        saved=torch.load(source/f'critic_train_{j}/dataset.pt',weights_only=True,map_location='cpu')
        result[j]={k:[v[i] for i in (1,2,3,4)] for k,v in saved.items()}
    return result


def batch(m,ids):
    return {k:v[ids] for k,v in m['expanded'].items()},m['stocks'][ids],m['prices'][ids]


@torch.no_grad()
def assess(actor,work):
    records=[]
    for m in work:
        error=0.; n=0
        for ids in torch.arange(len(m['stocks']),device=m['stocks'].device).split(32):
            w,s,p=batch(m,ids); logs=actor.log_prob(actor.distribution(w,s,p),m['actions'][None].expand(len(ids),-1,-1))
            if not torch.allclose(logs.exp().sum(-1),torch.ones(len(ids),device=logs.device,dtype=torch.float64),atol=1e-8,rtol=0):raise RuntimeError('Non-normalized sequential basket distribution.')
            error+=float((logs.exp()-m['teacher'].reshape(-1,m['a'])[ids]).abs().sum(-1).sum()/2); n+=len(ids)
        records.append(dict(products=m['products'],setting=m['setting'],mean_tv=error/n))
    return dict(records=records,worst_tv=max(r['mean_tv'] for r in records),mean_tv=float(np.mean([r['mean_tv'] for r in records])))


def controls(actor,work):
    zero_error=0.; pack_error=0.; pack_checks=0
    for m in work:
        ids=torch.arange(min(4,len(m['stocks'])),device=m['stocks'].device); w,s,p=batch(m,ids)
        zero={**w,'shared':torch.zeros_like(w['shared'])}; d=actor.distribution(zero,s,p)
        actions=m['actions'][None].expand(len(ids),-1,-1); logs=actor.log_prob(d,actions)
        expected=sum(d['logs'][:,item,m['actions'][:,item]] for item in range(m['products']))
        possible=torch.isfinite(expected)
        zero_error=max(zero_error,float((logs[ possible]-expected[possible]).abs().max()))
        distribution=actor.distribution(w,s,p); scored=actor.log_prob(distribution,actions)
        for item in range(m['products']):
            q=w['quantities'][0,item]
            for a in range(len(q)):
                for b in range(a+1,len(q)):
                    if q[a]!=q[b] or not bool(w['action_valid'][0,item,a]&w['action_valid'][0,item,b]):continue
                    aa=torch.zeros(m['products'],device=q.device,dtype=torch.long);bb=aa.clone();aa[item]=a;bb[item]=b
                    lookup={tuple(v):i for i,v in enumerate(m['actions'].tolist())}; ia=lookup[tuple(aa.tolist())];ib=lookup[tuple(bb.tolist())]
                    valid=torch.isfinite(scored[:,ia])&torch.isfinite(scored[:,ib])
                    if valid.any():
                        cost=d['local']['cost']; target=-(cost[:,item,a]-cost[:,item,b])/w['sigma'].double()
                        pack_error=max(pack_error,float((scored[valid,ia]-scored[valid,ib]-target[valid]).abs().max()));pack_checks+=int(valid.sum())
    if zero_error>1e-8 or pack_error>1e-7 or pack_checks==0:raise RuntimeError('Exact economic contract failed.')
    return dict(zero_k_max_log_error=zero_error,equivalent_pack_max_log_odds_error=pack_error,equivalent_pack_checks=pack_checks)


def update(actor,work,opt,rng,device):
    opt.zero_grad(); total=0.
    # Four balanced copies of each fixed world give 32 draws, coalesced into
    # eight unique environments with unchanged gradient weights.
    for m in work:
        ids=torch.as_tensor(rng.integers(len(m['stocks']),size=16),device=device)
        w,s,p=batch(m,ids); logs=actor.log_prob(actor.distribution(w,s,p),m['actions'][None].expand(len(ids),-1,-1))
        target=m['teacher'].reshape(-1,m['a'])[ids]; clean=torch.where(torch.isfinite(logs),logs,0)
        loss=-(target*clean).sum(-1).mean()/len(work)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite sequential agreement loss.')
        loss.backward();total+=float(loss.detach())
    if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite sequential gradient.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);opt.step();return total


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','fit'),default='dry');ap.add_argument('--steps',type=int,default=4000);ap.add_argument('--device',default='cpu');args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(164091);OUT.mkdir(parents=True,exist_ok=True)
    import hashlib
    code={name:hashlib.sha256((rt.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in ('phase4_sequential_actor.py','train_phase4_sequential.py')}
    if args.stage=='fit':
        dry=json.loads((OUT/'cpu_dry.json').read_text())
        if dry['status']!='PASS' or dry['code_sha256']!=code:raise RuntimeError('Run the current representative CPU path first.')
    cache=WorkspaceCache(data(),args.device,256*1024**2); work=[cache.get(j,i) for j in (2,3) for i in range(4)]
    actor=SequentialTripPolicy().to(args.device);opt=torch.optim.Adam(actor.parameters(),lr=.001);rng=np.random.default_rng(164091);start=time.perf_counter()
    manifest=dict(status='RUNNING',stage=args.stage,device=args.device,code_sha256=code,decoder_frozen=False)
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage=='dry':
            result=controls(actor,work);losses=[update(actor,work,opt,rng,args.device) for _ in range(3)]
            result.update(status='PASS',code_sha256=code,losses=losses,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
            rt.dump(OUT/'cpu_dry.json',result);print(json.dumps(result),flush=True)
        else:
            best=float('inf');history=[]
            for step in range(1,args.steps+1):
                loss=update(actor,work,opt,rng,args.device)
                if step==1 or step%100==0:
                    score=assess(actor,work);score.update(step=step,loss=loss,seconds=time.perf_counter()-start);history.append(score)
                    rt.dump(OUT/'fixed_history.json',history)
                    saved=dict(state_dict=actor.state_dict(),width=actor.width,version=actor.version,step=step,optimizer=opt.state_dict(),code_sha256=code)
                    save_torch(OUT/'latest.pt',saved)
                    if score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/'best.pt',saved)
                    print(json.dumps(score),flush=True)
                    if best<.03:break
            manifest.update(worst_fixed_world_tv=best,fixed_fit_passed=best<.03)
        manifest.update(status='COMPLETE',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
        if args.device=='cuda':manifest['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()
