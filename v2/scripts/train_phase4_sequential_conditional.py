"""Unbiased chain-rule policy training without neural joint enumeration.

For each state, sample a prefix from the teacher and use the exact teacher
conditional over the next product. Expected conditional cross entropy sums
to the joint-policy cross entropy. More states fit in each update because
the network scores local choices, never every Cartesian basket.
"""
import argparse,hashlib,json,time
import phase4_runtime as rt
import numpy as np
import torch
from train_phase4_sequential import data,batch,assess,controls
from phase4_sigma_batch import WorkspaceCache
from phase4_sequential_actor import SequentialTripPolicy
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'sequential_conditional'


def update(actor,work,opt,rng,device,states=128):
    opt.zero_grad();objective=0.
    for m in work:
        ids=torch.as_tensor(rng.integers(len(m['stocks']),size=states),device=device)
        w,s,p=batch(m,ids);d=actor.distribution(w,s,p)
        teacher=m['teacher'].reshape(-1,m['a'])[ids]
        drawn=torch.multinomial(teacher,1)[:,0];chosen=m['actions'][drawn]
        loss=0.
        for index in range(m['products']):
            mask=(m['actions'][None,:,:index]==chosen[:,None,:index]).all(-1)
            conditional=teacher*mask
            conditional=conditional/conditional.sum(-1,keepdim=True)
            target=torch.zeros((states,w['quantities'].shape[-1]),device=device,dtype=torch.float64)
            target.scatter_add_(1,m['actions'][None,:,index].expand(states,-1),conditional)
            logs=actor.conditional(d,chosen[:,None,:index],index)[:,0]
            if bool(((target>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Conditional support mismatch.')
            loss=loss-(target*torch.where(torch.isfinite(logs),logs,0)).sum(-1).mean()/len(work)
        if not torch.isfinite(loss):raise RuntimeError('Conditional policy loss is nonfinite.')
        loss.backward();objective+=float(loss.detach())
    if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Conditional gradient is nonfinite.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);opt.step();return objective


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','fit'),default='dry');ap.add_argument('--device',default='cpu');ap.add_argument('--steps',type=int,default=6000);args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(164092);OUT.mkdir(parents=True,exist_ok=True)
    code={name:hashlib.sha256((rt.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in ('train_phase4_sequential_conditional.py','phase4_sequential_actor.py')}
    if args.stage=='fit':
        dry=json.loads((OUT/'cpu_dry.json').read_text())
        if dry['status']!='PASS' or dry['code_sha256']!=code:raise RuntimeError('Pass current conditional CPU path first.')
    cache=WorkspaceCache(data(),args.device,256*1024**2);work=[cache.get(j,i) for j in (2,3) for i in range(4)]
    saved=torch.load(rt.OUT/'sequential_actor/best.pt',weights_only=True,map_location=args.device)
    actor=SequentialTripPolicy(saved['width']).to(args.device);actor.load_state_dict(saved['state_dict'])
    opt=torch.optim.Adam(actor.parameters(),lr=.0005);rng=np.random.default_rng(164092);start=time.perf_counter()
    manifest=dict(status='RUNNING',code_sha256=code,source_step=saved['step'],fixed_fit_passed=False,decoder_frozen=False)
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage=='dry':
            result=controls(actor,work);losses=[update(actor,work,opt,rng,args.device) for _ in range(3)]
            result.update(status='PASS',code_sha256=code,losses=losses,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
            rt.dump(OUT/'cpu_dry.json',result);print(json.dumps(result),flush=True)
        else:
            history=[];best=float('inf')
            for step in range(1,args.steps+1):
                loss=update(actor,work,opt,rng,args.device)
                if step==1 or step%100==0:
                    score=assess(actor,work);score.update(step=step,loss=loss,seconds=time.perf_counter()-start);history.append(score)
                    state=dict(state_dict=actor.state_dict(),width=actor.width,version=actor.version,step=step,source_step=saved['step'],optimizer=opt.state_dict(),code_sha256=code)
                    save_torch(OUT/'latest.pt',state)
                    if score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/'best.pt',state)
                    rt.dump(OUT/'history.json',history);print(json.dumps(score),flush=True)
                    if best<.03:break
            manifest.update(fixed_fit_passed=best<.03,worst_tv=best)
        manifest.update(status='COMPLETE',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
        if args.device=='cuda':manifest['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()
