"""Shared eight-world neural fit for the requested per-product runout extension."""
import argparse,hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_sigma_batch import WorkspaceCache
from train_phase4_sequential import data,assess
from phase4_history_batches import collate,log_probabilities
from phase4_runout_product import RunoutProductPolicy
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'runout_product_fit8'


def update(actor,work,optimizer,rng,device,states):
    optimizer.zero_grad();losses=[]
    for j in (2,3):
        records=[m for m in work if m['products']==j]
        batch=collate(records,[torch.as_tensor(rng.integers(len(r['stocks']),size=states)) for r in records],device)
        logs=log_probabilities(actor,batch);target=batch['target']
        if bool(((target>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Product-runout actor removes exact action support.')
        clean=torch.where(torch.isfinite(logs),logs,0)
        loss=(target*(target.clamp(min=torch.finfo(target.dtype).tiny).log()-clean)).sum(-1).mean()/2
        if not bool(torch.isfinite(loss)):raise RuntimeError('Product-runout fit loss is nonfinite.')
        loss.backward();losses.append(float(loss.detach()))
    if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Product-runout fit gradient is nonfinite.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step();return sum(losses)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['cpu','probe','fit'],required=True)
    ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(810631);start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    source={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
        ('phase4_runout_product.py','phase4_history_batches.py','fit_phase4_runout_product.py','phase4_history_runout_base.py')}
    device='cpu' if args.stage=='cpu' else 'cuda'
    if args.stage!='cpu':
        check=json.loads((OUT/'cpu.json').read_text())
        if check['status']!='PASS' or check['source']!=source:raise RuntimeError('Pass the current CPU fit update first.')
        torch.cuda.reset_peak_memory_stats()
    warm=rt.OUT/'history_training/warm_start/runout.pt';saved=torch.load(warm,weights_only=True,map_location=device)
    actor=RunoutProductPolicy(saved['width']).to(device);missing=actor.load_state_dict(saved['state_dict'],strict=False)
    if missing.unexpected_keys or any(not k.startswith('phi.') for k in missing.missing_keys):raise RuntimeError('Unexpected warm-start incompatibility.')
    optimizer=torch.optim.Adam(actor.parameters(),lr=5e-4);rng=np.random.default_rng(820631)
    cache=WorkspaceCache(data(),device,256*1024**2);work=[cache.get(j,i) for j in (2,3) for i in range(4)]
    for m in work:m['teacher']=m['teacher'].reshape(-1,m['a'])
    # Fixed-fit batches deliberately revisit these eight worlds. This is a
    # diagnostic learning prerequisite, never the broad fresh-world stream.
    first=0;best=float('inf');rows=[]
    if args.resume:
        saved=torch.load(OUT/'latest.pt',weights_only=True,map_location=device)
        if saved['source']!=source:raise RuntimeError('Fit source changed; preserve before revising.')
        actor.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng_state']
        first=saved['step'];rows=json.loads((OUT/'history.json').read_text());best=min(r['validation']['worst_tv'] for r in rows)
    manifest=dict(status='RUNNING',stage=args.stage,source=source,decoder_frozen=False,fixed_fit_passed=False)
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage in ('cpu','probe'):
            losses=[update(actor,work,optimizer,rng,device,4 if args.stage=='cpu' else 32) for _ in range(2)]
            if device=='cuda':torch.cuda.synchronize()
            result=dict(status='PASS',stage=args.stage,source=source,losses=losses,seconds=time.perf_counter()-start,
                        peak_cpu_mb=peak_memory_mb(),scope='Update correctness/resources only, not an eight-world accuracy pass.')
            if device=='cuda':result.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,
                                           peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)
            rt.dump(OUT/(args.stage+'.json'),result);print(result,flush=True);manifest.update(status='COMPLETE')
        else:
            probe=json.loads((OUT/'probe.json').read_text())
            if probe['status']!='PASS' or probe['source']!=source:raise RuntimeError('Pass the current measured GPU probe first.')
            for step in range(first+1,args.steps+1):
                loss=update(actor,work,optimizer,rng,device,32)
                score=assess(actor,work) if step%100==0 or step==args.steps else None
                if score:
                    row=dict(step=step,loss=loss,validation=score,seconds=time.perf_counter()-start);rows.append(row)
                    rt.dump(OUT/'history.json',rows);print(row,flush=True)
                if step%25==0 or score:
                    state=dict(state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),rng_state=rng.bit_generator.state,
                        step=step,width=actor.width,version=actor.version,source=source,warm_start_sha256=hashlib.sha256(warm.read_bytes()).hexdigest())
                    save_torch(OUT/'latest.pt',state)
                    if score and score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/'best.pt',state)
                if score and score['worst_tv']<.03:
                    manifest.update(fixed_fit_passed=True,step=step);break
            manifest.update(status='COMPLETE',best_worst_tv=best,seconds=time.perf_counter()-start,
                            scope='Eight fixed TRAINING worlds only; TV is a diagnostic and this is not full downstream recovery.')
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()
