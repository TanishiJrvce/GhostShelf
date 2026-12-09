"""CPU-first shared stream-update checks, including actual 32-world batches."""
import argparse,hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_history_data import paired_pool,history_group,primitive_cache
from phase4_history_training import policy_update,history_objective
from phase4_sequential_actor import SequentialTripPolicy
from phase4_history_runout_base import RunoutPolicy
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--full-batch',action='store_true')
    ap.add_argument('--states',type=int,default=32)
    args=ap.parse_args();torch.set_num_threads(1);start=time.perf_counter();out=rt.OUT/'history_training'
    tag='stream_'+args.device+('_32' if args.full_batch else '_fixture')
    code={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
        ('phase4_history_data.py','phase4_history_training.py','phase4_history_paths.py','phase4_history_objective.py','phase4_stationary.py')}
    if args.device=='cuda':
        cpu=json.loads((out/('stream_cpu_32.json' if args.full_batch else 'stream_cpu_dry.json')).read_text())
        if cpu['status']!='PASS' or cpu.get('states_per_world',0)<args.states or cpu.get('source_sha256')!=code:
            raise RuntimeError('Pass the current corresponding CPU workload and state count first.')
        torch.cuda.reset_peak_memory_stats()
    manifest=dict(status='RUNNING',device=args.device,source_sha256=code,full_batch=args.full_batch)
    rt.dump(out/(tag+'_manifest.json'),manifest)
    try:
        # Identical saved CPU targets for CPU/GPU and both actors. Cache is
        # source-versioned; mismatched generator code is never silently reused.
        digest=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()[:12]
        cache=rt.DATA/'history_training'/('preflight_'+str(args.full_batch)+'_'+digest+'.pt')
        if cache.exists():data=torch.load(cache,weights_only=True,map_location='cpu')
        else:
            data=dict(pool=paired_pool(14 if args.full_batch else 1,320631),
                      groups=[history_group(330631+j,j,compact=True,paths=2) for j in (2,3)])
            save_torch(cache,primitive_cache(data))
            data=torch.load(cache,weights_only=True,map_location='cpu')
        rows=[]
        for name,cls in (('runout',RunoutPolicy),('sequential',SequentialTripPolicy)):
            saved=torch.load(out/'warm_start'/(name+'.pt'),weights_only=True,map_location=args.device)
            actor=cls(saved['width']).to(args.device);actor.load_state_dict(saved['state_dict']);opt=torch.optim.Adam(actor.parameters(),lr=1e-4)
            actor_start=time.perf_counter();opt.zero_grad()
            policy=policy_update(actor,data['pool'],np.random.default_rng(340631),args.device,states=args.states,fixture=not args.full_batch)
            histories=[]
            for group in data['groups']:
                h,_,_=history_objective(actor,group,args.device,backward=True);histories.append(h['history_loss'])
            if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite stream gradient.')
            opt.step()
            if args.device=='cuda':torch.cuda.synchronize()
            rows.append(dict(actor=name,policy=policy,history_losses=histories,update_seconds=time.perf_counter()-actor_start))
        result=dict(status='PASS',scope='Update correctness and resources only; not recovery or an accuracy pass.',
            device=args.device,states_per_world=args.states,rows=rows,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),source_sha256=code,cache=str(cache.relative_to(rt.ROOT)))
        if args.device=='cuda':result.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)
        rt.dump(out/(tag+'.json'),result);manifest.update(status='COMPLETE');print(result,flush=True)
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(out/(tag+'_manifest.json'),manifest)


if __name__=='__main__':main()
