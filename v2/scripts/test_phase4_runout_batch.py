import argparse
import json
import time
import copy
import phase4_runtime as rt
import torch
import numpy as np
from stream_phase4_runout import sample_pool,DATA
from phase4_runout_actor import RunoutPolicy
from train_phase4_runout import update as serial
from phase4_runout_batch import update as batched


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(550902)
    shard=dict(entries=[f'cpu_dry/{j}_{i}.pt' for j in (2,3) for i in range(16)],pairs=[(12,13),(14,15),(28,29),(30,31)])
    records,pairs=sample_pool([shard],np.random.default_rng(550902));a=RunoutPolicy(64).to(args.device);b=copy.deepcopy(a)
    oa=torch.optim.Adam(a.parameters(),lr=.0005);ob=torch.optim.Adam(b.parameters(),lr=.0005)
    start=time.perf_counter();sa=serial(a,records,oa,np.random.default_rng(550903),args.device,states=8,matched=pairs)
    if args.device=='cuda':torch.cuda.synchronize()
    serial_seconds=time.perf_counter()-start;start=time.perf_counter()
    sb=batched(b,records,ob,np.random.default_rng(550903),args.device,states=8,matched=pairs)
    if args.device=='cuda':torch.cuda.synchronize()
    batched_seconds=time.perf_counter()-start
    metric_error=max(abs(x-y)/(1+abs(x)) for x,y in zip(sa,sb))
    grad_error=max(float(abs(oa.state[pa]['exp_avg']-ob.state[pb]['exp_avg']).max()) for pa,pb in zip(a.parameters(),b.parameters()))
    if metric_error>2e-4 or grad_error>2e-4:raise RuntimeError(f'Batching changes objective/gradient: {metric_error}, {grad_error}')
    result=dict(status='PASS',device=args.device,serial=sa,batched=sb,metric_relative_error=metric_error,
        maximum_optimizer_first_moment_error=grad_error,serial_seconds=serial_seconds,batched_seconds=batched_seconds)
    if args.device=='cuda':result['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
    rt.dump(rt.OUT/f'runout_actor/batch_equivalence_{args.device}.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
