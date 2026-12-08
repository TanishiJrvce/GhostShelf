"""Actual matched/full-menu CPU preflight for the two-runout extension."""
import argparse
import json
import time
import phase4_runtime as rt
import torch
import numpy as np
from phase4_runout_two import RunoutTwoPolicy
from phase4_runout_batch import update
from stream_phase4_runout import sample_pool
from run_phase4_sigma_test import peak_memory_mb

ap=argparse.ArgumentParser();ap.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=ap.parse_args()
torch.set_num_threads(1);start=time.perf_counter()
if args.device=='cuda':
    check=json.loads((rt.OUT/'runout_actor/two_runouts/actual_batch_cpu.json').read_text())
    if check['status']!='PASS':raise RuntimeError('Run the actual 32-world two-runout CPU batch first.')
    torch.cuda.reset_peak_memory_stats()
shard=dict(entries=[f'cpu_dry/{j}_{i}.pt' for j in (2,3) for i in range(16)],pairs=[(12,13),(14,15),(28,29),(30,31)])
records,pairs=sample_pool([shard],np.random.default_rng(650904));saved=torch.load(rt.OUT/'runout_actor/two_runouts/fit8_best.pt',weights_only=True,map_location=args.device)
actor=RunoutTwoPolicy(saved['width']).to(args.device);actor.load_state_dict(saved['state_dict']);opt=torch.optim.Adam(actor.parameters(),lr=.0005)
loss,pair,norm=update(actor,records,opt,np.random.default_rng(650905),args.device,states=4 if args.device=='cpu' else 32,matched=pairs)
if args.device=='cuda':torch.cuda.synchronize()
result=dict(status='PASS',device=args.device,worlds=32,matched_worlds=8,policy_kl=loss,pair_loss=pair,gradient_norm=norm,
    seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
if args.device=='cuda':result['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
rt.dump(rt.OUT/f'runout_actor/two_runouts/actual_batch_{args.device}.json',result);print(json.dumps(result),flush=True)
