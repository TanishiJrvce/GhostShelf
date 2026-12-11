"""Requested native basket-distribution timing; no joint basket enumeration.

J>3 is a runtime extrapolation only. Menus and exact independent-policy
conditioning are compiled before timing, identically for both networks.
"""
import hashlib
import json
import time
from dataclasses import replace
import numpy as np
import torch
import phase4_runtime as rt
from phase4_information_models import model
from hold_phase4_system_awake import SystemAwake as KeepAwake
from phase4_conditioned_runout import single_conditions
from phase4_history_data import independent_world,full_menus
from phase4_complete_world import complete_world
from phase4_io import save_torch
from run_phase4_information_convergence import OUT


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    checkpoints={v:OUT/v/'checkpoint_010000.pt' for v in ('B2b','A4')}
    if not all(p.exists() for p in checkpoints.values()):raise RuntimeError('Both complete10000-update checkpoints required')
    actors={}
    for variant,path in checkpoints.items():
        actor,_=model(variant);state=torch.load(path,weights_only=True,map_location='cpu');actor.load_state_dict(state['state_dict']);actor.eval();actors[variant]=actor
    rows=[];worlds=[]
    with KeepAwake() as awake:
        for j in (3,10,50):
            seed=20261228+j;scenario=replace(independent_world(seed,j),shared_order_cost=2.,sigma=.1)
            w,metadata=complete_world(scenario,full_menus(scenario,0,np.random.default_rng(seed)))
            single_conditions(w);stock=w['context'][:,:,5].float()/2;price=torch.tensor([1])
            worlds.append(dict(products=j,seed=seed,world=w,stock=stock,price=price))
            for device in ('cpu','cuda'):
                for variant,actor in actors.items():
                    actor=actor.to(device);dw={k:v.to(device) for k,v in w.items()};x=stock.to(device);r=price.to(device)
                    repeats=(20 if j==3 else 5 if j==10 else 3) if device=='cpu' else (20 if j==3 else 10 if j==10 else 5)
                    # Representative CPU path always precedes the GPU path.
                    actor.distribution(dw,x,r)
                    if device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    times=[]
                    for _ in range(repeats):
                        start=time.perf_counter();d=actor.distribution(dw,x,r)
                        if not torch.isfinite(d['logz']).all():raise RuntimeError('Nonfinite benchmark normalizer')
                        if device=='cuda':torch.cuda.synchronize()
                        times.append(time.perf_counter()-start)
                    row=dict(variant=variant,device=device,products=j,extrapolation_beyond_trained_J=j>3,
                        repeats=repeats,median_seconds=float(np.median(times)),min_seconds=min(times),max_seconds=max(times),
                        local_menu_columns=w['quantities'].shape[-1],native_distribution_only=True,
                        conditioning_and_menu_setup_excluded=True,peak_GPU_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)
                    rows.append(row);print(json.dumps(row),flush=True)
        ratios=[]
        for device in ('cpu','cuda'):
            for j in (3,10,50):
                a=next(r for r in rows if r['variant']=='A4' and r['device']==device and r['products']==j)
                b=next(r for r in rows if r['variant']=='B2b' and r['device']==device and r['products']==j)
                ratios.append(dict(device=device,products=j,A4_over_current_decoder_component=a['median_seconds']/b['median_seconds']))
        save_torch(OUT/'latency_worlds.pt',worlds)
        result=dict(status='COMPLETE',rows=rows,ratios=ratios,checkpoint_hashes={v:hashlib.sha256(p.read_bytes()).hexdigest() for v,p in checkpoints.items()},
            scope='One independent synthetic basket per J, same full menus/stock/price for both models; runtime only, no policy-accuracy evidence at J10/50.',
            phase5_projection='Ratios apply to the decoder forward component. End-to-end Phase5 cost also includes inventory filtering and parameter-grid work, not measured here.',keep_awake=awake.record)
        rt.dump(OUT/'A4_latency.json',result)


if __name__=='__main__':main()
