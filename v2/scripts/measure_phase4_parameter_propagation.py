"""Exact CPU perturbations of K and consumption, independent of neural results."""
import json,time
import numpy as np
import torch
import phase4_runtime as rt
from derive_phase4_acceptance import physical_world,outcomes,posterior
from phase4_history_data import independent_world
from phase4_stream_pool import paths_for
from build_phase4_full_history_cache import cache_path
from phase4_complete_world import prepare_complete
from phase4_batched_history_targets import batched_control
from run_phase4_sigma_test import peak_memory_mb
OUT=rt.OUT/'acceptance_derivation'

@torch.no_grad()
def main():
    torch.set_num_threads(1);start=time.perf_counter();rows=[]
    for j in (2,3):
        for i in (0,1):
            record=json.loads((OUT/f'exact_{j}_{i}.json').read_text());p,_=cache_path(paths_for(j)[i]);group=torch.load(p,weights_only=True,map_location='cpu')
            c,k=group['truth'];ci=group['coordinates'][0].index(c);ki=group['coordinates'][1].index(k);idx=ci*group['grid'][1]+ki
            f=np.array(record['exact_outcome_candidate_map']);reference=f[idx];sf=np.sqrt(np.mean(np.array(record['exact_outcome_posterior_sd'])**2,axis=0))
            base=independent_world(group['seed']+j,j);world=group['records'][idx]['world']
            for magnitude in (.1,.25):
                delta=magnitude if k+magnitude<=4 else -magnitude
                shifted={key:v.clone() for key,v in world.items()};shifted['shared']=torch.tensor([k+delta],dtype=torch.float64)
                flat={key:v.clone() for key,v in shifted.items()};posted=torch.tensor([[list(it.prices) for it in base.items]],dtype=torch.float64)
                flat['cash']=posted[:,:,:,None]*flat['quantities'].double()[:,:,None]
                models=[prepare_complete(physical_world(v)) for v in (shifted,flat)];policies,_=batched_control(models)
                result=[outcomes(m,p[0]) for m,p in zip(models,policies)];effect=np.r_[result[0],result[1]-result[0]]-reference
                rows.append(dict(products=j,world=i,parameter='K',delta=delta,outcome_names=record['outcome_names'],outcome_error=effect.tolist(),exact_posterior_outcome_SD=sf.tolist()))
            neighbor=ci+1 if ci+1<len(group['coordinates'][0]) else ci-1;other=neighbor*group['grid'][1]+ki
            rows.append(dict(products=j,world=i,parameter='consumption1',delta=group['coordinates'][0][neighbor]-c,outcome_names=record['outcome_names'],outcome_error=(f[other]-reference).tolist(),exact_posterior_outcome_SD=sf.tolist()))
    rt.dump(OUT/'parameter_perturbations.json',dict(status='COMPLETE',CPU_only=True,rows=rows,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),scope='First2 fixed worlds/size; K exact+/-0.1,0.25 within domain; consumption exact adjacent0.5; no neural results used.'))
    print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
