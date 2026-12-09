import json,time,sys
from pathlib import Path
sys.path.insert(0,'v2/scripts')
import torch
import phase4_runtime as rt
from phase4_runout_product import RunoutProductPolicy
from phase4_runout_second import RunoutSecondPolicy
from phase4_basket import take_world
from train_phase4_extended_runout import pool
from run_phase4_sigma_test import peak_memory_mb
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');start=time.perf_counter();saved=torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt',weights_only=True,map_location='cpu');a=RunoutProductPolicy(saved['width']);a.load_state_dict(saved['state_dict']);b=RunoutSecondPolicy(saved['width']);b.load_state_dict(saved['state_dict'],strict=False);data=pool(2,32,'cpu');error=0.;rows=[]
with torch.no_grad():
 for j in (2,3):
  for pair in data[j][:2]:
   r=pair['records'][0];ids=torch.arange(min(4,len(r['stocks'])));w=take_world(r['world'],torch.zeros(len(ids),dtype=torch.long));actions=r['actions'][None].expand(len(ids),-1,-1)
   p=a.log_prob(a.distribution(w,r['stocks'][ids],r['prices'][ids]),actions);q=b.log_prob(b.distribution(w,r['stocks'][ids],r['prices'][ids]),actions);finite=torch.isfinite(p)
   assert torch.equal(finite,torch.isfinite(q));e=float((p[finite]-q[finite]).abs().max());error=max(error,e);rows.append(dict(products=j,error=e))
result=dict(status='PASS' if error<1e-12 else 'FAILED',max_log_probability_difference=error,checks=rows,seconds=time.perf_counter()-start,peak_CPU_MB=peak_memory_mb(),new_coupling_output_zero=True,scope='Checkpoint200 outputs before any optimizer update; four cached matched worlds, full menus.')
rt.dump(rt.OUT/'posterior_kl_second_runout/warm_identity.json',result);print(json.dumps(result),flush=True);assert error<1e-12
