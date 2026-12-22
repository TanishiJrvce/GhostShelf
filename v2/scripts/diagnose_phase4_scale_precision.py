"""CPU-only arithmetic control at fixed final weights; no adopted decoder change."""
import itertools,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from phase4_information_models import model
from phase4_fp64_copy import Float64Head4,double_world
from diagnose_phase4_fresh_recovery15000 import setup
import diagnose_phase4_head4_identical_scale as scale
from phase4_symmetric_histories import representative_actions
from validate_phase4_symmetric_exact import scenario

@torch.no_grad()
def main():
 setup();start=time.perf_counter();row=json.loads((scale.OUT/'protocol.json').read_text())['worlds'][0]
 s=scenario(3,2,'flat');s=replace(s,items=tuple(replace(x,usage=row['usage']) for x in s.items),shared_order_cost=row['K'],sigma=row['sigma'])
 checkpoint=scale.RUN/'checkpoints/step_030000.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=True)
 original=model('Bhead4')[0];original.load_state_dict(state['state_dict']);original.eval();reference=Float64Head4(original).eval()
 for name,parameter in original.state_dict().items():
  if not torch.equal(parameter.double(),reference.state_dict()[name].double()):raise RuntimeError('FP64 copy changed checkpoint weights')
 w=scale.model_world(s);m=scale.exact_model(s,scale.OUT/'J3'/f"world_{row['seed']}")
 actions=torch.tensor(list(itertools.product(range(3),repeat=3)),dtype=torch.long)[None]
 results={};all_logs={}
 for label,actor,world,dtype in [('existing_mixed',original,w,torch.float32),('FP64_reference_only',reference,double_world(w,'cpu'),torch.float64)]:
  rows=[];saved=[]
  for price,si in np.ndindex(3,len(m['states'])):
   counts=m['states'][si];stock=torch.tensor(np.repeat(np.arange(5)*.5,counts)[None],dtype=dtype)
   d=actor.distribution(world,stock,torch.tensor([price]));logs=actor.log_prob(d,actions)[0];saved.append(logs.numpy())
   changed=[]
   for chunk in (1,4):
    v=torch.cat([actor.log_prob(d,part)[0] for part in actions.split(chunk,dim=1)])
    if not torch.equal(torch.isfinite(v),torch.isfinite(logs)):raise RuntimeError('Action batch shape changed feasible support')
    changed.append(float(abs(v[logs.isfinite()]-logs[logs.isfinite()]).max()))
   representative=torch.tensor(np.array(list(representative_actions(s,counts))),dtype=torch.long)[None];lo,hi=m['starts'][si:si+2]
   macro=float((actor.log_prob(d,representative)[0]+torch.tensor(m['logmult'][lo:hi])).exp().sum())
   rows.append(dict(price=price,counts=list(map(int,counts)),mass=float(logs.exp().sum()),macro_mass=macro,
                    max_chunk_logprob_difference=max(changed),macro_vs_labelled_mass_difference=abs(macro-float(logs.exp().sum()))))
  results[label]=dict(max_native_mass_error=max(abs(v['mass']-1) for v in rows),max_macro_mass_error=max(abs(v['macro_mass']-1) for v in rows),
   max_batch_logprob_difference=max(v['max_chunk_logprob_difference'] for v in rows),max_macro_vs_labelled_mass_difference=max(v['macro_vs_labelled_mass_difference'] for v in rows),rows=rows)
  all_logs[label]=np.stack(saved)
 mixed,fp=all_logs.values();finite=np.isfinite(mixed);assert np.array_equal(finite,np.isfinite(fp))
 evidence=dict(status='COMPLETE_DIAGNOSTIC_ONLY',checkpoint_sha256=scale.sha(checkpoint),checkpoint_step=30000,world=row,states_checked=105,
   weight_identity_error=0,results=results,max_FP64_vs_mixed_logprob_difference=float(abs(mixed[finite]-fp[finite]).max()),
   max_FP64_vs_mixed_policy_half_L1=float(abs(np.exp(mixed)-np.exp(fp)).sum(1).max()/2),
   production_precision_changed=False,normalization_guard_changed=False,scale_sweep_resumed=False,optimizer_updates=0,seconds=time.perf_counter()-start)
 scale.dump(scale.OUT/'precision_control.json',evidence)
 print(json.dumps({k:v for k,v in evidence.items() if k!='results'}))
 print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in results.items()}))
if __name__=='__main__':main()
