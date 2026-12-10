"""New pilot CPU/GPU preflights; no old GPU run is resumed here."""
import argparse,hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
import train_phase4_extended_runout as base
from train_phase4_posterior_kl import draw_history
from phase4_conditioned_runout import ConditionedRunoutPolicy
from phase4_distillation_data import Targets,prepare_pool,prepare_history,supervised_batch
from phase4_posterior_policy import policy_loss_logged
from phase4_posterior_supervision import history_posterior_loss
from phase4_distillation_readiness import check
from run_phase4_sigma_test import peak_memory_mb
OUT=rt.OUT/'projection_distillation'

def sources():
 names=['phase4_conditioned_runout.py','phase4_distillation_data.py','phase4_projection_distillation_loss.py','preflight_phase4_distillation.py']
 return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}
def actor(device):
 state=torch.load(rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt',weights_only=True,map_location='cpu')
 torch.manual_seed(20261211);a=ConditionedRunoutPolicy(state['width']);a.load_state_dict(state['state_dict'],strict=False)
 return a.to(device)
def gradnorm(a):return sum(float(p.grad.detach().double().square().sum()) for p in a.parameters() if p.grad is not None)**.5

def calibrate(a,pool,targets):
 a.zero_grad();policy=policy_loss_logged(a,pool,np.random.default_rng(7401),'cpu',chunk=32);pn=gradnorm(a)
 a.zero_grad();ids=targets.draw(np.random.default_rng(7402),positive=True);detail=supervised_batch(a,targets,ids,'cpu');dn=gradnorm(a)
 if not np.isfinite(pn+dn) or min(pn,dn)<=0:raise RuntimeError('Cannot calibrate zero/nonfinite initial gradient')
 weight=pn/dn;a.zero_grad()
 result=dict(status='FIXED_BEFORE_TRAINING',global_supervised_weight=weight,initial_policy_gradient_norm=pn,initial_supervised_gradient_norm=dn,weighted_supervised_gradient_norm=weight*dn,ratio_to_policy=1.,target_rows=ids,tie_dependent_weighting=False,coefficients_same_for_all_states=True,calibration_positive_K_only=True,training_sampler_includes_K0=True,initial_supervision=detail,policy=policy)
 rt.dump(OUT/'loss_weight.json',result);return weight

def update(a,pool,targets,ids,device,j,weight):
 tick=time.perf_counter();a.zero_grad();policy=policy_loss_logged(a,pool,np.random.default_rng(7403),device,chunk=32)
 supervised=supervised_batch(a,targets,ids,device,weight=weight)
 groups=draw_history(np.random.default_rng(7404+j),j,True,1);history=[]
 for group in groups:
  prepare_history(group);_,detail=history_posterior_loss(a,group,device,True,32,weight=(1. if j==2 else 2.)/len(groups));history.append(detail)
 if not all(bool(torch.isfinite(p.grad).all()) for p in a.parameters() if p.grad is not None):raise RuntimeError('Nonfinite joint-loss gradient')
 if device=='cuda':torch.cuda.synchronize()
 return dict(products=j,seconds=time.perf_counter()-tick,policy=policy,supervised=supervised,history=history,joint_gradient_norm=gradnorm(a))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['cpu','gpu'],required=True);arg=ap.parse_args()
 check();torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');start=time.perf_counter();base.OUT=OUT
 manifest=dict(status='RUNNING',stage=arg.stage,source=sources(),old_runs_resumed=False,training_started=False)
 rt.dump(OUT/f'{arg.stage}_preflight_manifest.json',manifest)
 targets=Targets();pool=prepare_pool(base.pool(3,32,'cpu'))
 try:
  if arg.stage=='cpu':
   a=actor('cpu');weight=calibrate(a,pool,targets);ids=targets.draw(np.random.default_rng(7405))
   # Actual32 policy worlds/32 states each,32 supervised worlds,full156 histories.
   detail=update(a,pool,targets,ids,'cpu',3,weight)
   result=dict(status='PASS',source=sources(),seconds=time.perf_counter()-start,peak_CPU_MiB=peak_memory_mb(),global_weight=weight,detail=detail,tied_and_untied_weights_identical=True,objective='Existing policy+matched-pair and terminal joint posterior KL plus one globally weighted gauge-fixed G/phi MSE',initial_actor_step=400,fresh_Adam_for_training=True)
  else:
   cpu=json.loads((OUT/'cpu_preflight.json').read_text())
   if cpu['status']!='PASS' or cpu['source']!=sources():raise RuntimeError('Matching full joint-loss CPU preflight required')
   weight=json.loads((OUT/'loss_weight.json').read_text())['global_supervised_weight'];ids=targets.draw(np.random.default_rng(7405));a=actor('cuda');torch.cuda.reset_peak_memory_stats();timings=[]
   for j in (2,3):timings.append(update(a,pool,targets,ids,'cuda',j,weight))
   # Same positive-K target batch, same warm weights: CPU/GPU loss and gradients.
   c=actor('cpu');a=actor('cuda');c.zero_grad();a.zero_grad()
   cc=supervised_batch(c,targets,ids,'cpu');gg=supervised_batch(a,targets,ids,'cuda')
   gc=torch.cat([p.grad.double().flatten() for p in c.parameters() if p.grad is not None]);g=torch.cat([p.grad.cpu().double().flatten() for p in a.parameters() if p.grad is not None])
   loss_error=abs(cc['unweighted_loss']-gg['unweighted_loss']);relative=float((g-gc).norm()/gc.norm())
   if loss_error>1e-5 or relative>1e-4:raise RuntimeError(f'Distillation CPU/GPU precision failed: {loss_error}, {relative}')
   result=dict(status='PASS',source=sources(),global_weight=weight,timings=timings,supervised_loss_absolute_error=loss_error,supervised_gradient_relative_error=relative,peak_GPU_MiB=torch.cuda.max_memory_allocated()/1024**2,peak_GPU_reserved_MiB=torch.cuda.max_memory_reserved()/1024**2,peak_CPU_MiB=peak_memory_mb(),seconds=time.perf_counter()-start,tied_and_untied_weights_identical=True,training_started=False)
  rt.dump(OUT/f'{arg.stage}_preflight.json',result);manifest['status']='COMPLETE';print(json.dumps(result),flush=True)
 except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
 finally:rt.dump(OUT/f'{arg.stage}_preflight_manifest.json',manifest)
if __name__=='__main__':main()
