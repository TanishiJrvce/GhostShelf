"""Durable per-world evaluation cache; training math and RNG are untouched.

Only callbacks used by selection/probe evaluation are wrapped. A restart
recomputes an incomplete world, never a completed matching world. Identities
include actor weights, evaluator source, data source, horizon/cohort and inputs.
"""
import functools,hashlib,inspect,json
from pathlib import Path
import torch
import phase4_runtime as rt
from phase4_io import save_torch

def digest(actor):
 h=hashlib.sha256()
 for name,value in sorted(actor.state_dict().items()):
  x=value.detach().cpu().contiguous()
  h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
 return h.hexdigest()

def cpu(value):
 if isinstance(value,torch.Tensor):return value.detach().cpu()
 if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
 if isinstance(value,tuple):return tuple(cpu(v) for v in value)
 if isinstance(value,list):return [cpu(v) for v in value]
 return value

def wrap(callback,out,data_sources=lambda:{}):
 @functools.wraps(callback)
 def saved(actor,group,*args,**kwargs):
  frame=inspect.currentframe().f_back
  if frame.f_code.co_name not in ('evaluate','selection'):return callback(actor,group,*args,**kwargs)
  step=frame.f_locals['step'];mode=frame.f_locals.get('mode','selection');kind=frame.f_code.co_name
  source=hashlib.sha256(Path(inspect.getsourcefile(callback)).read_bytes()).hexdigest()
  identity=dict(step=step,kind=kind,cohort=mode,seed=group['seed'],histories=group['histories'],products=group['products'],coordinates=group.get('coordinates'),actor_sha256=digest(actor),evaluator_sha256=source,data_sources=data_sources(),device=str(args[0]) if args else str(kwargs.get('device')),chunk=kwargs.get('chunk',32))
  key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
  folder=Path(out())/'evaluation_worlds'/f'step_{step:06d}'/kind
  target=folder/f'{group["seed"]}_{mode}_{key[:16]}.pt'
  if target.exists():
   record=torch.load(target,weights_only=True,map_location='cpu')
   if record['identity']!=identity:raise RuntimeError('Evaluation cache identity mismatch')
   return record['result']
  result=callback(actor,group,*args,**kwargs)
  save_torch(target,dict(identity=identity,result=cpu(result)))
  # This human-readable row is committed only after the full result is durable.
  if callback.__name__=='history_loss':
   from phase4_runout_supervision import inference_metrics
   detail=dict(history_diagnostics=result[0],recovery=inference_metrics(result[1],result[2],group))
  else:detail=result[1]
  rt.dump(target.with_suffix('.json'),dict(identity=identity,result_file=str(target),metrics=detail,status='COMPLETE'))
  return result
 return saved

def install():
 import train_phase4_extended_runout as base
 import phase4_posterior_probes as original
 import phase4_posterior_probes_second as second
 base.history_loss=wrap(base.history_loss,lambda:base.OUT,base.data_hashes)
 original.history_posterior_loss=wrap(original.history_posterior_loss,lambda:original.OUT,base.data_hashes)
 second.history_posterior_loss=wrap(second.history_posterior_loss,lambda:second.OUT,base.data_hashes)
 original_step=torch.optim.Adam.step
 @functools.wraps(original_step)
 def durable_step(optimizer,*args,**kwargs):
  result=original_step(optimizer,*args,**kwargs)
  frame=inspect.currentframe().f_back
  # PyTorch inserts a profiler wrapper around Adam.step on construction.
  # Find the trainer frame through that wrapper rather than assuming a direct caller.
  while frame is not None and not (frame.f_code.co_name=='main' and 'current' in frame.f_locals):frame=frame.f_back
  if frame is not None and all(k in frame.f_locals for k in ('current','actor','rng','config','best','exposures')) and 'save' in frame.f_globals:
   values=frame.f_locals
   frame.f_globals['save'](values['actor'],optimizer,values['rng'],values['current'],values['config'],values['best'],values['exposures'])
  return result
 torch.optim.Adam.step=durable_step
 rt.dump(second.OUT/'evaluation_journal_manifest.json',dict(status='ENABLED',implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),world_results='atomic fsync tensor result plus JSON metrics, resume by full identity',optimizer_checkpoints='after every completed Adam update',training_math_changed=False))
