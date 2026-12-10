"""Accepted supervision only; never supplies policy or history eligibility.

Draw one accepted state per training world, independent of tie status.
Every sampled state gets the same coefficient1/N. One global lambda is
applied to the batch. Tie status is computed AFTER sampling for reporting.
"""
import io,json,sqlite3
from functools import lru_cache
import numpy as np
import torch
import phase4_runtime as rt
from phase4_conditioned_runout import single_conditions
from phase4_projection_distillation_loss import loss
OUT=rt.OUT/'projection_distillation'

class Targets:
 def __init__(self):
  self.db=sqlite3.connect('file:'+str(OUT/'targets.sqlite')+'?mode=ro',uri=True)
  self.indices={};self.positive={}
  for rowid,seed,candidate in self.db.execute('SELECT rowid,seed,candidate FROM targets WHERE accepted=1'):
   self.indices.setdefault(seed,[]).append(rowid)
   if candidate%9:self.positive.setdefault(seed,[]).append(rowid)
  expected={r['seed'] for r in json.loads((OUT/'target_worlds.json').read_text())['worlds']}
  if set(self.indices)!=expected or set(self.positive)!=expected:raise RuntimeError('Missing accepted supervision in a training world')
  self.seeds=sorted(expected)
 def draw(self,rng,positive=False):
  table=self.positive if positive else self.indices
  return [int(rng.choice(table[seed])) for seed in self.seeds]
 def get(self,rowid):
  seed,candidate,price,accepted,payload=self.db.execute('SELECT seed,candidate,price,accepted,payload FROM targets WHERE rowid=?',(int(rowid),)).fetchone()
  if not accepted:raise RuntimeError('Rejected fit is in supervision sampler')
  with np.load(io.BytesIO(payload),allow_pickle=False) as a:target={k:a[k] for k in a.files}
  w=load_world(seed,candidate);cover=target['stock']/w['context'][0,:,4].numpy();tied=int(np.sum(np.isclose(cover,cover.min(),atol=1e-10,rtol=0)))>=2
  return w,target,price,dict(seed=seed,candidate=candidate,rowid=int(rowid),tied=tied,coefficient=1/len(self.seeds))

@lru_cache(maxsize=128)
def load_world(seed,candidate):
 w=torch.load(OUT/f'candidates/{seed}_{candidate}.pt',weights_only=True,map_location='cpu')['world']
 single_conditions(w);return w

def prepare_pool(pool):
 for pairs in pool.values():
  for pair in pairs:
   for record in pair['records']:single_conditions(record['world'])
 return pool

def prepare_history(group):
 for record in group['records']:single_conditions(record['world'])
 return group

def supervised_batch(actor,targets,ids,device,backward=True,weight=1.):
 rows=[];total=0.
 for rowid in ids:
  w,target,price,meta=targets.get(rowid)
  w={k:v.to(device) for k,v in w.items()}
  stock=torch.tensor(target['stock'][None],device=device,dtype=torch.float32)
  value,detail=loss(actor,w,stock,torch.tensor([price],device=device),target)
  # The tie flag is not consulted by any loss coefficient or eligibility rule.
  if backward:(weight*value/len(ids)).backward()
  total+=float(value.detach())/len(ids);rows.append(dict(meta,coefficient=1/len(ids),**detail))
 strata={}
 for name,flag in [('tied',True),('untied',False)]:
  selected=[r for r in rows if r['tied']==flag]
  strata[name]=dict(states=len(selected),G_RMSE_sigma=float(np.sqrt(np.mean([r['G_MSE'] for r in selected]))) if selected else None,phi_RMSE_sigma=float(np.sqrt(np.mean([r['phi_MSE'] for r in selected]))) if selected else None)
 if len({r['coefficient'] for r in rows})!=1:raise RuntimeError('Nonuniform supervised state coefficients')
 return dict(unweighted_loss=total,global_weight=weight,state_coefficient=1/len(ids),tie_dependent_weighting=False,strata=strata,rows=rows)
