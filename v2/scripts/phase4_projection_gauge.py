"""Unique additive-potential gauge on complete feasible product support.

Energy potentials are in sigma units (negative IPF logit potentials).
Centre each product phi uniformly over its distinct feasible covers at each
minimum; absorb those constants into G. Then set G at largest feasible minimum
to zero. Only a global energy constant changes, so basket probabilities do not.
"""
import numpy as np
from phase4_free_history_projection import logsum
def canonical(result,base_logs):
 features=result['features'];g=-features[0]['potential'].copy();phi=[-f['potential'].copy() for f in features[1:]]
 minima=features[0]['values'][:,0]
 for f,values in zip(features[1:],phi):
  for minimum in np.unique(f['values'][:,0]):
   ids=f['values'][:,0]==minimum;mean=float(values[ids].mean());values[ids]-=mean
   slot=np.flatnonzero(minima==minimum)
   if len(slot)!=1:raise ValueError('Distillation gauge is for G(m1), not G(m1,m2)')
   g[slot[0]]+=mean
 g-=g[np.argmax(minima)]
 correction=g[features[0]['inverse']]+sum(v[f['inverse']] for v,f in zip(phi,features[1:]))
 logs=base_logs-correction;logs-=logsum(logs)
 error=float(abs(logs-result['logs']).max())
 if error>1e-8:raise RuntimeError('Gauge changed induced policy')
 return dict(G=g,phi=phi,max_log_probability_change=error,convention='G(largest feasible minimum)=0; phi_j centred uniformly over distinct feasible own covers at each minimum, separately for every state and candidate')

def quality(result):
 # Target-quality filters, not scientific recovery gates. Include the log
 # residual because rare action odds can matter to history likelihoods.
 return result['marginal_residual']<=1e-8 and result['log_marginal_residual']<=1e-5
