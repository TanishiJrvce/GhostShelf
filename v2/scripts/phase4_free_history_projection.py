"""State-specific oracle G+phi IPF, retaining log probabilities and potentials.

For second-runout G(m1,m2), phi still depends on (h_j,m1), never on m2.
Thus the extra conditioning cannot silently enlarge the phi family.
"""
import numpy as np
def logsum(x):return np.logaddexp.reduce(x)
def marginal(logs,inverse,count):
 out=np.full(count,-np.inf);np.logaddexp.at(out,inverse,logs);return out
def fit(target_logs,base_logs,cover,second=False,zero_K=False,max_cycles=1000):
 target_logs=target_logs-logsum(target_logs);base_logs=base_logs-logsum(base_logs)
 ordered=np.sort(cover,axis=1);minimum=ordered[:,0]
 statistics=[ordered[:,:2] if second else minimum[:,None]]
 statistics += [np.column_stack((minimum,cover[:,j])) for j in range(cover.shape[1])]
 features=[]
 for statistic in statistics:
  values,inverse=np.unique(statistic,axis=0,return_inverse=True)
  features.append(dict(values=values,inverse=inverse,goal=marginal(target_logs,inverse,len(values)),potential=np.zeros(len(values))))
 logs=base_logs.copy();cycles=0
 if not zero_K:
  for cycles in range(1,max_cycles+1):
   for f in features:
    delta=f['goal']-marginal(logs,f['inverse'],len(f['goal']))
    f['potential']+=delta;logs+=delta[f['inverse']];logs-=logsum(logs)
   log_residual=max(float(abs(marginal(logs,f['inverse'],len(f['goal']))-f['goal']).max()) for f in features)
   residual=max(float(abs(np.exp(marginal(logs,f['inverse'],len(f['goal'])))-np.exp(f['goal'])).max()) for f in features)
   if residual<1e-10 and log_residual<1e-7:break
 else:
  residual=max(float(abs(np.exp(marginal(logs,f['inverse'],len(f['goal'])))-np.exp(f['goal'])).max()) for f in features)
  log_residual=max(float(abs(marginal(logs,f['inverse'],len(f['goal']))-f['goal']).max()) for f in features)
 # Prove that the returned probabilities are exactly induced by the saved
 # free potentials, rather than simply copying the exact target probability.
 reconstructed=base_logs+sum(f['potential'][f['inverse']] for f in features);reconstructed-=logsum(reconstructed)
 if abs(reconstructed-logs).max()>1e-8:raise RuntimeError('Saved G/phi do not reproduce projected decoder logits')
 tv=float(abs(np.exp(logs)-np.exp(target_logs)).sum()/2)
 return dict(logs=logs,features=features,TV=tv,cycles=cycles,marginal_residual=residual,log_marginal_residual=log_residual,converged=(residual<1e-10 and log_residual<1e-7),zero_K=zero_K)
