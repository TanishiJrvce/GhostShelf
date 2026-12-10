"""CPU rank/multiplicity/history-likelihood check against labelled joint DP."""
import itertools,json,numpy as np
from phase4_exact import solve as joint
from phase4_symmetric_exact import solve
from phase4_symmetric_histories import action_index,simulate,exact_likelihood
from validate_phase4_symmetric_exact import scenario
import phase4_runtime as rt
rows=[]
for j in (2,3):
 s=scenario(j,2,'all_units');m=solve(s,store_keys=False);ref=joint(s,tolerance=1e-11);error=0.
 for state,stock in enumerate(ref['inventory']):
  for a,actions in enumerate(ref['action_indices']):
   _,edge=action_index(m,stock,actions)
   if ref['feasible'][state,a]:
    p=m['mass'][:,edge]*np.exp(-m['logmult'][edge]);error=max(error,float(abs(p-ref['policy'][:,state,a]).max()))
   else:assert edge is None
 data=simulate(m,2,12,873+j);direct=np.zeros(2)
 for h in range(2):
  for t in range(12):
   state=np.flatnonzero((ref['inventory']==data['stocks'][h,t]).all(1))[0]
   action=np.flatnonzero((ref['action_indices']==data['actions'][h,t]).all(1))[0]
   direct[h]+=ref['logpolicy'][data['prices'][h,t],state,action]
 difference=float(abs(direct-exact_likelihood(m,data)).max())
 assert error<1e-8 and difference<1e-8
 rows.append(dict(J=j,max_label_probability_error=error,max_history_loglik_error=difference))
rt.dump(rt.OUT/'symmetric_known_stock/cpu_check.json',dict(status='PASS',rows=rows,known_initial_stock=True))
print(json.dumps(rows))
