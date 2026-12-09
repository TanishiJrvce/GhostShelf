import sys,json
from pathlib import Path
sys.path.insert(0,'v2/scripts')
import phase4_runtime as rt
import torch,numpy as np
from phase4_stream_pool import paths_for
from build_phase4_full_history_cache import cache_path
from derive_phase4_acceptance import posterior
torch.set_num_threads(1);rows=[]
for j in (2,3):
 for index,source in enumerate(paths_for(j)[:8]):
  p,_=cache_path(source);g=torch.load(p,weights_only=True,map_location='cpu');w,values,means,sd=posterior(g)
  covered=[];actual=[]
  for dim in (0,1):
   support=np.unique(values[:,dim]);mass=np.stack([w[:,values[:,dim]==v].sum(-1) for v in support],-1);cdf=mass.cumsum(-1);cdf[:,-1]=1
   lo=(cdf<.05).sum(-1);hi=(cdf<.95).sum(-1)
   covered.append(((support[lo]<=g['truth'][dim])&(g['truth'][dim]<=support[hi])).mean())
   actual.append(np.array([mass[h,lo[h]:hi[h]+1].sum() for h in range(len(w))]).mean())
  rows.append(dict(products=j,index=index,seed=g['seed'],histories=g['histories'],SD=sd.tolist(),rmsSD=np.sqrt((sd**2).mean(0)).tolist(),coverage=covered,actual_mass=actual,point_consumption_histories=int((sd[:,0]==0).sum())))
result=dict(rows=rows,by_products={})
for j in (2,3):
 r=[x for x in rows if x['products']==j];sd=np.concatenate([x['SD'] for x in r]);c=np.array([x['coverage'] for x in r]);se=c.std(0,ddof=1)/len(r)**.5
 result['by_products'][str(j)]=dict(worlds=len(r),histories=len(sd),rmsSD=np.sqrt((sd*sd).mean(0)).tolist(),medianSD=np.median(sd,axis=0).tolist(),minSD=sd.min(0).tolist(),maxSD=sd.max(0).tolist(),coverage=c.mean(0).tolist(),clusterMCSE=se.tolist(),point_consumption_fraction=sum(x['point_consumption_histories'] for x in r)/len(sd),actual_posterior_interval_mass=np.mean([x['actual_mass'] for x in r],0).tolist())
rt.dump(rt.OUT/'acceptance_derivation/exact_uncertainty.json',result);print(json.dumps(result['by_products']))
