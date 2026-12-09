import phase4_runtime
import numpy as np
import torch
from dataclasses import replace
from calibrate_phase4_downstream import models, policies, scenarios

torch.set_num_threads(1); actor, critic = models('cpu')
j=2; index=3; base=scenarios(9,j,630901+j,small=True)[index+1]
usages=np.arange(.5,base.items[0].capacity/2+.01,.5); costs=np.arange(0,4.01,.5)
grid=[(u,k) for u in usages for k in costs]
u,k=grid[int(np.random.default_rng(730901+j*100+index).integers(len(grid)))]
base=replace(base,items=(replace(base.items[0],usage=float(u)),)+base.items[1:],shared_order_cost=float(k))
flat=replace(base,items=tuple(replace(it,schedule='flat',order_multiple=1.,packs=(),breakpoint=0.,discount_fraction=0.) for it in base.items))
higher=replace(flat,items=tuple(replace(it,usage=min(it.capacity/2,it.usage+.5)) for it in flat.items))
for name,setting in [('base',base),('flat',flat),('higher',higher)]:
    m,p,q=policies(setting,actor,critic,'cpu'); delta=float(abs(q.sum(-1)-1).max())
    occupancy=np.zeros(q.shape[:2]); occupancy[0,0]=1
    for t in range(156):
        flow=occupancy[:,:,None]*q
        local=np.stack([np.bincount(m['next_indices'].reshape(-1),weights=f.reshape(-1),minlength=q.shape[1]) for f in flow])
        occupancy=m['price_transition'].T@local
    print(dict(setting=name,max_row_mass_error=delta,final_mass_drift=float(occupancy.sum()-1),transition_error=float(abs(m['price_transition'].sum(-1)-1).max())),flush=True)
