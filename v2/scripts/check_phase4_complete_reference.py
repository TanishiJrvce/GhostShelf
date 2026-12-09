"""Independent cash and dynamic-policy comparison for full menus on CPU."""
import phase4_runtime as rt
import numpy as np
import torch
from phase4_exact import Item,Scenario
from phase4_complete_reference import solve_reference
from phase4_complete_world import complete_world,prepare_complete
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table

torch.set_num_threads(1)
scenario=Scenario((Item(4,1,(1.,1.1,.9),schedule='incremental'),Item(4,.5,(1.,1.1,.9),schedule='pack',packs=((1.,1.),(2.,1.7)))),1.,.2,
    price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)))
tiers=[dict(model='incremental',base_price=p,breaks=[1.,3.],discounts=[.1*p,.2*p]) for p in scenario.items[0].prices]
packs=[dict(model='pack',packs=[dict(quantity=1,cost=p),dict(quantity=2,cost=1.7*p),dict(quantity=3,cost=2.1*p)]) for p in scenario.items[1].prices]
w,meta=complete_world(scenario,[tiers,packs]);m=prepare_complete(w);target,_=control_target(m);p,_,_=soft_policy_from_table(m,target)
reference=solve_reference(scenario,[tiers,packs]);lookup={tuple(a):i for i,a in enumerate(m['actions'].tolist())}
indices=[lookup[tuple(a)] for a in reference['action_indices']]
cost_error=float(abs(m['cost'][:,:,indices].numpy()-reference['cost'])[reference['valid']].max())
policy_error=float(abs(p[:,:,indices].numpy()-reference['policy']).sum(-1).mean()/2)
if cost_error>1e-5 or policy_error>1e-5:raise RuntimeError('Independent full-menu reference disagrees: cost='+str(cost_error)+', TV='+str(policy_error))
result=dict(status='PASS',max_cost_error=cost_error,mean_policy_tv=policy_error,reference_iterations=reference['iterations'],
    source_breaks=meta['source_breaks'],pack_sizes=meta['pack_sizes'])
rt.dump(rt.OUT/'sequential_actor/independent_complete_reference_cpu.json',result);print(result,flush=True)
