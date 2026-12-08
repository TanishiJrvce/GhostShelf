"""CPU check of the independent baseline at small-capacity phase boundaries."""
from dataclasses import replace
import phase4_runtime as runtime
import torch
from phase4_worlds import scenarios,world
from phase4_joint import prepare
from phase4_joint_value import baseline_at,soft_policy_from_table
from phase4_exact import solve

torch.set_num_threads(1);records=[]
for fixture in range(4):
    products=2 if fixture<2 else 3;s=scenarios(2,products,77531+fixture,small=True)[1]
    s=replace(s,items=tuple(replace(i,capacity=2,usage=min(i.usage,1),breakpoint=2,order_multiple=min(i.order_multiple,2)) for i in s.items))
    zero=replace(s,shared_order_cost=0);exact=solve(zero);scores={}
    for mode in ('surrogate','exact'):
        w=world([zero],baseline=mode);m=prepare(w)
        with torch.no_grad():
            bias,_=baseline_at(m['expanded'],m['stocks'],m['prices']);value=(bias*m['expanded']['money']).sum(-1).reshape(3,m['s'])
            p,_,_=soft_policy_from_table(m,value)
        lookup={tuple(a):i for i,a in enumerate(m['actions'].tolist())};ix=[lookup[tuple(a)] for a in exact['action_indices']]
        tv=(p[:,:,ix]-torch.tensor(exact['policy'])).abs().sum(-1).mean()/2
        scores[mode]=dict(tv=float(tv),value_min=float(w['base_values'].min()),value_max=float(w['base_values'].max()))
    records.append(dict(fixture=fixture,shared_cost=s.shared_order_cost,sigma=s.sigma,scores=scores));print(records[-1],flush=True)
runtime.dump(runtime.OUT/'joint_value/baseline_probe.json',dict(status='PASS',records=records))
