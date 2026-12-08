import json
import phase4_runtime as rt
import torch
from phase4_runout_actor import RunoutPolicy
from phase4_runout_two import RunoutTwoPolicy
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_basket import joint_actions,take_world

torch.set_num_threads(1);torch.manual_seed(550905);rows=[]
for j in (2,3):
    source=value_world([scenarios(4,j,107314+j,small=True)[3]],baseline='exact')
    w=take_world(source,torch.zeros(8,dtype=torch.long));x=torch.rand(8,j)*w['context'][:,:,5]
    x[-1]=w['context'][-1,:,5];price=torch.arange(8)%3;actions=joint_actions(w)
    first=RunoutPolicy(32);second=RunoutTwoPolicy(32)
    with torch.no_grad():first.head[-1].weight.normal_(std=.3)
    second.upgrade(first.state_dict())
    p=first.log_prob(first.distribution(w,x,price),actions[None].expand(8,-1,-1)).exp()
    q=second.log_prob(second.distribution(w,x,price),actions[None].expand(8,-1,-1)).exp()
    upgrade=float(abs(p-q).max().detach())
    if upgrade>1e-10:raise RuntimeError('Two-runout upgrade differs across stock/price states.')
    second.zero_grad();q.sum().backward()
    gradient=max(float(p.grad.abs().max()) for p in second.parameters() if p.grad is not None)
    if gradient>1e-8:raise RuntimeError('Normalized probabilities have nonzero parameter gradient.')
    with torch.no_grad():second.head[-1].weight.normal_(std=.3)
    q=second.log_prob(second.distribution(w,x,price),actions[None].expand(8,-1,-1)).exp()
    norm=float(abs(q.sum(-1)-1).max().detach())
    if norm>1e-10:raise RuntimeError('Two-runout partition fails at interior/full stock.')
    rows.append(dict(products=j,upgrade_probability_error=upgrade,normalization_error=norm,normalization_parameter_gradient=gradient))
rt.dump(rt.OUT/'runout_actor/two_runout_state_contracts.json',dict(status='PASS',records=rows));print(json.dumps(rows),flush=True)
