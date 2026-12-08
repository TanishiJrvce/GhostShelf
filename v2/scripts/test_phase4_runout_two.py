import json
import phase4_runtime as rt
import torch
import numpy as np
from phase4_runout_actor import RunoutPolicy
from phase4_runout_two import RunoutTwoPolicy
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_basket import joint_actions


def main():
    torch.set_num_threads(1);torch.manual_seed(550904);records=[]
    for j in (2,3):
        w=value_world([scenarios(4,j,107314+j,small=True)[3]],baseline='exact')
        old=RunoutPolicy(32);actor=RunoutTwoPolicy(32);actor.upgrade(old.state_dict())
        stock=torch.zeros((1,j));price=torch.zeros(1,dtype=torch.long);actions=joint_actions(w)[None]
        d=actor.distribution(w,stock,price);logs=actor.log_prob(d,actions)
        upgrade_error=float(abs(logs.exp()-old.log_prob(old.distribution(w,stock,price),actions).exp()).max().detach())
        if upgrade_error>1e-10:raise RuntimeError('Second-runout upgrade changed initial policy.')
        with torch.no_grad():actor.head[-1].weight.normal_(std=.3)
        d=actor.distribution(w,stock,price);logs=actor.log_prob(d,actions)
        error=float(abs(logs.exp().sum()-1).detach())
        if error>1e-10:raise RuntimeError('Two-runout partition disagrees with enumeration.')
        samples=actor.sample(d,20000)[0];lookup={tuple(a):i for i,a in enumerate(actions[0].tolist())}
        ids=[lookup[tuple(a)] for a in samples.tolist()];frequencies=np.bincount(ids,minlength=actions.shape[1])/len(ids)
        sample_tv=float(abs(frequencies-logs[0].exp().detach().numpy()).sum()/2)
        if sample_tv>.04:raise RuntimeError('Two-runout sampler differs from enumeration.')
        actor.zero_grad();x=torch.full((1,j),.13,requires_grad=True);dd=actor.distribution(w,x,price)
        actor.log_prob(dd,torch.zeros((1,1,j),dtype=torch.long)).sum().backward()
        if not torch.isfinite(x.grad).all() or not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):raise RuntimeError('Two-runout gradients failed.')
        records.append(dict(products=j,upgrade_error=upgrade_error,partition_error=error,sample_tv=sample_tv))
    result=dict(status='PASS',records=records,active_training_model_changed=False)
    rt.dump(rt.OUT/'runout_actor/two_runout_contracts.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
