"""CPU physical contracts and exact finite-menu probability checks."""
import time
import json
import itertools
from dataclasses import replace
import phase4_runtime as rt
import numpy as np
import torch
from phase4_runout_actor import RunoutPolicy
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_basket import joint_actions, take_world
from run_phase4_sigma_test import peak_memory_mb


def main():
    torch.set_num_threads(1);torch.manual_seed(450901);started=time.perf_counter();rows=[]
    actor=RunoutPolicy(32)
    # Nonzero head exercises normalization with learned coupling, not just G=0.
    with torch.no_grad():actor.head[-1].weight.normal_(std=.3)
    for j in (2,3):
        for index in (1,3):
            s=scenarios(5,j,107314+j,small=True)[index]
            w=value_world([s],baseline='exact');stock=torch.zeros((1,j));price=torch.zeros(1,dtype=torch.long)
            d=actor.distribution(w,stock,price);actions=joint_actions(w)
            logs=actor.log_prob(d,actions[None]);p=logs.exp()
            raw=[]
            for action in actions:
                h=torch.stack([d['cover'][:,k,action[k]] for k in range(j)],-1).min(-1).values
                raw.append(sum(d['logw'][:,k,action[k]] for k in range(j))-d['k']*action.gt(0).any()-actor.coupling(d['features'],h,d['gate']))
            brute=torch.logsumexp(torch.stack(raw,-1),-1)
            error=float(abs(brute-d['logz']).max().detach())
            if error>1e-10:raise RuntimeError('Partition differs from enumeration: '+str(error))
            zero=actor.distribution({**w,'shared':torch.zeros_like(w['shared'])},stock,price)
            zp=actor.log_prob(zero,actions[None]).exp()
            independent=torch.stack([sum(zero['logw'][:,k,a[k]] for k in range(j)) for a in actions],-1).exp()
            zero_error=float(abs(zp-independent).max().detach())
            if zero_error>1e-8:raise RuntimeError('Zero K is not independent.')
            scaled=actor.distribution({**w,'money':w['money']*3,'shared':w['shared']*3,'sigma':w['sigma']*3},stock,price)
            money_error=float(abs(actor.log_prob(scaled,actions[None]).exp()-p).max().detach())
            if money_error>1e-6:raise RuntimeError('Money homogeneity failed.')
            samples=actor.sample(d,20000)[0]
            lookup={tuple(a):i for i,a in enumerate(actions.tolist())}
            ids=np.array([lookup[tuple(a)] for a in samples.tolist()]);freq=np.bincount(ids,minlength=len(actions))/len(ids)
            sample_tv=float(abs(freq-p[0].detach().numpy()).sum()/2)
            if sample_tv>.04:raise RuntimeError('Sampler disagrees with enumerated distribution.')
            w={**w,'shared':w['shared'].clone().requires_grad_()};x=torch.full((1,j),.13,requires_grad=True)
            dist=actor.distribution(w,x,price);loss=actor.log_prob(dist,torch.zeros((1,1,j),dtype=torch.long)).sum()
            loss.backward()
            if not torch.isfinite(x.grad).all() or not torch.isfinite(w['shared'].grad).all():raise RuntimeError('Nonfinite input gradients.')
            if not all(torch.isfinite(v.grad).all() for v in actor.parameters() if v.grad is not None):raise RuntimeError('Nonfinite parameter gradients.')
            # Check consumption sensitivity of the coupling itself against finite differences.
            h=torch.tensor([[.713]],dtype=torch.float64,requires_grad=True);g=actor.coupling(dist['features'].detach(),h,dist['gate'].detach()).sum()
            derivative=torch.autograd.grad(g,h)[0]
            eps=.001
            fd=(actor.coupling(dist['features'].detach(),h.detach()+eps,dist['gate'].detach())-actor.coupling(dist['features'].detach(),h.detach()-eps,dist['gate'].detach()))/(2*eps)
            if float(abs(derivative-fd).max())>.002:raise RuntimeError('Continuous runout gradient differs from finite difference.')
            rows.append(dict(products=j,index=index,partition_error=error,zero_k_error=zero_error,money_error=money_error,sample_tv=sample_tv))
    report=dict(status='PASS',records=rows,seconds=time.perf_counter()-started,peak_cpu_mb=peak_memory_mb())
    rt.dump(rt.OUT/'runout_actor/cpu_contracts.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
