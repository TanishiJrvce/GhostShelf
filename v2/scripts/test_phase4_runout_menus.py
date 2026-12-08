import json
import phase4_runtime as rt
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_runout_menus import replace_menus,prepare_complete
from phase4_runout_actor import RunoutPolicy
from phase4_basket import joint_actions
from phase4_train_joint_value import control_target


def main():
    torch.set_num_threads(1);torch.manual_seed(450902)
    base=value_world([scenarios(2,2,450902,small=True)[1]],baseline='exact')
    # Explicit capacity 4 supports all three pack sizes and both tier breaks.
    from dataclasses import replace
    s=scenarios(2,2,450902,small=True)[1]
    s=replace(s,items=tuple(replace(it,capacity=4,usage=1.) for it in s.items))
    base=value_world([s],baseline='exact')
    menus=[]
    for kind in ('pack','incremental'):
        menus.append([dict(model='pack',packs=[dict(quantity=1,cost=p),dict(quantity=2,cost=1.7*p),dict(quantity=3,cost=2.1*p)])
            if kind=='pack' else dict(model='incremental',base_price=p,breaks=[1.,3.],discounts=[.1*p,.2*p]) for p in (1.,1.1,.9)])
    w,compiled=replace_menus(base,menus);m=prepare_complete(w);target,n=control_target(m)
    actor=RunoutPolicy(32)
    with torch.no_grad():actor.head[-1].weight.normal_(std=.3)
    stock=torch.zeros((1,2));price=torch.zeros(1,dtype=torch.long);d=actor.distribution(w,stock,price)
    actions=joint_actions(w);logs=actor.log_prob(d,actions[None]);total=float(logs.exp().sum().detach())
    if abs(total-1)>1e-10:raise RuntimeError('Complete-menu probabilities do not sum to one.')
    seen={};checked=0
    for i,act in enumerate(actions):
        q=tuple(float(w['quantities'][0,k,act[k]]) for k in range(2))
        if not torch.isfinite(logs[0,i]):continue
        cost=sum(d['local']['cost'][0,k,act[k]] for k in range(2))
        if q in seen:
            other,previous=seen[q]
            error=w['sigma'][0]*(logs[0,i]-logs[0,other])+cost-previous
            if abs(float(error.detach()))>1e-10:raise RuntimeError('Equivalent pack cash odds failed.')
            checked+=1
        else:seen[q]=(i,cost)
    if checked==0:raise RuntimeError('Pack-identity test did not exercise duplicate quantities.')
    zero=actor.distribution({**w,'shared':torch.zeros_like(w['shared'])},stock,price)
    expected=torch.stack([sum(zero['logw'][:,k,a[k]] for k in range(2)) for a in actions],-1)
    if float(abs(actor.log_prob(zero,actions[None]).exp()-expected.exp()).max().detach())>1e-8:raise RuntimeError('Full-menu zero-K limit failed.')
    full=actor.distribution(w,w['context'][:,:,5],price)
    skip=actor.log_prob(full,torch.zeros((1,1,2),dtype=torch.long)).sum();skip.backward()
    if not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):raise RuntimeError('Full-storage menu gradient failed.')
    result=dict(status='PASS',pack_sizes=compiled[0]['pack_sizes'],tier_breaks=compiled[1]['source_breaks'],
        checked_equal_quantity_pairs=checked,probability_sum=total,planner_iterations=n,joint_actions=len(actions),all_menu_choices_retained=True)
    rt.dump(rt.OUT/'runout_actor/complete_menu_contracts.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
