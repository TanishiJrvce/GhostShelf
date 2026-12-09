"""Representative full-menu CPU decoder check, including economic gradients."""
import json,time
import phase4_runtime as rt
import torch
from phase4_exact import Item,Scenario
from phase4_complete_world import complete_world,prepare_complete
from phase4_sequential_actor import SequentialTripPolicy
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_basket import take_world
from run_phase4_sigma_test import peak_memory_mb


def main():
    torch.set_num_threads(1);start=time.perf_counter()
    scenario=Scenario((Item(4,1,(1.,1.,1.),schedule='incremental'),Item(4,1,(1.,1.,1.),schedule='pack',packs=((1.,1.),(2.,1.7)))),1.,.2,
        price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)))
    tiers=dict(model='incremental',base_price=1.,breaks=[1.,3.],discounts=[.1,.2])
    packs=dict(model='pack',packs=[dict(quantity=1,cost=1),dict(quantity=2,cost=1.7),dict(quantity=3,cost=2.1)])
    w,meta=complete_world(scenario,[[tiers]*3,[packs]*3]);m=prepare_complete(w)
    if abs(float(w['context'][0,0,8])-1.)>1e-7 or abs(float(w['context'][0,0,9])-.1)>1e-7:
        raise RuntimeError('Compact tier descriptors contradict the actual full menu.')
    value,_=control_target(m);teacher,_,_=soft_policy_from_table(m,value)
    actor=SequentialTripPolicy();ids=torch.tensor([0,4,9,12]);part=take_world(m['expanded'],ids)
    d=actor.distribution(part,m['stocks'][ids],m['prices'][ids]);actions=m['actions'][None].expand(len(ids),-1,-1)
    logs=actor.log_prob(d,actions)
    torch.testing.assert_close(logs.exp().sum(-1),torch.ones(len(ids),dtype=torch.float64),atol=1e-8,rtol=0)
    target=teacher.reshape(-1,m['a'])[ids];loss=-(target*torch.where(torch.isfinite(logs),logs,0)).sum(-1).mean();loss.backward()
    if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Full menu gradient failed.')
    if len(meta['pack_sizes'][1])!=3 or meta['source_breaks'][0][0]!=[1.,3.]:raise RuntimeError('Menu information was truncated.')
    # Different physical pack decompositions with the same quantity retain exact cash odds.
    q=w['quantities'][0,1];checks=0;maximum=0.
    for a in range(len(q)):
        for b in range(a+1,len(q)):
            if q[a]!=q[b] or not bool(w['action_valid'][0,1,a]&w['action_valid'][0,1,b]):continue
            lookup={tuple(v):i for i,v in enumerate(m['actions'].tolist())};x=lookup[(0,a)];y=lookup[(0,b)]
            valid=torch.isfinite(logs[:,x])&torch.isfinite(logs[:,y])
            expected=-(d['local']['cost'][:,1,a]-d['local']['cost'][:,1,b])/w['sigma'][0]
            if valid.any():maximum=max(maximum,float((logs[valid,x]-logs[valid,y]-expected[valid]).abs().max().detach()));checks+=int(valid.sum())
    if checks==0 or maximum>1e-7:raise RuntimeError('Three-pack cash-odds contract failed.')
    result=dict(status='PASS',tiers=meta['source_breaks'][0],pack_sizes=meta['pack_sizes'][1],pack_checks=checks,max_pack_log_odds_error=maximum,
        finite_gradient=True,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
    rt.dump(rt.OUT/'sequential_actor/complete_menu_cpu.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
