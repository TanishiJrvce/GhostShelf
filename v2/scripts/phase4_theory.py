"""Economic simulation checks of the exact reference; no observed data targets."""
from dataclasses import replace
import numpy as np
from phase4_exact import Item,Scenario,solve,simulate


def summary(scenario,seed=61,weeks=2304):
    solved=solve(scenario);history=simulate(solved,weeks=weeks,seed=seed)
    q=history['quantities'][256:];trip=history['trip'][256:]
    return solved,q,trip,history['shortage'][256:]


def check():
    scaling=[];passed=True
    for usage in (.5,1.,2.):
        item=Item(32,usage,(1.,),line_cost=1,holding_rate=.1,shortage_cost=100,quantum=.5)
        s,q,trip,short=summary(Scenario((item,),shared_order_cost=1,sigma=.01))
        mean=float(q[q>0].mean());eoq=float(np.sqrt(2*2*usage/.1))
        valid=abs(mean-eoq)<=1.01 and short.mean()<1e-4
        scaling.append(dict(usage=usage,theory_order=eoq,simulated_order=mean,within_one_orderable_unit=bool(valid)));passed&=valid
    item=Item(128,64,(1.,),line_cost=1,holding_rate=.1,shortage_cost=100,quantum=1)
    _,q,trip,_=summary(Scenario((item,),shared_order_cost=1,sigma=.01))
    weekly=dict(order_days_share=float(trip.mean()),mean_order=float(q[q>0].mean()),usage=64.)
    passed&=weekly['order_days_share']>.99 and abs(weekly['mean_order']-64)<1.01
    item=Item(12,1,(1.,),line_cost=.1,holding_rate=.08,shortage_cost=100,quantum=1)
    _,flat,_,_=summary(Scenario((item,),shared_order_cost=.2,sigma=.01))
    _,tier,_,_=summary(Scenario((replace(item,schedule='all_units',breakpoint=6,discount_fraction=.35),),shared_order_cost=.2,sigma=.01))
    flat_share=float(np.mean(flat[flat>0]==6));tier_share=float(np.mean(tier[tier>0]==6))
    passed&=tier_share>flat_share
    a=Item(6,1,(1.,),line_cost=.2,holding_rate=.1,shortage_cost=100,quantum=1)
    b=replace(a,usage=2)
    _,separate,st,_=summary(Scenario((a,b),shared_order_cost=0,sigma=.02))
    _,joint,jt,_=summary(Scenario((a,b),shared_order_cost=2,sigma=.02))
    separate_share=float(np.mean(np.all(separate[st]>0,axis=1)));joint_share=float(np.mean(np.all(joint[jt]>0,axis=1)))
    passed&=joint_share>separate_share
    return dict(status='PASS' if passed else 'FAILED',scaling=scaling,weekly=weekly,
        tier=dict(flat_break_share=flat_share,discount_break_share=tier_share),
        bundling=dict(no_shared_cost_coorder_share=separate_share,shared_cost_coorder_share=joint_share))
