"""Synthetic shared-trip worlds and independent-product value initialization."""
from dataclasses import replace
import numpy as np
import torch
from phase4_exact import Scenario,item_actions,solve,build_mdp
from phase4_scenarios import sample_single,context,pad_single,KINDS
from phase4_single import SingleValue,tensors,surrogate_policy
import phase4_runtime as runtime


def scenarios(count,products,seed,small=False):
    rng=np.random.default_rng(seed);result=[]
    for i in range(count):
        singles=[sample_single(rng,KINDS[(i+j)%5]) for j in range(products)]
        transition=singles[0].price_transition;sigma=float(rng.uniform(.05,.3));items=[]
        for s in singles:
            item=s.items[0];money=float(rng.uniform(.8,1.2))
            if small:
                cap=int(rng.integers(2,5));usage=float(rng.choice(np.arange(.5,cap/2+.1,.5)))
                item=replace(item,capacity=cap,usage=usage,breakpoint=float(rng.integers(2,cap+1)),order_multiple=min(cap,item.order_multiple))
            item=replace(item,prices=tuple(p*money for p in item.prices),line_cost=item.line_cost*money,
                shortage_cost=item.shortage_cost*money)
            items.append(item)
        result.append(Scenario(tuple(items),shared_order_cost=0. if i%10==0 else float(rng.uniform(0,4)),
            sigma=sigma,price_transition=transition))
    return result


def world(scenarios,device='cpu',baseline='exact'):
    """Baseline solves independent K=0 problems only; joint optima are never labels."""
    b=len(scenarios);j=len(scenarios[0].items);singles=[];money=np.zeros((b,j),np.float32)
    for bi,s in enumerate(scenarios):
        for ji,item in enumerate(s.items):
            p=item.prices[0];money[bi,ji]=p
            normalized=replace(item,prices=tuple(x/p for x in item.prices),line_cost=item.line_cost/p,shortage_cost=item.shortage_cost/p)
            singles.append(Scenario((normalized,),0.,s.sigma/p,s.beta,s.price_transition))
    # These one-dimensional solves are cheap, deterministic economic baselines.
    if baseline=='exact':solutions=[solve(s) for s in singles]
    else:
        solutions=[]
        for s in singles:
            m=build_mdp(s);m['policy']=np.zeros_like(m['cost']);m['value']=np.zeros(m['cost'].shape[:2]);solutions.append(m)
    arrays=pad_single(solutions)
    values=arrays['target_value']
    if baseline=='surrogate':
        saved=torch.load(runtime.OUT/'single_decoder.pt',weights_only=True,map_location=device)
        network=SingleValue(saved['width']).to(device);network.load_state_dict(saved['state_dict'])
        batch=tensors(arrays,device)
        with torch.no_grad():_,_,v=surrogate_policy(network,batch,saved['refinement_steps'])
        values=v.cpu().numpy().astype(np.float32)
    elif baseline!='exact':raise ValueError('Unknown baseline')
    n,a=arrays['quantities'].shape;grid=arrays['stocks'].shape[1]
    result=dict(context=arrays['context'].reshape(b,j,32),quantities=arrays['quantities'].reshape(b,j,a),
        pack_counts=arrays['pack_counts'].reshape(b,j,a,2),action_valid=arrays['action_valid'].reshape(b,j,a),
        base_values=values.reshape(b,j,3,grid),money=money,
        transition=np.array([s.price_transition for s in scenarios],np.float32),
        shared=np.array([s.shared_order_cost for s in scenarios],np.float32),
        sigma=np.array([s.sigma for s in scenarios],np.float32),beta=np.array([s.beta for s in scenarios],np.float32))
    return {k:torch.as_tensor(v,device=device) for k,v in result.items()}


def random_states(w):
    stock=torch.floor(torch.rand_like(w['money'])*(w['context'][:,:,5]*2+1))*.5
    price=torch.randint(0,3,(len(stock),),device=stock.device)
    return stock,price
