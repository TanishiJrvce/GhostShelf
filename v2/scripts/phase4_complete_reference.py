"""Independent NumPy reference for multiple breaks and variable pack listings.

Does not call the tensor menu compiler or its cash functions. Every pack-count
composition is kept distinct. This small-basket oracle is for V1, not training.
"""
from itertools import product
import math
import numpy as np
from phase4_exact import evaluate,logsumexp


def menu_arrays(item,menus):
    if len(menus)!=3:raise ValueError('Three explicit price-state menus required.')
    pack=any(m['model']=='pack' for m in menus)
    if pack:
        if not all(m['model']=='pack' for m in menus):raise ValueError('Supply a common pack listing identity across regimes.')
        sizes=sorted({float(p['quantity']) for m in menus for p in m['packs']})
        labels=[counts for counts in product(*(range(math.floor(item.capacity/q)+1) for q in sizes)) if sum(n*q for n,q in zip(counts,sizes))<=item.capacity+1e-9]
        quantities=np.array([sum(n*q for n,q in zip(v,sizes)) for v in labels])
        cash=[];valid=[]
        for m in menus:
            prices={float(p['quantity']):float(p['cost']) for p in m['packs']}
            cash.append([sum(n*prices.get(q,0.) for n,q in zip(v,sizes)) for v in labels])
            valid.append([all(n==0 or q in prices for n,q in zip(v,sizes)) for v in labels])
    else:
        quantities=np.arange(math.floor(item.capacity/item.order_multiple)+1)*item.order_multiple
        labels=[(float(q),) for q in quantities];cash=[];valid=np.ones((3,len(quantities)),bool)
        for m in menus:
            if m['model'] not in ('flat','all_units','incremental'):raise ValueError('Unresolved or unsupported reference menu.')
            values=[]
            for q in quantities:
                cost=m['base_price']*q
                if m['model']=='all_units':cost-=q*sum(d for b,d in zip(m['breaks'],m['discounts']) if q>=b)
                if m['model']=='incremental':cost-=sum(d*max(q-b,0.) for b,d in zip(m['breaks'],m['discounts']))
                values.append(cost)
            cash.append(values)
    return quantities,np.asarray(cash,float),np.asarray(valid,bool),labels


def build_reference(scenario,menus,workspace_bytes=1_500_000_000):
    items=scenario.items;j=len(items);transition=np.asarray(scenario.price_transition,float)
    if len(menus)!=j:raise ValueError('Every product needs its own posted menus.')
    if transition.shape!=(3,3) or not np.allclose(transition.sum(-1),1) or np.any(transition<0):raise ValueError('Invalid price process.')
    tables=[menu_arrays(it,m) for it,m in zip(items,menus)]
    grids=[np.arange(round(it.capacity/it.quantum)+1)*it.quantum for it in items]
    for it in items:
        if it.usage<=0 or it.capacity<=0 or abs(it.usage/it.quantum-round(it.usage/it.quantum))>1e-8:raise ValueError('Reference usage must lie on its declared physical grid.')
    s=math.prod(map(len,grids));a=math.prod(len(v[0]) for v in tables)
    if 8*((3*s)**2*4+3*s*a*8)>workspace_bytes:raise MemoryError('Full-menu V1 reference exceeds its measured workspace budget.')
    inventory=np.array(list(product(*grids)),float)
    actions=np.array(list(product(*(range(len(v[0])) for v in tables))),int)
    quantities=np.column_stack([v[0][actions[:,k]] for k,v in enumerate(tables)])
    available=inventory[:,None]+quantities[None];feasible=(available<=np.array([it.capacity for it in items])+1e-9).all(-1)
    usage=np.array([it.usage for it in items]);after=np.maximum(available-usage,0);short=np.maximum(usage-available,0)
    after=np.where(feasible[:,:,None],after,0);index=np.zeros((s,a),np.int64);stride=1
    for k in reversed(range(j)):
        coordinate=after[:,:,k]/items[k].quantum
        if np.max(abs(coordinate-np.rint(coordinate)))>1e-8:raise ValueError('A menu quantity is off the physical reference grid.')
        index+=np.rint(coordinate).astype(np.int64)*stride;stride*=len(grids[k])
    purchase=sum(v[1][:,actions[:,k]] for k,v in enumerate(tables));trip=(quantities>0).any(-1)
    cost=np.broadcast_to(purchase[:,None]+scenario.shared_order_cost*trip[None,None],(3,s,a)).copy()
    valid=np.broadcast_to(feasible[None],cost.shape).copy()
    for k,it in enumerate(items):
        cost+=it.line_cost*(quantities[None,None,:,k]>0)+it.holding_rate*np.asarray(it.prices)[:,None,None]*after[None,:,:,k]+it.shortage_cost*short[None,:,:,k]
        valid &= tables[k][2][:,actions[:,k]][:,None]
    if not np.isfinite(cost).all() or not valid.any(-1).all():raise RuntimeError('Invalid full-menu reference cash or support.')
    return dict(scenario=scenario,menus=menus,inventory=inventory,action_indices=actions,quantities=quantities,
        labels=[v[3] for v in tables],feasible=feasible,valid=valid,next_indices=index,next_stock=after,shortage=short,
        purchase=purchase,trip=trip,cost=cost,price_transition=transition)


def improve(m,value):
    centered=value-value[0,0]
    q=m['cost']+m['scenario'].beta*np.einsum('rt,tsa->rsa',m['price_transition'],centered[:,m['next_indices']])
    logits=np.where(m['valid'],-q/m['scenario'].sigma,-np.inf)
    logits-=logits.max(-1,keepdims=True);logs=logits-logsumexp(logits,-1)[:,:,None]
    return np.exp(logs),logs


def solve_reference(scenario,menus):
    m=build_reference(scenario,menus);value=np.zeros(m['cost'].shape[:2])
    for iteration in range(1,101):
        p,logs=improve(m,value);value=evaluate(m,p,logs);updated,newlogs=improve(m,value)
        change=float(abs(updated-p).sum(-1).max()/2)
        if change<=1e-8:
            m.update(policy=updated,logpolicy=newlogs,value=value,iterations=iteration,policy_change_tv=change);return m
    raise RuntimeError('Full-menu reference did not converge.')
