"""Exact entropy-regularized inventory control on a declared finite stock grid.

Purchases arrive before this week's usage. Unavailable usage incurs a shortage
cost; realized consumption is availability-limited, so physical stock is conserved.
The reference uses only synthetic scenario objects, never transaction histories.
"""
from dataclasses import dataclass,asdict
from itertools import product
import math
import numpy as np


@dataclass(frozen=True)
class Item:
    capacity: float
    usage: float
    prices: tuple
    line_cost: float=0.
    holding_rate: float=.05
    shortage_cost: float=20.
    quantum: float=.5
    schedule: str='flat'
    breakpoint: float=0.
    discount_fraction: float=0.
    order_multiple: float=1.
    packs: tuple=()  # (physical contents, listing cost / current base unit price)


@dataclass(frozen=True)
class Scenario:
    items: tuple
    shared_order_cost: float=1.
    sigma: float=.1
    beta: float=.999
    price_transition: tuple=((1.,),)


def logsumexp(x,axis=-1):
    maximum=np.max(x,axis=axis,keepdims=True)
    result=maximum+np.log(np.sum(np.exp(x-maximum),axis=axis,keepdims=True))
    return np.squeeze(result,axis=axis)


def item_actions(item):
    if item.schedule=='pack':
        if not item.packs:raise ValueError('A pack menu needs explicit listing choices.')
        contents=[p[0] for p in item.packs]
        labels=[counts for counts in product(*(range(int(item.capacity/u)+1) for u in contents))
            if sum(n*u for n,u in zip(counts,contents))<=item.capacity+1e-9]
        quantities=np.array([sum(n*u for n,u in zip(counts,contents)) for counts in labels],float)
        costs=np.array([[price*sum(n*p[1] for n,p in zip(counts,item.packs)) for counts in labels] for price in item.prices])
        return quantities,costs,labels
    if item.order_multiple<=0:raise ValueError('Order multiple must be positive.')
    quantities=np.arange(int(item.capacity/item.order_multiple)+1,dtype=float)*item.order_multiple
    base=quantities.copy()
    if item.schedule=='all_units':base*=np.where(quantities>=item.breakpoint,1-item.discount_fraction,1)
    elif item.schedule=='incremental':base-=item.discount_fraction*np.maximum(quantities-item.breakpoint,0)
    elif item.schedule not in ('flat','case'):raise ValueError('Unknown schedule: '+item.schedule)
    return quantities,np.asarray(item.prices)[:,None]*base[None,:],[(float(q),) for q in quantities]


def build_mdp(scenario,workspace_bytes=1_500_000_000):
    if not scenario.items or scenario.sigma<=0 or not 0<scenario.beta<1:raise ValueError('Invalid items, sigma or discount factor.')
    transition=np.asarray(scenario.price_transition,float);r=len(transition)
    if transition.shape!=(r,r) or np.any(transition<0) or not np.allclose(transition.sum(axis=1),1):raise ValueError('Invalid price-state transition.')
    grids=[];menus=[]
    for item in scenario.items:
        if item.capacity<=0 or item.usage<=0 or item.quantum<=0 or len(item.prices)!=r:raise ValueError('Invalid inventory/price dimensions.')
        if any(p<=0 for p in item.prices) or item.line_cost<0 or item.holding_rate<0 or item.shortage_cost<0:raise ValueError('Invalid economic costs.')
        if not 0<=item.discount_fraction<1:raise ValueError('Discount fraction must be in [0,1).')
        for amount in (item.capacity,item.usage):
            if abs(amount/item.quantum-round(amount/item.quantum))>1e-8:raise ValueError('Reference usage and capacity must lie on the declared stock grid.')
        grid=np.arange(round(item.capacity/item.quantum)+1)*item.quantum;grids.append(grid)
        menu=item_actions(item)
        if np.any(np.abs(menu[0]/item.quantum-np.round(menu[0]/item.quantum))>1e-8):raise ValueError('Order quantities must lie on the stock grid.')
        menus.append(menu)
    sizes=[len(g) for g in grids];states=math.prod(sizes);actions=math.prod(len(m[0]) for m in menus)
    # Dense reference evaluation is used only where it fits; this is a memory
    # budget, not a restriction on the buyer's feasible economic actions.
    estimated=8*((r*states)**2*4+r*states*actions*5)
    if estimated>workspace_bytes:raise MemoryError(f'Exact reference needs approximately {estimated/1024**2:.0f} MB; use the learned basket policy for this size.')
    inventory=np.array(list(product(*grids)),float)
    action_indices=np.array(list(product(*(range(len(m[0])) for m in menus))),int)
    quantities=np.column_stack([menus[j][0][action_indices[:,j]] for j in range(len(menus))])
    available=inventory[:,None,:]+quantities[None,:,:]
    feasible=np.all(available<=np.array([i.capacity for i in scenario.items])+1e-9,axis=2)
    usage=np.array([i.usage for i in scenario.items])
    shortage=np.maximum(usage-available,0);next_stock=np.maximum(available-usage,0)
    # Dummy next states for masked actions prevent invalid array indices or 0*inf.
    next_stock=np.where(feasible[:,:,None],next_stock,0)
    next_indices=np.zeros((states,actions),dtype=np.int64)
    stride=1
    for j in reversed(range(len(menus))):
        next_indices+=np.rint(next_stock[:,:,j]/scenario.items[j].quantum).astype(np.int64)*stride;stride*=sizes[j]
    purchase=np.zeros((r,actions));line=np.zeros(actions)
    for j,item in enumerate(scenario.items):
        purchase+=menus[j][1][:,action_indices[:,j]]
        line+=item.line_cost*(quantities[:,j]>0)
    trip=(quantities>0).any(axis=1)
    cost=purchase[:,None,:]+line[None,None,:]+scenario.shared_order_cost*trip[None,None,:]
    cost=np.broadcast_to(cost,(r,states,actions)).copy()
    for j,item in enumerate(scenario.items):
        cost+=item.holding_rate*np.asarray(item.prices)[:,None,None]*next_stock[None,:,:,j]
        cost+=item.shortage_cost*shortage[None,:,:,j]
    return dict(scenario=scenario,inventory=inventory,action_indices=action_indices,quantities=quantities,
        labels=[m[2] for m in menus],feasible=feasible,next_indices=next_indices,next_stock=next_stock,
        shortage=shortage,purchase=purchase,trip=trip,cost=cost,price_transition=transition,estimated_workspace_bytes=estimated)


def improve(mdp,value):
    scenario=mdp['scenario']
    origin=float(value[0,0]);centered=value-origin
    expected=np.einsum('rt,tsa->rsa',mdp['price_transition'],centered[:,mdp['next_indices']])
    q=mdp['cost']+scenario.beta*expected
    logits=np.where(mdp['feasible'][None,:,:],-q/scenario.sigma,-np.inf)
    maximum=np.max(logits,axis=-1,keepdims=True);shifted=logits-maximum
    normalizer=logsumexp(shifted,axis=-1)[:,:,None]
    logpolicy=shifted-normalizer
    return np.exp(logpolicy),logpolicy,-scenario.sigma*(maximum[:,:,0]+normalizer[:,:,0])+scenario.beta*origin


def evaluate(mdp,policy,logpolicy):
    scenario=mdp['scenario'];r,s,a=policy.shape
    kernel=np.zeros((r*s,r*s));rows=np.repeat(np.arange(s),a);columns=mdp['next_indices'].ravel()
    for price in range(r):
        local=np.zeros((s,s));np.add.at(local,(rows,columns),policy[price].ravel())
        for future in range(r):kernel[price*s:(price+1)*s,future*s:(future+1)*s]=local*mdp['price_transition'][price,future]
    entropy=np.where(np.isfinite(logpolicy),logpolicy,0)
    immediate=np.sum(policy*(mdp['cost']+scenario.sigma*entropy),axis=-1).ravel()
    return np.linalg.solve(np.eye(r*s)-scenario.beta*kernel,immediate).reshape(r,s)


def solve(scenario,tolerance=1e-8,max_iterations=100,workspace_bytes=1_500_000_000):
    mdp=build_mdp(scenario,workspace_bytes);r,s,_=mdp['cost'].shape;value=np.zeros((r,s))
    old_policy=None
    for iteration in range(1,max_iterations+1):
        policy,logs,_=improve(mdp,value);value=evaluate(mdp,policy,logs)
        updated,updated_logs,softvalue=improve(mdp,value)
        residual=float(np.max(np.abs(value-softvalue)))
        tv=float(np.max(np.sum(np.abs(updated-policy),axis=-1)/2))
        if residual<=tolerance*max(1,float(np.max(np.abs(mdp['cost'][np.broadcast_to(mdp['feasible'],mdp['cost'].shape)])))) and tv<=1e-7:
            mdp.update(value=value,policy=updated,logpolicy=updated_logs,iterations=iteration,bellman_residual=residual,policy_change_tv=tv)
            return mdp
    raise RuntimeError(f'Exact soft policy iteration did not converge: residual={residual}, TV={tv}')


def simulate(solution,weeks=256,seed=0,initial_stock=None,initial_price=0,uniforms=None):
    rng=np.random.default_rng(seed);items=solution['scenario'].items;products=len(items)
    stock=np.zeros(products) if initial_stock is None else np.asarray(initial_stock,float)
    distances=np.sum(abs(solution['inventory']-stock),axis=1);state=int(np.argmin(distances))
    if distances[state]>1e-8:raise ValueError('Initial inventory must lie on the reference grid.')
    price=initial_price;orders=[];stocks=[];lost=[];costs=[];trips=[]
    for t in range(weeks):
        u=rng.random() if uniforms is None else uniforms[t,0]
        action=min(int(np.searchsorted(np.cumsum(solution['policy'][price,state]),u,side='right')),len(solution['quantities'])-1)
        quantity=solution['quantities'][action];shortage=solution['shortage'][state,action]
        next_stock=solution['next_stock'][state,action]
        fulfilled=np.array([i.usage for i in items])-shortage
        if not np.allclose(next_stock,stock+quantity-fulfilled):raise RuntimeError('Physical inventory is not conserved.')
        orders.append(quantity);stocks.append(next_stock);lost.append(shortage);costs.append(solution['cost'][price,state,action]);trips.append(solution['trip'][action])
        state=int(solution['next_indices'][state,action]);stock=next_stock
        u=rng.random() if uniforms is None else uniforms[t,1]
        price=min(int(np.searchsorted(np.cumsum(solution['price_transition'][price]),u,side='right')),len(solution['price_transition'])-1)
    return dict(quantities=np.array(orders),stock=np.array(stocks),shortage=np.array(lost),cost=np.array(costs),trip=np.array(trips))
