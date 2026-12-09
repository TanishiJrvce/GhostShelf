"""Simulation-only fresh worlds and matched history targets for BOTH actors."""
from dataclasses import asdict,replace
import sys
import phase4_runtime as rt
import numpy as np
import torch
sys.path.insert(0,str(rt.ROOT/'.deps-history'))
from phase4_stationary import stationary
from phase4_worlds import scenarios
from phase4_scenarios import sample_single,KINDS
from phase4_exact import Scenario
from phase4_menu_inputs import scenario_menus
from phase4_complete_world import complete_world,prepare_complete
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_history_paths import stock_paths,path_log_history
from calibrate_phase4_downstream import histories

PREFIXES=(1,2,4,13,52,156)


def independent_world(seed,products):
    """Independent product menus; no synthetic ordering of menu kinds.

    The old one-world helper always selected the first menu-kind pattern.
    History training/selection must include packs and all tier types too.
    Capacities/usage retain the declared exact small-world validation grid.
    """
    rng=np.random.default_rng(seed);items=[];transition=None
    for _ in range(products):
        single=sample_single(rng,KINDS[int(rng.integers(len(KINDS)))])
        if transition is None:transition=single.price_transition
        item=single.items[0];capacity=int(rng.integers(2,5));usage=float(rng.choice(np.arange(.5,capacity/2+.01,.5)))
        money=float(rng.uniform(.8,1.2))
        items.append(replace(item,capacity=capacity,usage=usage,breakpoint=float(rng.integers(2,capacity+1)),
            order_multiple=min(capacity,item.order_multiple),prices=tuple(float(p*money) for p in item.prices),
            line_cost=item.line_cost*money,shortage_cost=item.shortage_cost*money))
    return Scenario(tuple(items),float(rng.uniform(0,4)),float(rng.uniform(.05,.3)),price_transition=transition)


def primitive_cache(value):
    """Store tensor/primitive-only caches; NumPy metadata scalars are not pickled."""
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return torch.as_tensor(value)
    if isinstance(value,dict):return {k:primitive_cache(v) for k,v in value.items()}
    if isinstance(value,list):return [primitive_cache(v) for v in value]
    if isinstance(value,tuple):return tuple(primitive_cache(v) for v in value)
    return value


def full_menus(scenario,index,rng):
    menus=scenario_menus(scenario)
    if index%4==0:
        for item,product in zip(scenario.items,menus):
            for regime,menu in enumerate(product):
                if menu['model'] in ('all_units','incremental'):
                    menu['breaks']=[.5,item.capacity-.5]
                    menu['discounts']=[item.prices[regime]*item.discount_fraction/2]*2
                elif menu['model']=='pack':
                    size=3. if item.capacity>=3 else .5
                    menu['packs'].append(dict(quantity=size,cost=item.prices[regime]*(2.4 if size==3 else .51)))
    return menus


def stationary_weights(reference,policy):
    """A normalized exact-policy stationary solution, with numerical residual.

    A subtraction-free nonnegative GTH solution is used and declared.
    It does not replace the starting-stock prior in history
    inference. Explicit uniform weighting protects transient-state coverage.
    """
    r,s,a=policy.shape;local=np.zeros((r,s,s));indices=reference['next_indices']
    for price in range(r):
        for stock in range(s):local[price,stock]=np.bincount(indices[stock],weights=policy[price,stock],minlength=s)
    kernel=(local[:,:,None,:]*reference['price_transition'][:,None,:,None]).reshape(r*s,r*s)
    row_error=float(abs(kernel.sum(-1)-1).max())
    if row_error>100*np.finfo(float).eps*(r*s):
        raise RuntimeError('Stationary kernel is not stochastic; row error='+str(row_error))
    vector,diagnostic=stationary(kernel)
    diagnostic['kernel_row_mass_error']=row_error
    weights=.7*vector+.3/(r*s)
    return torch.as_tensor(weights,dtype=torch.float64),diagnostic


def reference_from_record(record):
    return dict(inventory=record['inventory'].numpy(),quantities=record['physical_quantities'].numpy(),
        next_indices=record['next_indices'].numpy(),price_transition=record['transition'].numpy())


@torch.no_grad()
def make_record(scenario,menus,device='cpu'):
    world,metadata=complete_world(scenario,menus,device);m=prepare_complete(world)
    value,_=control_target(m);p,logs,_=soft_policy_from_table(m,value)
    columns=torch.nonzero(m['valid'].any((0,1)),as_tuple=False)[:,0]
    actions=m['actions'][columns]
    quantity=torch.stack([world['quantities'][0,k,actions[:,k]] for k in range(len(scenario.items))],-1)
    record=dict(world={k:v.cpu() for k,v in world.items()},stocks=m['stocks'].cpu(),prices=m['prices'].cpu(),actions=actions.cpu(),
        inventory=m['inventory'].cpu(),physical_quantities=quantity.cpu(),next_indices=m['next'][:,columns].cpu(),
        transition=(world['transition'][0].double()/world['transition'][0].double().sum(-1,keepdim=True)).cpu(),
        teacher_logs=logs[:,:,columns].cpu(),teacher=p[:,:,columns].cpu(),scenario=asdict(scenario),menus=menus,menu_metadata=metadata,
        products=len(scenario.items),action_columns=world['quantities'].shape[-1])
    occupancy,diagnostic=stationary_weights(reference_from_record(record),record['teacher'].numpy())
    record.update(occupancy=occupancy,stationary_check=diagnostic)
    return record


@torch.no_grad()
def paired_pool(count,seed,device='cpu'):
    rng=np.random.default_rng(seed);result={2:[],3:[]}
    for j in (2,3):
        for i in range(count):
            base=independent_world(seed+j*100000+i,j)
            menus=full_menus(base,i,rng)
            if i%2==0:
                k=float(rng.uniform(0,3.5));first=replace(base,shared_order_cost=k);second=replace(first,shared_order_cost=k+.5)
                mode='K_plus_0.5'
            else:
                choices=np.arange(.5,base.items[0].capacity/2,.5)
                usage=float(rng.choice(choices));k=float(rng.uniform(0,4))
                first=replace(base,items=(replace(base.items[0],usage=usage),)+base.items[1:],shared_order_cost=k)
                second=replace(first,items=(replace(first.items[0],usage=usage+.5),)+first.items[1:]);mode='usage_plus_0.5'
            records=[make_record(s,menus,device) for s in (first,second)]
            if not torch.equal(records[0]['actions'],records[1]['actions']):raise RuntimeError('Matched physical menus differ.')
            result[j].append(dict(records=records,mode=mode))
    return result


@torch.no_grad()
def history_group(seed,j,device='cpu',paths=4,compact=False):
    rng=np.random.default_rng(seed);base=independent_world(seed+j,j)
    menus=full_menus(base,0,rng)
    usages=np.arange(.5,base.items[0].capacity/2+.01,.5)
    costs=np.array([0.,.5,1.]) if compact else np.arange(0,4.01,.5)
    records=[]
    for usage in usages:
        for k in costs:
            s=replace(base,items=(replace(base.items[0],usage=float(usage)),)+base.items[1:],shared_order_cost=float(k))
            records.append(make_record(s,menus,device))
    truth_index=int(rng.integers(len(records)));truth=records[truth_index]
    m=reference_from_record(truth);data,prices,_=histories(m,truth['teacher'].numpy(),paths,156,seed+100000)
    plans=[];exact=[]
    for record in records:
        plan=stock_paths(reference_from_record(record),data,prices,'cpu')
        plans.append(asdict(plan));exact.append(path_log_history(record['teacher_logs'],plan,PREFIXES)[1])
    return dict(records=records,plans=plans,exact=exact,grid=(len(usages),len(costs)),
        coordinates=(usages.tolist(),costs.tolist()),truth=[float(usages[truth_index//len(costs)]),float(costs[truth_index%len(costs)])],
        quantities=torch.as_tensor(data),prices=torch.as_tensor(prices),seed=seed,products=j,compact_fixture=compact)
