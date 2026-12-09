"""Synthetic economic environments. No real market records enter the decoder."""
from dataclasses import asdict
import numpy as np
from phase4_exact import Item,Scenario,solve

KINDS=('flat','case','all_units','incremental','pack')
CONTEXT_SIZE=32
RANGES=dict(capacity=[4,12],usage=[.5,4],line_cost=[0,1],shared_order_cost=[0,4],holding_rate=[.02,.2],
    shortage_cost=[4,30],sigma=[.02,.5],beta=[.999,.999],price_multiplier=[.7,1.3],stock_quantum=.5,
    price_states=3,monetary_convention='All money normalized by the base unit price; rescale all costs and sigma together.')


def sample_single(rng,kind=None):
    kind=kind or KINDS[int(rng.integers(len(KINDS)))];capacity=int(rng.integers(4,13))
    usage=float(rng.choice(np.arange(.5,min(4.,capacity/2)+.1,.5)))
    prices=(1.,float(rng.uniform(.7,1.3)),float(rng.uniform(.7,1.3)))
    price_mode=rng.random()
    if price_mode<.2:
        prices=(1.,float(rng.uniform(.7,.9)),1.);transition=((0.,1.,0.),(0.,0.,1.),(1.,0.,0.))
    elif price_mode<.5:
        prices=(1.,1.,1.);transition=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
    else:
        stay=float(rng.uniform(.5,.95));matrix=np.full((3,3),(1-stay)/2);np.fill_diagonal(matrix,stay);transition=tuple(map(tuple,matrix))
    breakpoint=float(rng.integers(2,capacity+1));discount=float(rng.uniform(.05,.3))
    multiple=float(rng.choice((2,3))) if kind=='case' else 1.
    packs=((1.,1.),(2.,float(rng.uniform(1.5,1.95)))) if kind=='pack' else ()
    item=Item(capacity,usage,prices,line_cost=float(rng.uniform(0,1)),holding_rate=float(np.exp(rng.uniform(np.log(.02),np.log(.2)))),
        shortage_cost=float(rng.uniform(4,30)),quantum=.5,schedule=kind,breakpoint=breakpoint,
        discount_fraction=discount,order_multiple=multiple,packs=packs)
    return Scenario((item,),shared_order_cost=float(rng.uniform(0,4)),sigma=float(np.exp(rng.uniform(np.log(.02),np.log(.5)))),price_transition=transition)


def context(scenario):
    item=scenario.items[0];packs=list(item.packs)+[(0.,0.)]*2
    return np.array([scenario.shared_order_cost,item.line_cost,item.holding_rate,item.shortage_cost,item.usage,item.capacity,
        scenario.sigma,scenario.beta,item.breakpoint,item.discount_fraction,item.order_multiple,*packs[0],*packs[1],
        *item.prices,*np.asarray(scenario.price_transition).ravel(),*(float(item.schedule==kind) for kind in KINDS)],float)


def pad_single(solutions):
    n=len(solutions);r=3;states=max(len(s['inventory']) for s in solutions);actions=max(len(s['quantities']) for s in solutions)
    output=dict(context=np.zeros((n,CONTEXT_SIZE),np.float32),stocks=np.zeros((n,states),np.float32),
        quantities=np.zeros((n,actions),np.float32),pack_counts=np.zeros((n,actions,2),np.float32),
        action_valid=np.zeros((n,actions),bool),state_valid=np.zeros((n,states),bool),
        target_policy=np.zeros((n,r,states,actions),np.float32),target_value=np.zeros((n,r,states),np.float32))
    for i,s in enumerate(solutions):
        ss=len(s['inventory']);aa=len(s['quantities']);scenario=s['scenario']
        output['context'][i]=context(scenario);output['stocks'][i,:ss]=s['inventory'][:,0]
        output['quantities'][i,:aa]=s['quantities'][:,0];output['action_valid'][i,:aa]=True;output['state_valid'][i,:ss]=True
        output['target_policy'][i,:,:ss,:aa]=s['policy'];output['target_value'][i,:,:ss]=s['value']-s['value'][0,0]
        if scenario.items[0].schedule=='pack':output['pack_counts'][i,:aa]=np.array(s['labels'][0])
    return output


def generate(count,seed,progress=None):
    rng=np.random.default_rng(seed);solutions=[]
    for i in range(count):
        solutions.append(solve(sample_single(rng)))
        if progress and (i+1)%128==0:progress(i+1,count)
    arrays=pad_single(solutions)
    metadata=[asdict(s['scenario']) for s in solutions]
    return arrays,metadata
