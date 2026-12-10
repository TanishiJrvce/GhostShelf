"""Exact labelled histories from occupancy policies, with KNOWN initial stock."""
import math,itertools
import numpy as np
from phase4_exact import item_actions
from phase4_symmetric_exact import compositions

def rank_composition(values):
 n=sum(values);k=len(values);rank=0
 for value in values[:-1]:
  rank+=sum(math.comb(n-v+k-2,k-2) for v in range(value))
  n-=value;k-=1
 return rank

def structure(scenario,counts):
 item=scenario.items[0];q=item_actions(item)[0]
 options=[np.flatnonzero(l*item.quantum+q<=item.capacity+1e-9) for l in range(len(counts))]
 sizes=[math.comb(n+len(ids)-1,len(ids)-1) for n,ids in zip(counts,options)]
 return q,options,sizes

def action_index(m,stock,actions):
 item=m['scenario'].items[0];levels=round(item.capacity/item.quantum)+1
 bins=np.rint(np.asarray(stock)/item.quantum).astype(int)
 counts=tuple(np.bincount(bins,minlength=levels));state=m['lookup'][counts]
 _,options,sizes=structure(m['scenario'],counts);offset=0
 for level,(ids,size) in enumerate(zip(options,sizes)):
  actual=np.asarray(actions)[bins==level]
  if not np.isin(actual,ids).all():return state,None
  allocation=[int(np.sum(actual==ai)) for ai in ids]
  offset=offset*size+rank_composition(allocation)
 return state,int(m['starts'][state]+offset)

def representative_actions(scenario,counts):
 _,options,_=structure(scenario,counts)
 choices=[list(compositions(n,len(ids))) for n,ids in zip(counts,options)]
 for allocation in itertools.product(*choices):
  yield np.concatenate([np.repeat(ids,ns) for ids,ns in zip(options,allocation)]).astype(np.int64)

def simulate(m,histories=8,weeks=156,seed=0):
 rng=np.random.default_rng(seed);s=m['scenario'];item=s.items[0];j=len(s.items);levels=round(item.capacity/item.quantum)+1
 stocks=np.empty((histories,weeks,j));actions=np.empty((histories,weeks,j),int);prices=np.empty((histories,weeks),int)
 initial=rng.integers(levels,size=(histories,j))*item.quantum;q=item_actions(item)[0]
 for h in range(histories):
  stock=initial[h].copy();price=0
  for t in range(weeks):
   counts=tuple(np.bincount(np.rint(stock/item.quantum).astype(int),minlength=levels));state=m['lookup'][counts]
   lo,hi=m['starts'][state:state+2];offset=int(rng.choice(hi-lo,p=m['mass'][price,lo:hi]/m['mass'][price,lo:hi].sum()))
   # Decode mixed-radix allocation without enumerating labelled baskets.
   _,options,sizes=structure(s,counts);digits=[]
   for size in reversed(sizes):digits.append(offset%size);offset//=size
   digits.reverse();chosen=np.empty(j,int)
   bins=np.rint(stock/item.quantum).astype(int)
   for level,(n,ids,digit) in enumerate(zip(counts,options,digits)):
    allocation=next(itertools.islice(compositions(n,len(ids)),digit,None))
    assigned=np.repeat(ids,allocation);rng.shuffle(assigned);chosen[bins==level]=assigned
   stocks[h,t]=stock;actions[h,t]=chosen;prices[h,t]=price
   stock=np.maximum(stock+q[chosen]-item.usage,0)
   price=int(rng.choice(len(s.price_transition),p=s.price_transition[price]))
 return dict(stocks=stocks,actions=actions,prices=prices,initial_stock=initial,known_initial_stock=True,weeks=weeks,histories=histories)

def exact_likelihood(m,data):
 result=np.zeros(data['histories'])
 for h in range(data['histories']):
  for t in range(data['weeks']):
   state,edge=action_index(m,data['stocks'][h,t],data['actions'][h,t])
   if edge is None:result[h]=-np.inf;break
   result[h]+=m['logmass'][data['prices'][h,t],edge]-m['logmult'][edge]
 return result
