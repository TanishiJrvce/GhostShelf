"""Exchangeable identical-item soft DP, retaining labelled-action entropy.

Each macro action specifies listing counts within each current stock group.
Its multiplicity is product_l n_l!/product_a n_la!: macro probabilities must
include this factor, while each labelled action has macro mass/multiplicity.
Common price regime and deterministic on-grid inventory match phase4_exact.
"""
import math,time,itertools,sys
import phase4_runtime
sys.path.insert(0,str(phase4_runtime.ROOT/'.deps-history'))
import numpy as np
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from phase4_exact import item_actions,logsumexp

def compositions(n,k):
 if k==1:yield (n,);return
 for first in range(n+1):
  for rest in compositions(n-first,k-1):yield (first,)+rest

def prepare(scenario,store_keys=True):
 item=scenario.items[0];j=len(scenario.items)
 if any(x!=item for x in scenario.items):raise ValueError('Symmetry requires identical primitives')
 levels=round(item.capacity/item.quantum)+1;stock=np.arange(levels)*item.quantum
 q,cash,_=item_actions(item);a=len(q);r=len(item.prices)
 for x in [item.capacity,item.usage,*q]:
  if abs(x/item.quantum-round(x/item.quantum))>1e-9:raise ValueError('On-grid deterministic transitions required')
 states=list(compositions(j,levels));lookup={x:i for i,x in enumerate(states)}
 local=[]
 for x in stock:
  available=x+q;after=np.maximum(available-item.usage,0);short=np.maximum(item.usage-available,0)
  cost=cash+item.line_cost*(q>0)+item.holding_rate*np.asarray(item.prices)[:,None]*after+item.shortage_cost*short
  local.append((np.flatnonzero(available<=item.capacity+1e-9),np.rint(after/item.quantum).astype(int),cost))
 starts=[0];sources=[];destinations=[];costs=[];multiplicity=[];keys=[]
 for si,counts in enumerate(states):
  choices=[list(compositions(n,len(local[l][0]))) for l,n in enumerate(counts)]
  for allocation in itertools.product(*choices):
   target=np.zeros(levels,int);charge=np.zeros(r);trip=False;logmult=0.;key=np.zeros((levels,a),int) if store_keys else None
   for l,counts_a in enumerate(allocation):
    logmult+=math.lgamma(counts[l]+1)-sum(math.lgamma(v+1) for v in counts_a)
    for ai,n in zip(local[l][0],counts_a):
     target[local[l][1][ai]]+=n;charge+=n*local[l][2][:,ai];trip=trip or (n>0 and q[ai]>0)
     if store_keys:key[l,ai]=n
   sources.append(si);destinations.append(lookup[tuple(target)]);costs.append(charge+scenario.shared_order_cost*trip);multiplicity.append(logmult)
   if store_keys:keys.append(tuple(key.ravel()))
  starts.append(len(sources))
 return dict(scenario=scenario,states=states,lookup=lookup,starts=np.array(starts),src=np.array(sources),dst=np.array(destinations),cost=np.array(costs).T,logmult=np.array(multiplicity),keys=keys,actions=a)

def solve(scenario,store_keys=True):
 start=time.perf_counter();m=prepare(scenario,store_keys);s=len(m['states']);r=len(scenario.price_transition);p=np.asarray(scenario.price_transition);v=np.zeros((r,s));beta=scenario.beta;sig=scenario.sigma
 def improve(v):
  origin=v[0,0]
  logits=-(m['cost']+beta*(p@(v-origin))[:,m['dst']])/sig+m['logmult']
  maxima=np.maximum.reduceat(logits,m['starts'][:-1],axis=1)
  z=maxima+np.log(np.add.reduceat(np.exp(logits-maxima[:,m['src']]),m['starts'][:-1],axis=1))
  return np.exp(logits-z[:,m['src']]),-sig*z+beta*origin
 for iteration in range(100):
  mass,_=improve(v);rows=[];cols=[];data=[]
  for price in range(r):
   for future in range(r):
    rows.append(price*s+m['src']);cols.append(future*s+m['dst']);data.append(mass[price]*p[price,future])
  kernel=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(r*s,r*s)).tocsr()
  loglabel=np.log(np.maximum(mass,np.finfo(float).tiny))-m['logmult']
  immediate=np.add.reduceat(mass*(m['cost']+sig*loglabel),m['starts'][:-1],axis=1)
  v=spsolve(eye(r*s,format='csr')-beta*kernel,immediate.ravel()).reshape(r,s)
  updated,soft=improve(v);residual=float(np.max(abs(soft-v)))
  tv=float(np.max(np.add.reduceat(abs(updated-mass),m['starts'][:-1],axis=1))/2)
  if residual<1e-8 and tv<1e-9:
   # Likelihood scoring must retain tiny positive choices in log space;
   # taking log(mass) later would turn floating underflow into impossible data.
   logits=-(m['cost']+beta*(p@(v-v[0,0]))[:,m['dst']])/sig+m['logmult']
   maxima=np.maximum.reduceat(logits,m['starts'][:-1],axis=1)
   z=maxima+np.log(np.add.reduceat(np.exp(logits-maxima[:,m['src']]),m['starts'][:-1],axis=1))
   m.update(value=v,mass=updated,logmass=logits-z[:,m['src']],iterations=iteration+1,residual=residual,seconds=time.perf_counter()-start);return m
 raise RuntimeError(f'Symmetric solver not converged: residual={residual}, TV={tv}')

def labelled_policy(m,reference):
 item=m['scenario'].items[0];levels=round(item.capacity/item.quantum)+1;result=np.zeros_like(reference['policy'])
 maps=[{m['keys'][a]:a for a in range(m['starts'][s],m['starts'][s+1])} for s in range(len(m['states']))]
 for si,stock in enumerate(reference['inventory']):
  bins=np.rint(stock/item.quantum).astype(int);state=m['lookup'][tuple(np.bincount(bins,minlength=levels))]
  for ai,actions in enumerate(reference['action_indices']):
   if not reference['feasible'][si,ai]:continue
   key=np.zeros((levels,m['actions']),int)
   for level,action in zip(bins,actions):key[level,action]+=1
   edge=maps[state][tuple(key.ravel())];result[:,si,ai]=m['mass'][:,edge]*np.exp(-m['logmult'][edge])
 return result
