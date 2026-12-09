"""Exact vectorized hidden-inventory integration for deterministic stock physics.

Given starting inventory, observed physical purchases and candidate usage,
every subsequent inventory is deterministic. Enumerate initial stocks, not
latent trajectories. Merging paths retain their separate prior weights until
beliefs are summed, exactly reproducing the normalized forward filter.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass
class StockPaths:
    states: int
    action_labels: torch.Tensor
    prices: torch.Tensor
    observations: torch.Tensor
    supported: torch.Tensor
    stocks: torch.Tensor
    labels: int


def stock_paths(m,quantities,prices,device='cpu'):
    quantities=np.asarray(quantities);prices=np.asarray(prices);n,t,_=quantities.shape;s=len(m['inventory'])
    if prices.shape!=(n,t):raise ValueError('Price and quantity histories differ.')
    labels,ids=np.unique(m['quantities'],axis=0,return_inverse=True)
    observed=np.full((n,t),-1,dtype=int)
    representatives=[]
    for k,label in enumerate(labels):
        actions=np.flatnonzero(ids==k);representatives.append(actions[0])
        # This reduction is valid only when composition identities with the
        # same physical quantity have exactly the same inventory transition.
        if not np.array_equal(m['next_indices'][:,actions],np.broadcast_to(m['next_indices'][:,actions[:1]],(s,len(actions)))):
            raise ValueError('Same-quantity actions have different stock dynamics.')
        observed[(quantities==label).all(-1)]=k
    supported=observed>=0;observed=observed.clip(min=0)
    stocks=np.empty((n,t+1,s),dtype=np.int64);stocks[:,0]=np.arange(s)
    for week in range(t):
        chosen=np.asarray(representatives)[observed[:,week]]
        stocks[:,week+1]=m['next_indices'][stocks[:,week],chosen[:,None]]
    def tensor(x):return torch.as_tensor(x,device=device)
    return StockPaths(s,tensor(ids),tensor(prices),tensor(observed),tensor(supported),tensor(stocks),len(labels))


def path_history(policy,plan,prefixes=(13,52,156)):
    if policy.dtype!=torch.float64 or policy.shape[1]!=plan.states:raise ValueError('Use float64 policy on the declared stock grid.')
    r,s,a=policy.shape;n,t=plan.prices.shape
    physical=policy.new_zeros((r,s,plan.labels)).scatter_add(2,plan.action_labels[None,None].expand(r,s,a),policy)
    p=physical[plan.prices[:,:,None],plan.stocks[:,:-1],plan.observations[:,:,None]]
    possible=(p>0)&plan.supported[:,:,None]
    # No probability floor: impossible paths get exact zero posterior mass.
    safe=torch.where(possible,p,torch.ones_like(p))
    cumulative=safe.log().cumsum(1);alive=possible.long().cumprod(1).bool()
    saved={}
    for week in sorted(set(prefixes)|{t}):
        if week>t:continue
        mask=alive[:,week-1];any_alive=mask.any(-1)
        logs=cumulative[:,week-1].masked_fill(~mask,-torch.inf)
        safe_logs=torch.where(any_alive[:,None],logs,torch.zeros_like(logs))
        partition=torch.logsumexp(safe_logs,-1)
        score=torch.where(any_alive,partition-math.log(s),-torch.inf)
        weights=torch.where(any_alive[:,None],(safe_logs-partition[:,None]).exp(),torch.zeros_like(safe_logs))
        belief=policy.new_zeros((n,s)).scatter_add(1,plan.stocks[:,week],weights)
        saved[week]=(score,belief)
    return saved[t][0],{week:value for week,value in saved.items() if week in prefixes}


def path_log_history(logpolicy,plan,prefixes=(13,52,156)):
    """Equivalent log-space scorer, avoiding exp/log underflow in rare baskets."""
    if logpolicy.dtype!=torch.float64 or logpolicy.shape[1]!=plan.states:
        raise ValueError('Use float64 log probabilities on the declared stock grid.')
    physical=[]
    for label in range(plan.labels):
        logs=logpolicy[:,:,plan.action_labels==label];exists=torch.isfinite(logs).any(-1)
        safe=torch.where(exists[:,:,None],logs,torch.zeros_like(logs))
        physical.append(torch.where(exists,torch.logsumexp(safe,-1),-torch.inf))
    physical=torch.stack(physical,-1)
    n,t=plan.prices.shape;s=plan.states
    logs=physical[plan.prices[:,:,None],plan.stocks[:,:-1],plan.observations[:,:,None]]
    possible=torch.isfinite(logs)&plan.supported[:,:,None]
    cumulative=torch.where(possible,logs,torch.zeros_like(logs)).cumsum(1)
    alive=possible.long().cumprod(1).bool();saved={}
    for week in sorted(set(prefixes)|{t}):
        if week>t:continue
        mask=alive[:,week-1];exists=mask.any(-1)
        values=cumulative[:,week-1].masked_fill(~mask,-torch.inf)
        safe=torch.where(exists[:,None],values,torch.zeros_like(values))
        partition=torch.logsumexp(safe,-1)
        score=torch.where(exists,partition-math.log(s),-torch.inf)
        weights=torch.where(exists[:,None],(safe-partition[:,None]).exp(),torch.zeros_like(safe))
        belief=logpolicy.new_zeros((n,s)).scatter_add(1,plan.stocks[:,week],weights)
        saved[week]=(score,belief)
    return saved[t][0],{week:value for week,value in saved.items() if week in prefixes}
