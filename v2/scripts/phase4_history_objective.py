"""Differentiable observed-history supervision, shared by both Phase 4 actors.

Only physical quantities and observed prices enter the filter. Equivalent pack
compositions are summed, starting stock is integrated out, and gradients pass
through every update and normalization. No probability floors are introduced.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class FilterPlan:
    states: int
    histories: int
    updates: list


def filter_plan(m, quantities, prices, device='cpu'):
    quantities=np.asarray(quantities);prices=np.asarray(prices)
    n,weeks,j=quantities.shape;s=len(m['inventory'])
    if prices.shape!=(n,weeks) or not np.isfinite(quantities).all():
        raise ValueError('Invalid observed history dimensions or quantities.')
    labels,ids=np.unique(m['quantities'],axis=0,return_inverse=True)
    observed=np.full((n,weeks),-1,dtype=int)
    for index,label in enumerate(labels):observed[(quantities==label).all(-1)]=index
    updates=[]
    for t in range(weeks):
        groups=[]
        for label in np.unique(observed[:,t]):
            if label<0:continue  # Unsupported observations retain zero forward mass.
            rows=np.flatnonzero(observed[:,t]==label);actions=np.flatnonzero(ids==label)
            dest=np.broadcast_to(m['next_indices'][:,actions],(len(rows),s,len(actions))).copy()
            groups.append(tuple(torch.as_tensor(x,device=device,dtype=torch.long) for x in
                                (rows,prices[rows,t],actions,dest)))
        updates.append(groups)
    return FilterPlan(s,n,updates)


def filtered_history(policy,plan,prefixes=(13,52,156)):
    if policy.dtype!=torch.float64:raise ValueError('History filtering requires float64 probabilities.')
    if policy.ndim!=3 or policy.shape[1]!=plan.states:raise ValueError('Policy/filter stock grids differ.')
    alpha=policy.new_full((plan.histories,plan.states),1/plan.states)
    score=policy.new_zeros(plan.histories);alive=torch.ones(plan.histories,device=policy.device,dtype=torch.bool)
    saved={}
    for t,groups in enumerate(plan.updates,1):
        following=torch.zeros_like(alpha)
        for rows,prices,actions,dest in groups:
            p=policy[prices[:,None,None],torch.arange(plan.states,device=policy.device)[None,:,None],actions[None,None,:]]
            flow=(alpha[rows,:,None]*p).reshape(len(rows),-1)
            mass=torch.zeros((len(rows),plan.states),device=policy.device,dtype=policy.dtype).scatter_add(1,dest.reshape(len(rows),-1),flow)
            following=following.index_copy(0,rows,mass)
        normalizer=following.sum(-1);valid=normalizer>0;alive=alive&valid
        denominator=torch.where(valid,normalizer,torch.ones_like(normalizer))
        score=score+denominator.log();alpha=following/denominator[:,None]
        if t in prefixes:saved[t]=(torch.where(alive,score,-torch.inf),alpha)
    return torch.where(alive,score,-torch.inf),saved


def history_agreement(exact,neural,grid_shape,coordinates):
    """Joint-grid relative curves, neighbor scores and soft peak agreement.

Inputs [histories, consumption candidates * K candidates]. Constant likelihood
offsets carry no parameter evidence and are removed. Impossible candidates
remain impossible; positive exact support may never be silently removed.
"""
    if exact.shape!=neural.shape or exact.shape[-1]!=int(np.prod(grid_shape)):
        raise ValueError('Joint parameter grid does not match likelihood curves.')
    finite=torch.isfinite(exact)
    if not bool(finite.any(-1).all()):raise RuntimeError('All exact parameter candidates are impossible.')
    if bool((finite&~torch.isfinite(neural)).any()) or bool((~finite&torch.isfinite(neural)).any()):
        raise RuntimeError('Exact and neural history support differ; no likelihood floor allowed.')
    # log posterior under the identical, uniform discrete training prior.
    e=exact-torch.logsumexp(exact,-1,keepdim=True)
    q=neural-torch.logsumexp(neural,-1,keepdim=True)
    ec=torch.where(finite,e,torch.zeros_like(e));qc=torch.where(finite,q,torch.zeros_like(q))
    distance=F.smooth_l1_loss(qc,ec,reduction='none')
    # Exact posterior weights are fixed teacher supervision. Global posterior
    # KL still penalizes assigning neural mass to any implausible candidate.
    # Uniform tail matching can otherwise dominate with thousands of nats at
    # a consumption value that the observed purchases have already ruled out.
    relative=(e.exp()*distance).sum(-1).mean()
    unweighted=distance[finite].mean()
    posterior_kl=(e.exp()*(ec-qc)).sum(-1).mean()
    neighbor=[]
    ev=ec.reshape(-1,*grid_shape);qv=qc.reshape_as(ev);mask=finite.reshape_as(ev)
    evidence=e.exp().reshape_as(ev)
    for axis,values in enumerate(coordinates,1):
        values=torch.as_tensor(values,device=exact.device,dtype=exact.dtype)
        if len(values)!=grid_shape[axis-1] or bool((values.diff()<=0).any()):raise ValueError('Parameter coordinates must be increasing.')
        left=[slice(None)]*ev.ndim;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        adjacent=mask[tuple(left)]&mask[tuple(right)]
        shape=[1]*ev.ndim;shape[axis]=len(values)-1
        delta=values.diff().reshape(shape)
        difference=((qv[tuple(right)]-qv[tuple(left)])-(ev[tuple(right)]-ev[tuple(left)]))/delta
        if bool(adjacent.any()):
            weight=(evidence[tuple(left)]*evidence[tuple(right)]).sqrt()
            penalty=F.smooth_l1_loss(difference,torch.zeros_like(difference),reduction='none')
            neighbor.append((weight*penalty).reshape(len(exact),-1).sum(-1).mean())
    slope=torch.stack(neighbor).mean() if neighbor else neural[finite].sum()*0
    return relative+posterior_kl+slope,dict(relative_curve=relative,posterior_kl=posterior_kl,neighbor_score=slope,
                                          unweighted_curve_diagnostic=unweighted)


def belief_agreement(exact,neural):
    if exact.shape!=neural.shape:raise ValueError('Inventory beliefs must share the same physical grid.')
    positive=exact>0
    if bool((positive&(neural<=0)).any()):raise RuntimeError('Neural filter removes positive exact inventory support.')
    safe_e=torch.where(positive,exact,torch.ones_like(exact))
    safe_n=torch.where(positive,neural,torch.ones_like(neural))
    return (exact*(safe_e.log()-safe_n.log())).sum(-1).mean()
