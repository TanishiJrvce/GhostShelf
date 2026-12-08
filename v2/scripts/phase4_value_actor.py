"""Four-plan whole-basket actor conditioned on joint successor values.

Known cash costs never pass through a learned action-score correction. Equal
physical successors share every learned continuation correction, preserving
pack-composition price odds for all parameter values.
"""
import phase4_runtime
import torch
from torch import nn
from phase4_basket import TripPolicy,local_economics,safe_logsumexp,take_world
from phase4_joint_value import baseline_at,table_value


def delta_table(critic,m):
    value=table_value(critic,m)
    base,_=baseline_at(m['expanded'],m['stocks'],m['prices'])
    return value-(base*m['expanded']['money']).sum(-1).reshape_as(value)


def interpolate(table,queries,capacity):
    # A learned value table is merely batched neural evaluation on a grid;
    # no dynamic-programming update or exact policy is used here.
    j=queries.shape[-1];shape=queries.shape[:-1];x=queries.double().clamp(min=0)*2
    low=x.floor().long();fraction=x-low;out=torch.zeros((*shape,3),device=queries.device,dtype=torch.float64)
    for mask in range(2**j):
        index=torch.zeros(shape,device=queries.device,dtype=torch.long);weight=torch.ones(shape,device=queries.device,dtype=torch.float64);stride=1
        for item in reversed(range(j)):
            bit=(mask>>item)&1;size=int(capacity[item]*2)+1
            coordinate=(low[...,item]+bit).clamp(0,size-1);index+=coordinate*stride;stride*=size
            weight=weight*(fraction[...,item] if bit else 1-fraction[...,item])
        out=out+table[:,index].movedim(0,-1)*weight[...,None]
    return out


def continuation_features(critic,w,stock,price,local,table=None):
    b,j,a=local['after'].shape;cap=w['context'][:,:,5];usage=w['context'][:,:,4]
    skip=local['after'][:,:,0];best=local['base_q'].masked_fill(~local['feasible'],torch.inf).argmin(-1)
    independent=torch.gather(local['after'],2,best[:,:,None])[:,:,0]
    full=local['after'].masked_fill(~local['feasible'],-torch.inf).max(-1).values
    current_price=torch.gather(w['context'][:,:,15:18],2,price[:,None,None].expand(b,j,1))[:,:,0]*w['money']
    clock=torch.sqrt(torch.clamp(2*w['shared']/(w['context'][:,:,2]*current_price*usage).sum(-1),min=1))
    desired=torch.minimum(torch.clamp(usage*clock[:,None]-usage,min=0),cap-usage)
    synchronized_id=(local['after']-desired[:,:,None]).abs().masked_fill(~local['feasible'],torch.inf).argmin(-1)
    synchronized=torch.gather(local['after'],2,synchronized_id[:,:,None])[:,:,0]
    anchors=torch.stack((skip,independent,full,synchronized),1)
    queries=anchors[:,:,None,None,:].expand(b,4,j,a,j).clone()
    for item in range(j):queries[:,:,item,:,item]=torch.minimum(local['after'][:,None,item,:],cap[:,None,item,None])
    if table is not None:values=interpolate(table,queries,cap[0])
    else:
        flattened=queries.reshape(-1,j);owner=torch.arange(b,device=stock.device).repeat_interleave(4*j*a);pieces=[]
        for start in range(0,len(flattened),512):
            rows=owner[start:start+512];part=take_world(w,rows);states=flattened[start:start+512];rvalues=[]
            for regime in range(3):
                r=torch.full((len(rows),),regime,device=stock.device,dtype=torch.long)
                rvalues.append(part['shared'].double()*(critic.correction(part,states,r)-critic.correction(part,torch.zeros_like(states),r)).double())
            pieces.append(torch.stack(rvalues,-1))
        values=torch.cat(pieces).reshape(b,4,j,a,3)
    transition=w['transition'].double();transition=transition/transition.sum(-1,keepdim=True)
    probability=transition[torch.arange(b,device=stock.device),price]
    expected=(values*probability[:,None,None,None,:]).sum(-1)
    return expected-expected[:,:,:,0:1]


class ValueTripPolicy(TripPolicy):
    version=2
    def __init__(self,width=64,plans=4):
        if plans!=4:raise ValueError('Four physical anchor plans are defined.')
        super().__init__(width,plans);self.width=width
        self.action=nn.Sequential(nn.Linear(2*width+7,width),nn.Tanh(),nn.Linear(width,plans))
        nn.init.zeros_(self.action[-1].weight);nn.init.zeros_(self.action[-1].bias)
        nn.init.zeros_(self.mixture.weight);nn.init.zeros_(self.mixture.bias)

    def distribution(self,w,stock,price,critic,table=None,future=None):
        local=local_economics(w,stock,price);item,global_state=self.features(w,stock,price)
        b,j,a=local['quantities'].shape;cap=w['context'][:,:,5];usage=w['context'][:,:,4]
        if future is None:future=continuation_features(critic,w,stock,price,local,table)
        # Normalize by the positive posted-price anchor, not by K. Dividing
        # by the unknown trip cost introduces a singularity at the K=0 limit.
        normalized=future/w['money'].double().mean(-1)[:,None,None,None]
        physical=torch.stack((local['quantities']/cap[:,:,None],local['after']/cap[:,:,None],local['short']/usage[:,:,None]),-1)
        features=torch.cat((item[:,:,None,:].expand(b,j,a,-1),global_state[:,None,None,:].expand(b,j,a,-1),
            physical.float(),normalized.permute(0,2,3,1).float()),-1)
        adjustment=self.action(features).permute(0,3,1,2).double()*w['shared'].double()[:,None,None,None]
        q=local['base_q'][:,None,:,:]+w['beta'].double()[:,None,None,None]*future-adjustment
        logits=(-q/w['sigma'].double()[:,None,None,None]).masked_fill(~local['feasible'][:,None,:,:],-torch.inf)
        logits=logits-torch.logsumexp(logits,-1,keepdim=True)
        zero=logits[:,:,:,0];logweights=torch.log_softmax(self.mixture(global_state).double(),-1)+zero.sum(-1)
        logweights=logweights-torch.logsumexp(logweights,-1,keepdim=True);logits=logits-zero[:,:,:,None]
        z=torch.logsumexp(logits,-1);positive=safe_logsumexp(logits[:,:,:,1:],-1)
        suffix=torch.flip(torch.cumsum(torch.flip(z,(-1,)),-1),(-1,))-z
        first=positive+suffix;nonempty=safe_logsumexp(first,-1)
        sigma=w['sigma'].double();trip_adjust=self.trip(global_state).double()[:,0]*w['shared'].double()/sigma
        score=safe_logsumexp(logweights+nonempty,-1)-w['shared'].double()/sigma+trip_adjust
        return dict(logits=logits,logweights=logweights,first=first,nonempty=nonempty,nonempty_score=score,
            logz=torch.nn.functional.softplus(score),charge=-w['shared'].double()/sigma+trip_adjust,local=local)


def policy_table(actor,critic,m,table=None,indices=None,future_cache=None):
    if table is None:table=delta_table(critic,m)
    if indices is None:indices=torch.arange(len(m['stocks']),device=m['stocks'].device)
    result=[]
    for ids in indices.split(128):
        w=take_world(m['expanded'],ids)
        d=actor.distribution(w,m['stocks'][ids],m['prices'][ids],critic,table,None if future_cache is None else future_cache[ids])
        result.append(actor.log_prob(d,m['actions'][None].expand(len(ids),-1,-1)))
    logs=torch.cat(result)
    if len(indices)==len(m['stocks']):logs=logs.reshape(3,m['s'],m['a'])
    return logs.exp(),logs


@torch.no_grad()
def cache_future(critic,m,table=None):
    if table is None:table=delta_table(critic,m)
    chunks=[]
    for start in range(0,len(m['stocks']),128):
        ids=torch.arange(start,min(start+128,len(m['stocks'])),device=m['stocks'].device);w=take_world(m['expanded'],ids)
        local=local_economics(w,m['stocks'][ids],m['prices'][ids])
        chunks.append(continuation_features(critic,w,m['stocks'][ids],m['prices'][ids],local,table))
    return torch.cat(chunks)
