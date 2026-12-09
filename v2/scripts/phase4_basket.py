"""Whole-trip maximum-entropy policy with one shared trip charge.

A mixture of joint trip plans keeps all feasible combinations reachable without
enumerating a large basket. Exact joint normalization and joint log probabilities
ensure sigma rewards economic action entropy, not latent-component entropy.
"""
import phase4_runtime
import numpy as np
import torch
from torch import nn
from phase4_single import normalize_context


def take_world(world,indices):return {k:v[indices] for k,v in world.items()}


def safe_logsumexp(values,dim):
    possible=torch.isfinite(values).any(dim=dim,keepdim=True)
    safe=torch.where(possible,values,torch.zeros_like(values))
    return torch.where(possible.squeeze(dim),torch.logsumexp(safe,dim=dim),torch.full_like(possible.squeeze(dim),-torch.inf,dtype=values.dtype))


def local_economics(world,stock,price):
    c=world['context'].double();q=world['quantities'].double();scale=world['money'].double()
    b,j,a=q.shape;row=torch.arange(b,device=q.device)
    prices=c[row[:,None],torch.arange(j,device=q.device)[None,:],15+price[:,None]]*scale
    available=stock.double()[:,:,None]+q;after=torch.clamp(available-c[:,:,4,None],min=0)
    short=torch.clamp(c[:,:,4,None]-available,min=0)
    feasible=world['action_valid']&(available<=c[:,:,5,None]+1e-8)
    cash=q.clone();cash=torch.where(c[:,:,29,None]>.5,q*(1-c[:,:,9,None]*(q>=c[:,:,8,None])),cash)
    cash=torch.where(c[:,:,30,None]>.5,q-c[:,:,9,None]*torch.clamp(q-c[:,:,8,None],min=0),cash)
    pack_cost=(world['pack_counts'].double()*torch.stack((c[:,:,12],c[:,:,14]),dim=-1)[:,:,None,:]).sum(dim=-1)
    cash=torch.where(c[:,:,31,None]>.5,pack_cost,cash)
    immediate=cash*prices[:,:,None]+c[:,:,1,None]*scale[:,:,None]*(q>0)
    immediate+=c[:,:,2,None]*prices[:,:,None]*after+c[:,:,3,None]*scale[:,:,None]*short
    grid=world['base_values'].shape[-1];x=torch.clamp(after/.5,0,grid-1)
    lo=torch.floor(x).long();hi=(lo+1).clamp(max=grid-1);fraction=x-lo
    baseline=world['base_values'].double()
    lower=torch.gather(baseline,3,lo[:,:,None,:].expand(b,j,3,a))
    upper=torch.gather(baseline,3,hi[:,:,None,:].expand(b,j,3,a))
    interpolated=lower*(1-fraction[:,:,None,:])+upper*fraction[:,:,None,:]
    transition=world['transition'].double();transition=transition/transition.sum(dim=-1,keepdim=True)
    future=(interpolated*transition[row,price][:,None,:,None]).sum(dim=2)*scale[:,:,None]
    return dict(cost=immediate,feasible=feasible,after=after,short=short,
        base_q=immediate+world['beta'].double()[:,None,None]*future,quantities=q)


class BasketFeatures(nn.Module):
    def __init__(self,width=64):
        super().__init__();self.width=width
        self.item=nn.Sequential(nn.Linear(40,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.global_net=nn.Sequential(nn.Linear(3*width+5,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())

    def forward(self,world,stock,price,owner=None):
        if owner is None:owner=torch.arange(len(stock),device=stock.device)
        context=world['context'][owner];b,j,_=context.shape
        normalized=normalize_context(context.reshape(-1,32)).reshape(b,j,32)
        coverage=stock/context[:,:,4]
        state=torch.stack((stock/context[:,:,5],coverage/(1+coverage),torch.sin(2*torch.pi*coverage),torch.cos(2*torch.pi*coverage)),dim=-1)
        regime=torch.nn.functional.one_hot(price,3).to(stock.dtype)[:,None,:].expand(b,j,3)
        money=world['money'][owner];mean_money=money.mean(dim=1)
        relative_money=(money/mean_money[:,None])[:,:,None]
        encoded=self.item(torch.cat((normalized,state,regime,relative_money),dim=-1))
        global_params=torch.stack((world['shared'][owner]/mean_money,torch.log(world['sigma'][owner]/mean_money),
            torch.full_like(mean_money,j/24),torch.min(coverage,dim=1).values/(1+torch.min(coverage,dim=1).values),
            stock.sum(dim=1)/context[:,:,5].sum(dim=1)),dim=-1)
        pooled=torch.cat((encoded.mean(dim=1),encoded.min(dim=1).values,encoded.max(dim=1).values,global_params),dim=-1)
        return encoded,self.global_net(pooled)


class BasketValue(nn.Module):
    def __init__(self,width=64):
        super().__init__();self.features=BasketFeatures(width);self.head=nn.Linear(width,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def component(self,world,stock,price,owner):
        _,encoded=self.features(world,stock,price,owner);return self.head(encoded).squeeze(-1)

    def forward(self,world,stock,price,owner=None):
        if owner is None:owner=torch.arange(len(stock),device=stock.device)
        b,j=stock.shape;values=world['base_values'][owner].double();grid=values.shape[-1]
        x=torch.clamp(stock.double()/.5,0,grid-1);lo=x.floor().long();hi=(lo+1).clamp(max=grid-1);fraction=x-lo
        selected=values[torch.arange(b,device=stock.device)[:,None],torch.arange(j,device=stock.device)[None,:],price[:,None]]
        base=((torch.gather(selected,2,lo[:,:,None])[:,:,0]*(1-fraction)+torch.gather(selected,2,hi[:,:,None])[:,:,0]*fraction)*world['money'][owner]).sum(dim=1)
        # Shared-cost effects vanish exactly at K=0; product values then add.
        correction=self.component(world,stock,price,owner)
        reference=self.component(world,torch.zeros_like(stock),torch.zeros_like(price),owner)
        coverage=stock/world['context'][owner,:,4];holding=world['context'][owner,:,2]
        c=world['context'][owner,:,4];prices=world['money'][owner]
        clock=torch.sqrt(torch.clamp(2*world['shared'][owner]/(holding*prices*c).sum(dim=1),min=1))
        prior=-world['shared'][owner]*coverage.min(dim=1).values/clock
        return base+prior.double()+world['shared'][owner].double()*(correction-reference).double()


class TripPolicy(nn.Module):
    def __init__(self,width=64,plans=4):
        super().__init__();self.features=BasketFeatures(width);self.plans=plans
        self.action=nn.Sequential(nn.Linear(2*width+5,width),nn.Tanh(),nn.Linear(width,plans))
        self.mixture=nn.Linear(width,plans);self.trip=nn.Linear(width,1)
        nn.init.normal_(self.action[-1].weight,std=.001);nn.init.zeros_(self.action[-1].bias)
        nn.init.zeros_(self.trip.weight);nn.init.zeros_(self.trip.bias)

    def distribution(self,world,stock,price):
        local=local_economics(world,stock,price);encoded,global_state=self.features(world,stock,price)
        b,j,a=local['quantities'].shape;cap=world['context'][:,:,5];usage=world['context'][:,:,4]
        scale=world['money'];sigma=world['sigma'].double()
        action_features=torch.stack((local['quantities']/cap[:,:,None],local['after']/cap[:,:,None],
            local['short']/usage[:,:,None],local['cost']/scale[:,:,None]/cap[:,:,None],
            (local['base_q']-local['base_q'][:,:,0:1])/scale[:,:,None]/cap[:,:,None]),dim=-1).float()
        joined=torch.cat((encoded[:,:,None,:].expand(b,j,a,-1),global_state[:,None,None,:].expand(b,j,a,-1),action_features),dim=-1)
        residual=self.action(joined).permute(0,3,1,2).double()*world['shared'].double()[:,None,None,None]
        logits=(-local['base_q'][:,None,:,:]+residual)/sigma[:,None,None,None]
        logits=logits.masked_fill(~local['feasible'][:,None,:,:],-torch.inf)
        # Each plan is a product of normalized local distributions. Without
        # this normalization, arbitrary action-independent score offsets change
        # mixture weights and collapse plans at low economic noise.
        logits=logits-torch.logsumexp(logits,dim=-1,keepdim=True)
        zero=logits[:,:,:,0];logweights=torch.log_softmax(self.mixture(global_state).double(),dim=-1)+zero.sum(dim=-1)
        logweights=logweights-torch.logsumexp(logweights,dim=-1,keepdim=True)
        logits=logits-zero[:,:,:,None]
        z=torch.logsumexp(logits,dim=-1);positive=safe_logsumexp(logits[:,:,:,1:],dim=-1)
        # First-positive decomposition avoids subtracting two nearly equal partitions.
        suffix=torch.flip(torch.cumsum(torch.flip(z,dims=(-1,)),dim=-1),dims=(-1,))-z
        first=positive+suffix;nonempty=safe_logsumexp(first,dim=-1)
        trip_adjust=self.trip(global_state).double()[:,0]*world['shared'].double()/sigma
        nonempty_score=safe_logsumexp(logweights+nonempty,dim=-1)-world['shared'].double()/sigma+trip_adjust
        logz=torch.nn.functional.softplus(nonempty_score)
        return dict(logits=logits,logweights=logweights,first=first,nonempty=nonempty,nonempty_score=nonempty_score,
            logz=logz,charge=-world['shared'].double()/sigma+trip_adjust,local=local)

    def log_prob(self,distribution,actions):
        # actions can be [A,J] for exact enumeration or [B,J] for one sample/state.
        logits=distribution['logits'];b,l,j,a=logits.shape
        if actions.ndim==2 and actions.shape[0]==b:
            selected=torch.gather(logits,3,actions[:,None,:,None].expand(b,l,j,1))[:,:,:,0].sum(dim=-1)
            energy=torch.logsumexp(distribution['logweights']+selected,dim=1)
            return energy+(actions>0).any(dim=1)*distribution['charge']-distribution['logz']
        if actions.ndim!=3:actions=actions[None,:,:].expand(b,-1,-1)
        columns=[]
        for item in range(j):columns.append(torch.gather(logits[:,:,item,:],2,actions[:,:,item][:,None,:].expand(b,l,-1)))
        selected=torch.stack(columns,dim=-1).sum(dim=-1)
        energy=safe_logsumexp(distribution['logweights'][:,:,None]+selected,dim=1)
        return energy+(actions>0).any(dim=-1)*distribution['charge'][:,None]-distribution['logz'][:,None]

    def sample(self,distribution):
        logits=distribution['logits'];b,l,j,a=logits.shape;device=logits.device
        trip=torch.rand(b,device=device)<torch.sigmoid(distribution['nonempty_score'])
        component_logits=distribution['logweights']+distribution['nonempty'];possible=torch.isfinite(component_logits).any(dim=1)
        component_logits=torch.where(possible[:,None],component_logits,torch.zeros_like(component_logits))
        component=torch.distributions.Categorical(logits=component_logits).sample();row=torch.arange(b,device=device)
        first_logits=distribution['first'][row,component];first_logits=torch.where(possible[:,None],first_logits,torch.zeros_like(first_logits))
        first=torch.distributions.Categorical(logits=first_logits).sample();selected=logits[row,component]
        output=[]
        for item in range(j):
            ordinary=torch.distributions.Categorical(logits=selected[:,item,:]).sample()
            forced=selected[:,item,:].clone();forced[:,0]=-torch.inf
            has_positive=torch.isfinite(forced).any(dim=1);forced[~has_positive,0]=0
            positive=torch.distributions.Categorical(logits=forced).sample()
            action=torch.where(first==item,positive,ordinary);action=torch.where((first>item)|~trip,torch.zeros_like(action),action)
            output.append(action)
        actions=torch.stack(output,dim=1)
        return actions,self.log_prob(distribution,actions)


def joint_actions(world):
    n=world['quantities'].shape[1];a=world['quantities'].shape[2]
    return torch.cartesian_prod(*(torch.arange(a,device=world['quantities'].device) for _ in range(n))).reshape(-1,n)


def joint_transition(world,stock,price,actions):
    local=local_economics(world,stock,price);b,j,_=world['quantities'].shape
    if actions.ndim==2:actions=actions[None,:,:].expand(b,-1,-1)
    costs=[];after=[];valid=[]
    for item in range(j):
        ids=actions[:,:,item];costs.append(torch.gather(local['cost'][:,item,:],1,ids))
        after.append(torch.gather(local['after'][:,item,:],1,ids));valid.append(torch.gather(local['feasible'][:,item,:],1,ids))
    cost=torch.stack(costs,dim=-1).sum(dim=-1)+world['shared'][:,None]*(actions>0).any(dim=-1)
    return cost,torch.stack(after,dim=-1).float(),torch.stack(valid,dim=-1).all(dim=-1)
