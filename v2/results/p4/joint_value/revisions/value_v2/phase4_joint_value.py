"""Joint inventory continuation value with exact immediate-cost accounting.

Price transitions are exogenous to ordering. Adding a constant to every stock
value within a price regime changes no action odds. We exploit that gauge when
learning soft Bellman equations, avoiding ill-conditioned price-level offsets.
"""
import phase4_runtime
import torch
from torch import nn
from phase4_single import normalize_context
from phase4_basket import local_economics,joint_transition


def baseline_at(world,stock,price):
    b,j=stock.shape;v=world['base_values'].double();grid=v.shape[-1]
    row=torch.arange(b,device=stock.device)[:,None];item=torch.arange(j,device=stock.device)[None,:]
    selected=v[row,item,price[:,None]]
    x=stock.double()/.5;lo=x.floor().long().clamp(0,grid-1);hi=(lo+1).clamp(max=grid-1);fraction=x-lo
    fraction=torch.where(hi==lo,torch.zeros_like(fraction),fraction)
    lower=torch.gather(selected,2,lo[:,:,None])[:,:,0];upper=torch.gather(selected,2,hi[:,:,None])[:,:,0]
    value=lower*(1-fraction)+upper*fraction-selected[:,:,0]
    slope=(upper-lower)/.5
    return value,slope


class JointValue(nn.Module):
    """Permutation-invariant shared-trip value, conditional on all stocks."""
    version=2
    def __init__(self,width=96):
        super().__init__();self.width=width
        self.item=nn.Sequential(nn.Linear(45,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.pool=nn.Sequential(nn.Linear(3*width+5,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        nn.init.zeros_(self.pool[-1].weight);nn.init.zeros_(self.pool[-1].bias)
        # Integer/case purchases and deterministic usage create long-lived
        # stock phases. Their value is a discounted flow, unlike the bounded
        # one-cycle stock bias. Separate scales prevent a rare phase-changing
        # shortage from becoming an ill-conditioned generic residual fit.
        self.phase_item=nn.Sequential(nn.Linear(42,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.phase_pool=nn.Sequential(nn.Linear(3*width+3,width),nn.Tanh(),nn.Linear(width,1))
        nn.init.zeros_(self.phase_pool[-1].weight);nn.init.zeros_(self.phase_pool[-1].bias)

    def correction(self,world,stock,price):
        c=world['context'];b,j=stock.shape;money=world['money'];mean_money=money.mean(-1)
        value,slope=baseline_at(world,stock,price)
        coverage=stock/c[:,:,4]
        features=torch.stack((stock/c[:,:,5],coverage/(1+coverage),torch.relu(c[:,:,4]-stock)/c[:,:,4],
            torch.sin(2*torch.pi*coverage),torch.cos(2*torch.pi*coverage),
            value.float()/c[:,:,5],slope.float()),-1)
        normalized=normalize_context(c.reshape(-1,32)).reshape(b,j,32)
        regime=torch.nn.functional.one_hot(price,3).float()[:,None,:].expand(b,j,3)
        monetary=torch.stack((money/mean_money[:,None],world['shared'][:,None]/money,world['sigma'][:,None]/money),-1)
        item=self.item(torch.cat((normalized,features,regime,monetary),-1))
        minimum=coverage.min(-1).values
        global_features=torch.stack((world['shared']/mean_money,torch.log(world['sigma']/mean_money),
            torch.full_like(mean_money,j/24),minimum/(1+minimum),stock.sum(-1)/c[:,:,5].sum(-1)),-1)
        encoded=torch.cat((item.mean(1),item.min(1).values,item.max(1).values,global_features),-1)
        learned=self.pool(encoded)[:,0]
        current_price=torch.gather(c[:,:,15:18],2,price[:,None,None].expand(b,j,1))[:,:,0]*money
        clock=torch.sqrt(torch.clamp(2*world['shared']/(c[:,:,2]*current_price*c[:,:,4]).sum(-1),min=1))
        physical_phase=torch.stack((torch.sin(2*torch.pi*stock.double()),torch.cos(2*torch.pi*stock.double()),
            torch.sin(2*torch.pi*stock.double()/c[:,:,10].double()),torch.cos(2*torch.pi*stock.double()/c[:,:,10].double())),-1).float()
        phase_item=self.phase_item(torch.cat((normalized,physical_phase,regime,monetary),-1))
        phase_global=global_features[:,:3]
        phase=self.phase_pool(torch.cat((phase_item.mean(1),phase_item.min(1).values,phase_item.max(1).values,phase_global),-1))[:,0]
        return learned-minimum/clock+phase/(1-world['beta'])

    def forward(self,world,stock,price):
        bias,_=baseline_at(world,stock,price)
        # Anchor separately within each exogenous price regime. The missing
        # regime constants never affect choices and need not be learned.
        correction=self.correction(world,stock,price)-self.correction(world,torch.zeros_like(stock),price)
        return (bias*world['money']).sum(-1)+world['shared'].double()*correction.double()


def table_value(critic,m):
    from phase4_basket import take_world
    w=m['expanded'];stock=m['stocks'];price=m['prices']
    base,_=baseline_at(w,stock,price)
    # A world has only three distinct zero-stock anchors. Evaluating that
    # same network once per stock row duplicated most of the neural work.
    anchor_world=take_world(m['world'],torch.zeros(3,device=stock.device,dtype=torch.long))
    anchor=critic.correction(anchor_world,torch.zeros((3,stock.shape[1]),device=stock.device),torch.arange(3,device=stock.device))
    value=(base*w['money']).sum(-1)+w['shared'].double()*(critic.correction(w,stock,price)-anchor[price]).double()
    return value.reshape(3,m['s'])


def soft_policy_from_table(m,value):
    p=m['world']['transition'][0].double();p=p/p.sum(-1,keepdim=True)
    if 'corners' in m:
        future=sum(value[:,index]*weight[None] for index,weight in zip(m['corners'],m['weights']))
    else:future=value[:,m['next']]
    q=m['cost']+m['world']['beta'][0].double()*torch.einsum('rt,tsa->rsa',p,future)
    logits=(-q/m['world']['sigma'][0].double()).masked_fill(~m['valid'],-torch.inf)
    logs=torch.log_softmax(logits,-1)
    return logs.exp(),logs,q


def bellman_objective(critic,m):
    value=table_value(critic,m);policy,logs,q=soft_policy_from_table(m,value)
    masked=(-q/m['world']['sigma'][0].double()).masked_fill(~m['valid'],-torch.inf)
    backup=-m['world']['sigma'][0].double()*torch.logsumexp(masked,-1)
    residual=backup-value
    centered=residual-residual.mean(-1,keepdim=True)
    loss=(centered/m['world']['sigma'][0].double()).square().mean()
    return loss,policy,dict(bellman_rms=float(centered.detach().square().mean().sqrt()),
        bellman_max=float(centered.detach().abs().max()))


def score_baskets(critic,world,stock,price,actions,chunk=2048):
    """One forward valuation of successor stocks; no policy/DP refinement."""
    from phase4_basket import take_world
    cost,after,valid=joint_transition(world,stock,price,actions)
    b,a,j=after.shape;owner=torch.arange(b,device=stock.device).repeat_interleave(a)
    future=torch.zeros((b*a,),device=stock.device,dtype=torch.float64)
    transition=world['transition'].double();transition=transition/transition.sum(-1,keepdim=True)
    for start in range(0,b*a,chunk):
        index=owner[start:start+chunk];w=take_world(world,index);s=after.reshape(-1,j)[start:start+chunk]
        part=torch.zeros(len(index),device=stock.device,dtype=torch.float64)
        for regime in range(3):
            r=torch.full((len(index),),regime,device=stock.device,dtype=torch.long)
            part=part+transition[index,price[index],regime]*critic(w,s,r)
        future[start:start+chunk]=part
    return cost+world['beta'][:,None]*future.reshape(b,a),valid
