"""Smooth neural value approximation with differentiable economic policy refinement."""
from phase4_runtime import ROOT
import torch
from torch import nn


def normalize_context(c):
    values=[torch.log1p(c[:,0]),c[:,1],torch.log1p(50*c[:,2])/4,c[:,3]/20,c[:,4]/4,c[:,5]/12,
        torch.log(c[:,6])/4,c[:,7],c[:,8]/c[:,5],c[:,9],c[:,10]/c[:,5],c[:,11]/c[:,5],c[:,12]/4,c[:,13]/c[:,5],c[:,14]/4]
    return torch.cat((torch.stack(values,dim=1),c[:,15:]),dim=1)


class SingleValue(nn.Module):
    architecture_version=2
    def __init__(self,width=96):
        super().__init__();self.width=width
        self.net=nn.Sequential(nn.Linear(41,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))

    def forward(self,context,stocks):
        b,s=stocks.shape;r=3
        common=normalize_context(context)[:,None,None,:].expand(b,r,s,-1)
        normalized=stocks/context[:,5,None]
        coverage=stocks/context[:,4,None]
        stock_features=torch.stack((normalized,(stocks-context[:,4,None])/context[:,5,None],coverage/(1+coverage),
            torch.sin(2*torch.pi*coverage),torch.cos(2*torch.pi*coverage)),dim=-1)
        c=context.double();prices=c[:,15:18];usage=c[:,4,None];holding=c[:,2,None];fixed=(c[:,0]+c[:,1])[:,None]
        eoq=torch.sqrt(torch.clamp(2*fixed*usage/(holding*prices),min=1e-12))
        eoq=torch.minimum(c[:,5,None],torch.maximum(usage,eoq))
        stock_to_cycle=stocks[:,None,:].double()/(eoq[:,:,None]+stocks[:,None,:].double()+1e-12)
        identity=torch.eye(3,device=stocks.device,dtype=stocks.dtype)[None,:,None,:].expand(b,r,s,-1)
        features=torch.cat((common,stock_features[:,None,:,:].expand(b,r,s,-1),stock_to_cycle[:,:,:,None].float(),identity),dim=-1)
        residual=self.net(features).squeeze(-1)*context[:,5,None,None]
        # Continuous EOQ supplies the smooth replacement-value/holding baseline;
        # the network learns discreteness, menu and price-expectation corrections.
        overhead=fixed*usage/eoq+holding*prices*(eoq-usage)/2
        weekly=prices*usage+overhead
        transition=c[:,18:27].reshape(-1,3,3);transition=transition/transition.sum(dim=-1,keepdim=True)
        present=torch.linalg.solve(torch.eye(3,device=stocks.device,dtype=torch.float64)[None,:,:]-c[:,7,None,None]*transition,weekly[:,:,None])[:,:,0]
        x=stocks[:,None,:].double()
        baseline=present[:,:,None]-prices[:,:,None]*x+holding[:,:,None]*prices[:,:,None]*x*x/(2*usage[:,:,None])
        baseline-=((fixed/eoq+holding*prices*eoq/(2*usage))[:,:,None])*x
        value=residual.double()+baseline
        return value-value[:,0:1,0:1]


def tensors(arrays,device='cpu'):
    return {key:torch.as_tensor(value,device=device) for key,value in arrays.items()}


def economics(batch,grid_size=None):
    c=batch['context'].double();stock=batch['stocks'].double();q=batch['quantities'].double()
    available=stock[:,:,None]+q[:,None,:];valid=batch['state_valid'][:,:,None]&batch['action_valid'][:,None,:]&(available<=c[:,5,None,None]+1e-8)
    # Padded states have a harmless dummy skip, while all genuine states retain
    # exactly their storage-feasible actions.
    valid=valid.clone();valid[:,:,0]|=~batch['state_valid']
    after=torch.clamp(available-c[:,4,None,None],min=0);short=torch.clamp(c[:,4,None,None]-available,min=0)
    after=torch.where(valid,after,torch.zeros_like(after))
    sigma=c[:,6];price=c[:,15:18];transition=c[:,18:27].reshape(-1,3,3)
    transition=transition/transition.sum(dim=-1,keepdim=True)
    cash=q.clone()
    all_unit=c[:,29]>.5;incremental=c[:,30]>.5;pack=c[:,31]>.5
    cash=torch.where(all_unit[:,None],q*(1-c[:,9,None]*(q>=c[:,8,None])),cash)
    cash=torch.where(incremental[:,None],q-c[:,9,None]*torch.clamp(q-c[:,8,None],min=0),cash)
    pack_cost=(batch['pack_counts'].double()*torch.stack((c[:,12],c[:,14]),dim=1)[:,None,:]).sum(dim=-1)
    cash=torch.where(pack[:,None],pack_cost,cash)
    fixed=(c[:,0]+c[:,1])[:,None]*(q>0)
    cost=price[:,:,None,None]*cash[:,None,None,:]+fixed[:,None,None,:]
    cost=cost+c[:,2,None,None,None]*price[:,:,None,None]*after[:,None,:,:]+c[:,3,None,None,None]*short[:,None,:,:]
    # Linear grid interpolation gives gradients for off-grid consumption inputs;
    # at training grid points this is exactly the reference transition.
    grid_size=grid_size or stock.shape[1]
    quantum=.5;index=after/quantum;lower=torch.floor(index).long().clamp(0,grid_size-1)
    upper=(lower+1).clamp(max=grid_size-1);fraction=index-lower.double()
    fraction=torch.where(upper==lower,torch.zeros_like(fraction),fraction)
    return dict(cost=cost,valid=valid,next_low=lower,next_high=upper,fraction=fraction,
        transition=transition,sigma=sigma,beta=c[:,7],state_valid=batch['state_valid'])


def expected_next(value,model):
    b,r,_=value.shape;indices=model['next_low'];s=indices.shape[1];a=indices.shape[-1]
    low=torch.gather(value,2,indices.reshape(b,1,-1).expand(b,r,-1)).reshape(b,r,s,a)
    high=torch.gather(value,2,model['next_high'].reshape(b,1,-1).expand(b,r,-1)).reshape(b,r,s,a)
    interpolated=low*(1-model['fraction'][:,None,:,:])+high*model['fraction'][:,None,:,:]
    return torch.einsum('brt,btsa->brsa',model['transition'],interpolated)


def policy_from_value(value,model):
    q=model['cost']+model['beta'][:,None,None,None]*expected_next(value,model)
    logits=(-q/model['sigma'][:,None,None,None]).masked_fill(~model['valid'][:,None,:,:],-torch.inf)
    logits=logits-logits.max(dim=-1,keepdim=True).values
    logs=logits-torch.logsumexp(logits,dim=-1,keepdim=True)
    return logs.exp(),logs


def evaluate_policy(policy,logs,model):
    b,r,s,a=policy.shape
    low=model['next_low'][:,None,:,:].expand(b,r,s,a);high=model['next_high'][:,None,:,:].expand(b,r,s,a)
    kernel=torch.zeros((b,r,s,s),device=policy.device,dtype=policy.dtype)
    kernel=kernel.scatter_add(-1,low,policy*(1-model['fraction'][:,None,:,:]))
    kernel=kernel.scatter_add(-1,high,policy*model['fraction'][:,None,:,:])
    full=torch.einsum('brij,brt->britj',kernel,model['transition']).reshape(b,r*s,r*s)
    clean_logs=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
    immediate=(policy*(model['cost']+model['sigma'][:,None,None,None]*clean_logs)).sum(dim=-1).reshape(b,r*s)
    value=torch.linalg.solve(torch.eye(r*s,device=policy.device,dtype=policy.dtype)[None,:,:]-model['beta'][:,None,None]*full,immediate[:,:,None])[:,:,0].reshape(b,r,s)
    return value-value[:,0:1,0:1]


def surrogate_policy(network,batch,refinements=0):
    model=economics(batch);value=network(batch['context'],batch['stocks']).double()
    for _ in range(refinements):
        policy,logs=policy_from_value(value,model);value=evaluate_policy(policy,logs,model)
    policy,logs=policy_from_value(value,model)
    return policy,logs,value
