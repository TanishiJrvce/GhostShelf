"""Optional first/second-runout extension; exact ordered-witness partition.

Kept separate from the active first-runout experiment. First and second
products are ordered lexicographically by (cover, product index), so ties
have one witness. All other products lie after the second witness.
"""
import phase4_runtime
import torch
from torch import nn
from phase4_runout_actor import RunoutPolicy,local_economics
from phase4_basket import safe_logsumexp


class RunoutTwoPolicy(RunoutPolicy):
    version='continuous_two_runouts_v1'
    def __init__(self,width=64):
        super().__init__(width);self.head=nn.Sequential(nn.Linear(width+8,width),nn.Tanh(),nn.Linear(width,1)).double()
        nn.init.normal_(self.head[-1].weight,std=.001);nn.init.zeros_(self.head[-1].bias)

    def upgrade(self,state):
        result=self.state_dict()
        for key,value in state.items():
            if key=='head.0.weight':
                out=torch.zeros_like(result[key]);out[:,:self.width+4]=value;result[key]=out
            elif value.shape==result[key].shape:result[key]=value
            else:raise RuntimeError('Unexpected two-runout upgrade shape: '+key)
        self.load_state_dict(result)

    def coupling_two(self,features,first,second,gate):
        shape=first.shape;b=len(first);x=first.reshape(b,-1);y=second.reshape(b,-1)
        def physical(t):return torch.stack((torch.log1p(t),t/(1+t),torch.sin(2*torch.pi*t),torch.cos(2*torch.pi*t)),-1)
        context=features[:,None].expand(b,x.shape[1],-1).double()
        score=self.head(torch.cat((context,physical(x),physical(y)),-1))[:,:,0]
        anchor=self.head(torch.cat((features.double(),physical(torch.zeros(b,device=x.device,dtype=x.dtype)),physical(torch.zeros(b,device=x.device,dtype=x.dtype))),-1))[:,0]
        return ((score-anchor[:,None])*gate[:,None]).reshape(shape)

    def distribution(self,w,stock,price,**unused):
        local=local_economics(w,stock,price);b,j,a=local['quantities'].shape
        if j<2:raise ValueError('Two-runout coupling requires at least two products.')
        sigma=w['sigma'].double();k=w['shared'].double()/sigma;gate=k/(1+k)
        logw=(-local['base_q']/sigma[:,None,None]).masked_fill(~local['feasible'],-torch.inf)
        logw=logw-torch.logsumexp(logw,-1,keepdim=True)
        cover=(stock.double()[:,:,None]+local['quantities'])/w['context'][:,:,4,None].double()
        threshold=cover.reshape(b,-1);t=j*a;owner=torch.arange(j,device=stock.device).repeat_interleave(a)
        ordered,indices=cover.sort(dim=-1,stable=True);weights=torch.gather(logw,2,indices)
        tails=torch.stack([safe_logsumexp(weights[:,:,i:],-1) for i in range(a)],-1)
        tails=torch.cat((tails,torch.full_like(tails[:,:,:1],-torch.inf)),-1)
        query=threshold[:,None].expand(b,j,t).contiguous()
        ge=torch.gather(tails,2,torch.searchsorted(ordered.contiguous(),query,right=False))
        gt=torch.gather(tails,2,torch.searchsorted(ordered.contiguous(),query,right=True))
        survival=torch.where(torch.arange(j,device=stock.device)[None,:,None]<owner[None,None,:],gt,ge)
        finite=torch.isfinite(survival);safe=torch.where(finite,survival,0)
        summed=safe.sum(1);zeros=(~finite).sum(1)
        event=torch.arange(t,device=stock.device)
        second=safe[:,owner,event];second_zero=(~finite)[:,owner,event]
        first=safe[:,owner,:];first_zero=(~finite)[:,owner,:]
        others=summed[:,None,:]-first-second[:,None,:]
        possible=(zeros[:,None,:]-first_zero.long()-second_zero[:,None,:].long())==0
        before=(threshold[:,:,None]<threshold[:,None,:])|((threshold[:,:,None]==threshold[:,None,:])&(owner[:,None]<owner[None,:])[None])
        possible=possible&before&(owner[:,None]!=owner[None,:])[None]
        mass=(logw.reshape(b,t)[:,:,None]+logw.reshape(b,t)[:,None,:]+others).masked_fill(~possible,-torch.inf)
        features=self.features(w,stock,price,local)
        g=self.coupling_two(features,threshold[:,:,None].expand(b,t,t),threshold[:,None,:].expand(b,t,t),gate)
        witness=(mass-g).reshape(b,-1);logtotal=safe_logsumexp(witness,-1)
        empty_covers=cover[:,:,0].sort(-1).values
        empty=logw[:,:,0].sum(-1)-self.coupling_two(features,empty_covers[:,0],empty_covers[:,1],gate)
        small=logtotal+torch.log1p(torch.expm1(-k.clamp(max=.01))*(-torch.expm1((empty-logtotal).clamp(max=0))))
        logextra=torch.log(-torch.expm1(-k.clamp(min=.01)));large=torch.logaddexp(logtotal-k,empty+logextra)
        return dict(logw=logw,cover=cover,feasible=local['feasible'],features=features,gate=gate,k=k,witness=witness,g=g.reshape(b,-1),
            logtotal=logtotal,empty=empty,logextra=logextra,logz=torch.where(k<.01,small,large),local=local)

    def log_prob(self,d,actions):
        b,j,a=d['logw'].shape
        if actions.ndim==2:actions=actions[:,None] if len(actions)==b else actions[None].expand(b,-1,-1)
        logs=[];covers=[]
        for item in range(j):
            logs.append(torch.gather(d['logw'][:,item],1,actions[:,:,item]))
            covers.append(torch.gather(d['cover'][:,item],1,actions[:,:,item]))
        ordered=torch.stack(covers,-1).sort(dim=-1,stable=True).indices[:,:,:2]
        chosen=torch.gather(actions,2,ordered);events=ordered*a+chosen;t=j*a
        g=torch.gather(d['g'],1,events[:,:,0]*t+events[:,:,1])
        return torch.stack(logs,-1).sum(-1)-d['k'][:,None]*actions.gt(0).any(-1)-g-d['logz'][:,None]

    def sample(self,d,samples=1):
        b,j,a=d['logw'].shape;t=j*a;rows=torch.arange(b,device=d['logw'].device).repeat_interleave(samples)
        event=torch.distributions.Categorical(logits=d['witness']).sample((samples,)).T.reshape(-1)
        e1=event//t;e2=event%t;owner1=e1//a;owner2=e2//a;choice1=e1%a;choice2=e2%a
        threshold=d['cover'][rows,owner2,choice2]
        probability=torch.where(d['k']>0,(d['empty']+d['logextra']-d['logz']).exp(),0)
        empty=torch.rand(len(rows),device=rows.device)<probability[rows];result=[]
        for item in range(j):
            cover=d['cover'][rows,item];allowed=torch.where((item<owner2)[:,None],cover>threshold[:,None],cover>=threshold[:,None])
            fixed=(owner1==item)|(owner2==item)
            weights=d['logw'][rows,item].masked_fill(~allowed,-torch.inf)
            weights=torch.where(fixed[:,None],d['logw'][rows,item],weights)
            action=torch.distributions.Categorical(logits=weights).sample()
            action=torch.where(owner1==item,choice1,action);action=torch.where(owner2==item,choice2,action)
            result.append(torch.where(empty,torch.zeros_like(action),action))
        out=torch.stack(result,-1).reshape(b,samples,j);return out[:,0] if samples==1 else out
