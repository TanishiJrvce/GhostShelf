"""Runout actor with product-specific phi(own cover, earliest cover).

At each candidate minimum t, product weights factor after tilting by phi.
The first product attaining t witnesses the minimum, so tied runouts are
partitioned without overlap. Work is linear in products PER threshold; total
work also depends on distinct runout support and local menu size. No basket
enumeration occurs in normalization, observed-basket scoring or sampling.
"""
import torch
from torch import nn
from phase4_history_runout_base import RunoutPolicy,local_economics,safe_logsumexp
from phase4_single import normalize_context


class RunoutProductPolicy(RunoutPolicy):
    version='runout_product_sigma_v1'

    def __init__(self,width=64):
        super().__init__(width)
        self.phi=nn.Sequential(nn.Linear(width+32+8,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        # Zero phi makes warm start reproduce the preserved earliest actor.
        nn.init.zeros_(self.phi[-1].weight);nn.init.zeros_(self.phi[-1].bias)

    @staticmethod
    def cover_features(h):
        return torch.stack((torch.log1p(h),h/(1+h),torch.sin(2*torch.pi*h),torch.cos(2*torch.pi*h)),-1).float()

    def phi_grid(self,features,context,cover,threshold,gate):
        b,j,a=cover.shape;m=threshold.shape[1]
        x=torch.cat((features[:,None,None,None].expand(b,j,m,a,self.width),
            context[:,:,None,None].expand(b,j,m,a,32),
            self.cover_features(cover)[:,:,None].expand(b,j,m,a,4),
            self.cover_features(threshold)[:,None,:,None].expand(b,j,m,a,4)),-1)
        return self.phi(x).squeeze(-1).double()*gate[:,None,None,None]

    def phi_selected(self,features,context,cover,threshold,gate):
        # cover [B,J,P], threshold [B,P]; physical identities only.
        b,j,p=cover.shape
        x=torch.cat((features[:,None,None].expand(b,j,p,self.width),context[:,:,None].expand(b,j,p,32),
            self.cover_features(cover),self.cover_features(threshold)[:,None].expand(b,j,p,4)),-1)
        return self.phi(x).squeeze(-1).double()*gate[:,None,None]

    def distribution(self,w,stock,price,**unused):
        local=local_economics(w,stock,price);k=w['shared'].double()/w['sigma'].double();gate=k/(1+k)
        logw=torch.log_softmax((-local['base_q']/w['sigma'].double()[:,None,None]).masked_fill(~local['feasible'],-torch.inf),-1)
        cover=(stock.double()[:,:,None]+local['quantities'])/w['context'][:,:,4,None].double()
        b,j,a=cover.shape;thresholds=cover.reshape(b,j*a);features=self.features(w,stock,price,local)
        context=normalize_context(w['context'].reshape(-1,32)).reshape(b,j,32)
        events=torch.arange(j*a,device=cover.device);terms=[]
        for event in events.split(16):
            owner=event//a;choice=event%a;t=thresholds[:,event]
            tilted=logw[:,:,None]-self.phi_grid(features,context,cover,t,gate)
            product=torch.arange(j,device=cover.device)[None,:,None,None]
            allowed=torch.where(product<owner[None,None,:,None],cover[:,:,None]>t[:,None,:,None],cover[:,:,None]>=t[:,None,:,None])
            allowed=torch.where(product==owner[None,None,:,None],torch.arange(a,device=cover.device)[None,None,None]==choice[None,None,:,None],allowed)
            mass=safe_logsumexp(tilted.masked_fill(~allowed,-torch.inf),-1).sum(1)
            terms.append(mass-self.coupling(features,t,gate))
        witness=torch.cat(terms,-1);total=safe_logsumexp(witness,-1)
        empty_h=cover[:,:,0].min(-1).values
        empty=logw[:,:,0].sum(-1)-self.coupling(features,empty_h,gate)
        empty=empty-self.phi_selected(features,context,cover[:,:,:1],empty_h[:,None],gate).sum((1,2))
        small=total+torch.log1p(torch.expm1(-k.clamp(max=.01))*(-torch.expm1((empty-total).clamp(max=0))))
        extra=torch.log(-torch.expm1(-k.clamp(min=.01)))
        large=torch.logaddexp(total-k,empty+extra);logz=torch.where(k<.01,small,large)
        if not bool(torch.isfinite(logz).all()):raise RuntimeError('Product-runout normalizer is nonfinite.')
        return dict(logw=logw,cover=cover,features=features,context=context,gate=gate,k=k,
            witness=witness,logtotal=total,empty=empty,logextra=extra,logz=logz,local=local)

    def log_prob(self,d,actions):
        b,j,a=d['logw'].shape
        if actions.ndim==2:actions=actions[:,None] if len(actions)==b else actions[None].expand(b,-1,-1)
        logs=[];covers=[]
        for i in range(j):
            logs.append(torch.gather(d['logw'][:,i],1,actions[:,:,i]));covers.append(torch.gather(d['cover'][:,i],1,actions[:,:,i]))
        cover=torch.stack(covers,1);minimum=cover.min(1).values
        energy=torch.stack(logs,-1).sum(-1)-d['k'][:,None]*actions.gt(0).any(-1)
        energy=energy-self.coupling(d['features'],minimum,d['gate'])
        energy=energy-self.phi_selected(d['features'],d['context'],cover,minimum,d['gate']).sum(1)
        return energy-d['logz'][:,None]

    def sample(self,d,samples=1):
        b,j,a=d['logw'].shape;rows=torch.arange(b,device=d['logw'].device).repeat_interleave(samples)
        event=torch.distributions.Categorical(logits=d['witness']).sample((samples,)).T.reshape(-1)
        owner=event//a;chosen=event%a;threshold=d['cover'][rows,owner,chosen]
        prob=torch.where(d['k']>0,(d['empty']+d['logextra']-d['logz']).exp(),torch.zeros_like(d['k']))
        empty=torch.rand(len(rows),device=rows.device)<prob[rows]
        phi=self.phi_grid(d['features'][rows],d['context'][rows],d['cover'][rows],threshold[:,None],d['gate'][rows])[:,:,0]
        result=[]
        for i in range(j):
            cover=d['cover'][rows,i];allowed=torch.where((i<owner)[:,None],cover>threshold[:,None],cover>=threshold[:,None])
            logs=d['logw'][rows,i]-phi[:,i]
            logs=torch.where((owner==i)[:,None],logs,logs.masked_fill(~allowed,-torch.inf))
            ids=torch.distributions.Categorical(logits=logs).sample();ids=torch.where(owner==i,chosen,ids)
            result.append(torch.where(empty,torch.zeros_like(ids),ids))
        output=torch.stack(result,-1).reshape(b,samples,j)
        return output[:,0] if samples==1 else output

    def log_physical_prob(self,d,quantities):
        """Marginalize equivalent pack compositions without basket enumeration."""
        match=d['local']['quantities']==quantities[:,:,None]
        own=safe_logsumexp(d['logw'].masked_fill(~match,-torch.inf),-1)
        representative=match.long().argmax(-1)
        cover=torch.gather(d['cover'],2,representative[:,:,None]).squeeze(-1)
        minimum=cover.min(-1).values
        phi=self.phi_selected(d['features'],d['context'],cover[:,:,None],minimum[:,None],d['gate']).sum((1,2))
        return own.sum(-1)-d['k']*quantities.gt(0).any(-1)-self.coupling(d['features'],minimum,d['gate'])-phi-d['logz']
