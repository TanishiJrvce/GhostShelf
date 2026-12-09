"""Continuous earliest-runout coupling with an exact finite-menu partition.

Witness j is the first product attaining the minimum cover. Products before
j have strictly greater cover; products after j have at least that cover.
This positive decomposition handles ties without subtracting close products.
No Cartesian basket is built at inference. With continuous support M<=J*A,
this vectorized implementation uses O(J*M) memory, not O(A**J).
"""
import phase4_runtime
import torch
from torch import nn
from phase4_basket import safe_logsumexp
from phase4_menu_economics import local_economics as complete_local
from phase4_basket import local_economics as simple_local
from phase4_single import normalize_context


def local_economics(w, stock, price):
    return complete_local(w, stock, price) if 'cash' in w else simple_local(w, stock, price)


def witness_masses(logw, cover, feasible):
    b,j,a=logw.shape; thresholds=cover.reshape(b,j*a)
    ordered,indices=cover.sort(dim=-1,stable=True)
    weights=torch.gather(logw.masked_fill(~feasible,-torch.inf),2,indices)
    tails=torch.stack([safe_logsumexp(weights[:,:,i:],-1) for i in range(a)],-1)
    tails=torch.cat((tails,torch.full_like(tails[:,:,:1],-torch.inf)),-1)
    query=thresholds[:,None].expand(b,j,j*a).contiguous()
    ge=torch.gather(tails,2,torch.searchsorted(ordered.contiguous(),query,right=False))
    gt=torch.gather(tails,2,torch.searchsorted(ordered.contiguous(),query,right=True))
    # Exclusive prefix/suffix sums avoid infinity minus infinity.
    before=torch.cat((torch.zeros_like(gt[:,:1]),gt[:,:-1].cumsum(1)),1)
    after=torch.cat((ge[:,1:].flip(1).cumsum(1).flip(1),torch.zeros_like(ge[:,:1])),1)
    owner=torch.arange(j,device=logw.device).repeat_interleave(a)
    event=torch.arange(j*a,device=logw.device)
    return logw.reshape(b,-1)+before[:,owner,event]+after[:,owner,event],thresholds


class RunoutPolicy(nn.Module):
    version='continuous_runout_v1'
    def __init__(self,width=64):
        super().__init__();self.width=width
        self.menu=nn.Sequential(nn.Linear(5,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh())
        self.item=nn.Sequential(nn.Linear(92,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.pool=nn.Sequential(nn.Linear(3*width+10,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.head=nn.Sequential(nn.Linear(width+4,width),nn.Tanh(),nn.Linear(width,1)).double()
        nn.init.normal_(self.head[-1].weight,std=.001);nn.init.zeros_(self.head[-1].bias)

    def features(self,w,stock,price,local):
        c=w['context'].float();b,j,_=c.shape;sigma=w['sigma'].double()
        cap=c[:,:,5];usage=c[:,:,4];money=w['money'];mean_money=money.mean(-1)
        normalized=normalize_context(c.reshape(-1,32)).reshape(b,j,32)
        cover=stock/usage
        state=torch.stack((stock/cap,cover/(1+cover),torch.log1p(cover)),-1).float()
        regime=torch.nn.functional.one_hot(price,3).float()[:,None].expand(b,j,3)
        logs=torch.log_softmax((-local['base_q']/sigma[:,None,None]).masked_fill(~local['feasible'],-torch.inf),-1)
        probability=logs.exp();entropy=-(probability*torch.where(torch.isfinite(logs),logs,0)).sum(-1)
        cost=(local['cost']-local['cost'][:,:,:1])/sigma[:,None,None]
        q=(local['base_q']-local['base_q'][:,:,:1])/sigma[:,None,None]
        tokens=torch.stack((local['quantities']/cap[:,:,None],local['after']/cap[:,:,None],
            torch.asinh(cost),torch.asinh(q),local['short']/usage[:,:,None]),-1).float()
        menu=self.menu(tokens);valid=local['feasible'];count=valid.sum(-1).clamp(min=1)
        pooled_menu=torch.cat(((menu*valid[:,:,:,None]).sum(2)/count[:,:,None],
            menu.masked_fill(~valid[:,:,:,None],torch.inf).min(2).values,
            menu.masked_fill(~valid[:,:,:,None],-torch.inf).max(2).values),-1)
        extra=torch.stack((1-probability[:,:,0],entropy/(1+entropy),
            (probability*local['quantities']).sum(-1)/cap,
            (probability*local['after']).sum(-1)/cap,torch.log1p(count.double())),-1).float()
        item=self.item(torch.cat((normalized,state,regime,(money/mean_money[:,None])[:,:,None],pooled_menu,extra),-1))
        transition=w['transition'].double();transition=transition/transition.sum(-1,keepdim=True)
        row=transition[torch.arange(b,device=stock.device),price]
        global_params=torch.cat((torch.log1p(w['shared'].double()/sigma)[:,None],
            torch.log(sigma/mean_money)[:,None],torch.full_like(sigma,j).log1p()[:,None],
            cover.min(-1).values[:,None]/(1+cover.min(-1).values[:,None]),row,regime[:,0]),-1).float()
        return self.pool(torch.cat((item.mean(1),item.min(1).values,item.max(1).values,global_params),-1))

    def coupling(self,features,h,gate):
        shape=h.shape;flat=h.reshape(len(h),-1)
        def raw(x):
            physical=torch.stack((torch.log1p(x),x/(1+x),torch.sin(2*torch.pi*x),torch.cos(2*torch.pi*x)),-1).double()
            context=features[:,None].expand(len(x),x.shape[1],-1)
            return self.head(torch.cat((context,physical),-1))[:,:,0].double()
        result=(raw(flat)-raw(torch.zeros_like(flat)))*gate[:,None]
        return result.reshape(shape)

    def distribution(self,w,stock,price,**unused):
        local=local_economics(w,stock,price);sigma=w['sigma'].double();k=w['shared'].double()/sigma
        logw=(-local['base_q']/sigma[:,None,None]).masked_fill(~local['feasible'],-torch.inf)
        # Normalize each product before products of weights are formed.
        logw=logw-torch.logsumexp(logw,-1,keepdim=True)
        cover=(stock.double()[:,:,None]+local['quantities'])/w['context'][:,:,4,None].double()
        masses,thresholds=witness_masses(logw,cover,local['feasible'])
        features=self.features(w,stock,price,local);gate=k/(1+k)
        g=self.coupling(features,thresholds,gate)
        logtotal=safe_logsumexp(masses-g,-1)
        empty_h=cover[:,:,0].min(-1).values
        empty=logw[:,:,0].sum(-1)-self.coupling(features,empty_h,gate)
        # Two equivalent forms: the small-k form retains the derivative at 0;
        # the log-sum form remains stable when k is large or empty is rare.
        small=logtotal+torch.log1p(torch.expm1(-k.clamp(max=.01))*(-torch.expm1((empty-logtotal).clamp(max=0))))
        safe_k=k.clamp(min=.01)
        logextra=torch.log(-torch.expm1(-safe_k))
        large=torch.logaddexp(logtotal-k,empty+logextra)
        logz=torch.where(k<.01,small,large)
        # Prevent the unused small branch evaluating log(0) at large k.
        if not torch.isfinite(logz).all():raise RuntimeError('Runout partition is nonfinite.')
        return dict(logw=logw,cover=cover,feasible=local['feasible'],features=features,gate=gate,k=k,
            witness=masses-g,g=g,logtotal=logtotal,empty=empty,logextra=logextra,logz=logz,local=local)

    def log_prob(self,d,actions):
        b,j,a=d['logw'].shape
        if actions.ndim==2:actions=actions[:,None,:] if len(actions)==b else actions[None].expand(b,-1,-1)
        logs=[];covers=[]
        for item in range(j):
            ids=actions[:,:,item];logs.append(torch.gather(d['logw'][:,item],1,ids));covers.append(torch.gather(d['cover'][:,item],1,ids))
        minimum=torch.stack(covers,-1).min(-1)
        chosen=torch.gather(actions,2,minimum.indices[:,:,None])[:,:,0]
        g=torch.gather(d['g'],1,minimum.indices*a+chosen)
        result=torch.stack(logs,-1).sum(-1)-d['k'][:,None]*actions.gt(0).any(-1)
        result=result-g-d['logz'][:,None]
        return result[:,:,0] if result.ndim==3 else result

    def sample(self,d,samples=1):
        b,j,a=d['logw'].shape;rows=torch.arange(b,device=d['logw'].device).repeat_interleave(samples)
        event=torch.distributions.Categorical(logits=d['witness']).sample((samples,)).T.reshape(-1)
        owner=event//a;chosen=event%a
        threshold=d['cover'][rows,owner,chosen]
        logempty_extra=d['empty']+d['logextra']-d['logz']
        prob=torch.where(d['k']>0,logempty_extra.exp(),torch.zeros_like(logempty_extra))
        extra_empty=torch.rand(len(rows),device=rows.device)<prob[rows]
        output=[]
        for item in range(j):
            cover=d['cover'][rows,item];allowed=torch.where((item<owner)[:,None],cover>threshold[:,None],cover>=threshold[:,None])
            weights=d['logw'][rows,item].masked_fill(~allowed,-torch.inf)
            # A witness fixes its own action, even when its strict mask is empty.
            weights=torch.where((owner==item)[:,None],d['logw'][rows,item],weights)
            action=torch.distributions.Categorical(logits=weights).sample()
            action=torch.where(owner==item,chosen,action)
            output.append(torch.where(extra_empty,torch.zeros_like(action),action))
        result=torch.stack(output,-1).reshape(b,samples,j)
        return result[:,0] if samples==1 else result
