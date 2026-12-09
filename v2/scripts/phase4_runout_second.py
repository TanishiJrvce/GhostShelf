"""Separate candidate: G(first,second cover)+sum phi(own,first cover).

Not used by the objective-only trainer. Positive category recurrences partition
the joint first/second order statistics, counting ties with multiplicity.
Work is linear in products PER support pair, not unconditional O(products).
"""
import torch
from torch import nn
from torch.nn.functional import pad
from phase4_runout_product import RunoutProductPolicy,local_economics,safe_logsumexp
from phase4_single import normalize_context


def add(*values):return safe_logsumexp(torch.stack(values,-1),-1)


def pair_mass(tilted,cover,first,second):
    """[B,J,P,A] local log weights ->[B,P] positive order-statistic masses."""
    zero=torch.zeros_like(first);off=torch.full_like(first,-torch.inf)
    a0,a1,a2,a3=zero,off,off,off
    c0,c1,c2=zero,off,off
    for item in range(cover.shape[1]):
        h=cover[:,item,None,:];w=tilted[:,item]
        low=safe_logsumexp(w.masked_fill(h!=first[:,:,None],-torch.inf),-1)
        mid=safe_logsumexp(w.masked_fill(h!=second[:,:,None],-torch.inf),-1)
        high=safe_logsumexp(w.masked_fill(h<=second[:,:,None],-torch.inf),-1)
        upper=add(mid,high)
        a0,a1,a2,a3=(a0+high,add(a1+high,a0+low),add(a2+upper,a0+mid),add(a3+upper,a1+mid,a2+low))
        # For equal thresholds, accept at least two occurrences of the min.
        c0,c1,c2=(c0+high,add(c1+high,c0+low),add(c2+add(high,low),c1+low))
    return torch.where(first==second,c2,a3)


class RunoutSecondPolicy(RunoutProductPolicy):
    version='runout_second_product_sigma_v1'

    def __init__(self,width=64):
        super().__init__(width)
        self.second=nn.Sequential(nn.Linear(width+8,width),nn.Tanh(),nn.Linear(width,1)).double()
        nn.init.zeros_(self.second[-1].weight);nn.init.zeros_(self.second[-1].bias)

    def coupling_second(self,features,first,second,gate):
        def raw(a,b):
            fa=torch.stack((torch.log1p(a),a/(1+a),torch.sin(2*torch.pi*a),torch.cos(2*torch.pi*a)),-1)
            fb=torch.stack((torch.log1p(b),b/(1+b),torch.sin(2*torch.pi*b),torch.cos(2*torch.pi*b)),-1)
            x=torch.cat((features[:,None].expand(len(a),a.shape[1],-1),fa,fb),-1).double()
            return self.second(x)[:,:,0]
        return self.coupling(features,first,gate)+(raw(first,second)-raw(torch.zeros_like(first),torch.zeros_like(second)))*gate[:,None]

    def distribution(self,w,stock,price,**unused):
        local=local_economics(w,stock,price);k=w['shared'].double()/w['sigma'].double();gate=k/(1+k)
        logw=torch.log_softmax((-local['base_q']/w['sigma'].double()[:,None,None]).masked_fill(~local['feasible'],-torch.inf),-1)
        cover=(stock.double()[:,:,None]+local['quantities'])/w['context'][:,:,4,None].double()
        b,j,a=cover.shape
        if j<2:raise ValueError('Second-runout basket requires at least2 products.')
        features=self.features(w,stock,price,local);context=normalize_context(w['context'].reshape(-1,32)).reshape(b,j,32)
        support=[]
        for row in range(b):
            x=cover[row][local['feasible'][row]].sort().values
            support.append(x[torch.cat((torch.ones(1,device=x.device,dtype=torch.bool),x[1:]!=x[:-1]))])
        size=max(len(v) for v in support);values=torch.stack([pad(v,(0,size-len(v))) for v in support])
        valid=torch.arange(size,device=cover.device)[None]<torch.tensor([len(v) for v in support],device=cover.device)[:,None]
        pair=torch.triu_indices(size,size,device=cover.device);first=values[:,pair[0]];second=values[:,pair[1]]
        possible=valid[:,pair[0]]&valid[:,pair[1]];terms=[]
        for ids in torch.arange(len(pair[0]),device=cover.device).split(16):
            lo=first[:,ids];hi=second[:,ids]
            tilted=logw[:,:,None]-self.phi_grid(features,context,cover,lo,gate)
            mass=pair_mass(tilted,cover,lo,hi)
            terms.append((mass-self.coupling_second(features,lo,hi,gate)).masked_fill(~possible[:,ids],-torch.inf))
        witness=torch.cat(terms,-1);total=safe_logsumexp(witness,-1)
        empty_cover=cover[:,:,0].sort(-1).values;lo=empty_cover[:,:1];hi=empty_cover[:,1:2]
        empty=logw[:,:,0].sum(-1)-self.coupling_second(features,lo,hi,gate)[:,0]
        empty=empty-self.phi_selected(features,context,cover[:,:,:1],lo,gate).sum((1,2))
        small=total+torch.log1p(torch.expm1(-k.clamp(max=.01))*(-torch.expm1((empty-total).clamp(max=0))))
        extra=torch.log(-torch.expm1(-k.clamp(min=.01)))
        logz=torch.where(k<.01,small,torch.logaddexp(total-k,empty+extra))
        if not bool(torch.isfinite(logz).all()):raise RuntimeError('Second-runout partition nonfinite.')
        return dict(logw=logw,cover=cover,features=features,context=context,gate=gate,k=k,witness=witness,
            first=first,second=second,empty=empty,logextra=extra,logz=logz,local=local,support_size=size,pair_count=len(pair[0]))

    def log_prob(self,d,actions):
        b,j,a=d['logw'].shape
        if actions.ndim==2:actions=actions[:,None] if len(actions)==b else actions[None].expand(b,-1,-1)
        logs=[];covers=[]
        for i in range(j):
            logs.append(torch.gather(d['logw'][:,i],1,actions[:,:,i]));covers.append(torch.gather(d['cover'][:,i],1,actions[:,:,i]))
        cover=torch.stack(covers,1);order=cover.sort(1).values;first=order[:,0];second=order[:,1]
        energy=torch.stack(logs,-1).sum(-1)-d['k'][:,None]*actions.gt(0).any(-1)
        energy=energy-self.coupling_second(d['features'],first,second,d['gate'])
        energy=energy-self.phi_selected(d['features'],d['context'],cover,first,d['gate']).sum(1)
        return energy-d['logz'][:,None]

    def log_physical_prob(self,d,quantities):
        match=d['local']['quantities']==quantities[:,:,None]
        own=safe_logsumexp(d['logw'].masked_fill(~match,-torch.inf),-1)
        representative=match.long().argmax(-1)
        cover=torch.gather(d['cover'],2,representative[:,:,None]).squeeze(-1)
        order=cover.sort(-1).values;first=order[:,:1];second=order[:,1:2]
        phi=self.phi_selected(d['features'],d['context'],cover[:,:,None],first,d['gate']).sum((1,2))
        return own.sum(-1)-d['k']*quantities.gt(0).any(-1)-self.coupling_second(d['features'],first,second,d['gate'])[:,0]-phi-d['logz']

    @torch.no_grad()
    def sample(self,d,samples=1):
        b,j,a=d['logw'].shape;rows=torch.arange(b,device=d['logw'].device).repeat_interleave(samples)
        event=torch.distributions.Categorical(logits=d['witness']).sample((samples,)).T.reshape(-1)
        lo=d['first'][rows,event];hi=d['second'][rows,event];equal=lo==hi;n=len(rows)
        tilted=d['logw'][rows]-self.phi_grid(d['features'][rows],d['context'][rows],d['cover'][rows],lo[:,None],d['gate'][rows])[:,:,0]
        cover=d['cover'][rows]
        # Category0=L,1=U,2=H. At a tie U is forbidden, L counts to2.
        category=torch.full_like(cover,-1,dtype=torch.long)
        category=torch.where(cover==lo[:,None,None],0,category)
        category=torch.where((~equal)[:,None,None]&(cover==hi[:,None,None]),1,category)
        category=torch.where(cover>hi[:,None,None],2,category)
        transition=torch.full((n,4,3),-1,device=rows.device,dtype=torch.long)
        for s in range(4):
            transition[:,s,2]=s
            transition[:,s,0]=torch.where(equal,torch.full_like(rows,min(s+1,2)),torch.full_like(rows,s+1 if s%2==0 else -1))
            transition[:,s,1]=torch.where(equal,torch.full_like(rows,-1),torch.full_like(rows,s|2))
        suffix=tilted.new_full((n,j+1,4),-torch.inf);final=torch.where(equal,2,3);suffix[torch.arange(n,device=rows.device),j,final]=0
        for i in reversed(range(j)):
            weights=torch.stack([safe_logsumexp(tilted[:,i].masked_fill(category[:,i]!=c,-torch.inf),-1) for c in range(3)],-1)
            for s in range(4):
                next_=transition[:,s];tail=torch.gather(suffix[:,i+1],1,next_.clamp(min=0)).masked_fill(next_<0,-torch.inf)
                suffix[:,i,s]=safe_logsumexp(weights+tail,-1)
        state=torch.zeros(n,device=rows.device,dtype=torch.long);result=[]
        for i in range(j):
            tr=transition[torch.arange(n,device=rows.device),state]
            next_=torch.gather(tr,1,category[:,i].clamp(min=0))
            tail=torch.gather(suffix[:,i+1],1,next_.clamp(min=0))
            logits=(tilted[:,i]+tail).masked_fill((category[:,i]<0)|(next_<0),-torch.inf)
            choice=torch.distributions.Categorical(logits=logits).sample();result.append(choice)
            state=torch.gather(next_,1,choice[:,None])[:,0]
        empty_probability=torch.where(d['k']>0,(d['empty']+d['logextra']-d['logz']).exp(),torch.zeros_like(d['k']))
        empty=torch.rand(n,device=rows.device)<empty_probability[rows]
        result=torch.where(empty[:,None],torch.zeros((n,j),device=rows.device,dtype=torch.long),torch.stack(result,-1)).reshape(b,samples,j)
        return result[:,0] if samples==1 else result
