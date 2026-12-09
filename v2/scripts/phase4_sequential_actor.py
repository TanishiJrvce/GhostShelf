"""Whole-basket autoregressive policy with an exact shared-charge baseline.

The baseline is independent single-product Q plus one K for a nonempty basket.
Its conditional probabilities are analytic. Learned dimensionless log scores
depend on all stock features and physical quantities in the selected prefix.
Pack composition/cash never enters the prefix: equivalent quantities retain
their exact expenditure odds through all subsequent choices. No joint action
enumeration is needed to sample or score an observed basket.
"""
import phase4_runtime
import torch
from torch import nn
from phase4_energy_actor import EnergyFeatures, local_economics
from phase4_basket import safe_logsumexp


class SequentialTripPolicy(nn.Module):
    version = 'sequential_sigma_v1'

    def __init__(self, width=96):
        super().__init__(); self.width=width
        self.features=EnergyFeatures(width)
        self.prefix=nn.Sequential(nn.Linear(width+3,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(3*width+3,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        nn.init.normal_(self.action[-1].weight,std=.001); nn.init.zeros_(self.action[-1].bias)

    def distribution(self,w,stock,price,**unused):
        if not bool(torch.isfinite(stock).all()) or bool(((stock<0)|(stock>w['context'][:,:,5]+1e-8)).any()):
            raise ValueError('Inventory must be finite and within physical storage capacity.')
        if not bool(torch.isfinite(w['sigma']).all()) or bool((w['sigma']<=0).any()) or bool((w['shared']<0).any()):
            raise ValueError('Decision noise must be positive and trip costs nonnegative.')
        local=local_economics(w,stock,price)
        if bool((local['quantities']<0).any()) or not bool((local['quantities'][:,:,0]==0).all()&local['feasible'][:,:,0].all()):
            raise ValueError('Every product must retain a feasible zero-order action at index zero.')
        item,global_state=self.features(w,stock,price)
        zi,zg=self.features({**w,'shared':torch.zeros_like(w['shared'])},stock,price)
        logs=torch.log_softmax((-local['base_q']/w['sigma'].double()[:,None,None]).masked_fill(~local['feasible'],-torch.inf),-1)
        cap=w['context'][:,:,5]; usage=w['context'][:,:,4]
        physical=torch.stack((local['quantities']/cap[:,:,None],local['after']/cap[:,:,None],local['short']/usage[:,:,None]),-1).float()
        k=w['shared'].double()/w['sigma'].double();positive=safe_logsumexp(logs[:,:,1:],-1)
        tail=[torch.zeros_like(k)]
        for index in reversed(range(logs.shape[1])):
            tail.append(torch.logaddexp(logs[:,index,0]+tail[-1],positive[:,index]-k))
        return dict(world=w,local=local,item=item,global_state=global_state,zero_item=zi,zero_global=zg,logs=logs,physical=physical,
            tailz=torch.stack(list(reversed(tail)),1))

    def conditional(self,d,selected,index,prefix_pooled=None,previous_ordered=None):
        # selected [B,P,index] indexes prior menu choices; P may be one for sampling.
        b,p,_=selected.shape; item=d['item']; a=d['logs'].shape[-1]; width=self.width
        def pooled(encoded):
            if index==0:return torch.zeros((b,p,width),device=item.device)
            columns=[]
            for k in range(index):
                physical=torch.gather(d['physical'][:,k],1,selected[:,:,k,None].expand(b,p,3))
                columns.append(self.prefix(torch.cat((encoded[:,k,None].expand(b,p,width),physical),-1)))
            return torch.stack(columns).mean(0)
        def score(encoded,global_state,previous):
            x=torch.cat((encoded[:,index,None,None].expand(b,p,a,width),global_state[:,None,None].expand(b,p,a,width),
                previous[:,:,None].expand(b,p,a,width),d['physical'][:,index,None].expand(b,p,a,3)),-1)
            return self.action(x).squeeze(-1).double()
        previous=prefix_pooled if prefix_pooled is not None else (pooled(item),pooled(d['zero_item']))
        residual=score(item,d['global_state'],previous[0])-score(d['zero_item'],d['zero_global'],previous[1])
        # Marginalize all later independent choices with the trip charge.
        k=d['world']['shared'].double()/d['world']['sigma'].double();tailz=d['tailz'][:,index+1]
        charge=-k[:,None,None].expand(b,p,a).clone(); charge[:,:,0]=tailz[:,None]
        if previous_ordered is not None:
            charge=torch.where(previous_ordered[:,:,None],torch.zeros_like(charge),charge)
        elif index:
            ordered=torch.zeros((b,p),dtype=torch.bool,device=item.device)
            for column in range(index):
                q=torch.gather(d['local']['quantities'][:,column],1,selected[:,:,column])
                ordered |= q>0
            charge=torch.where(ordered[:,:,None],torch.zeros_like(charge),charge)
        logits=d['logs'][:,index,None]+charge+residual
        logits=logits.masked_fill(~d['local']['feasible'][:,index,None],-torch.inf)
        return logits-torch.logsumexp(logits,-1,keepdim=True)

    def log_prob(self,d,actions):
        b,j,_=d['logs'].shape
        if actions.ndim==2:actions=actions[:,None] if len(actions)==b else actions[None].expand(b,-1,-1)
        if actions.shape[1]==1:
            sums=(torch.zeros((b,1,self.width),device=actions.device),torch.zeros((b,1,self.width),device=actions.device))
            ordered=torch.zeros((b,1),device=actions.device,dtype=torch.bool);result=torch.zeros((b,1),device=actions.device,dtype=torch.float64)
            for index in range(j):
                pooled=tuple(s/max(1,index) for s in sums)
                logs=self.conditional(d,actions[:,:,:index],index,pooled,ordered)
                ids=actions[:,:,index];result=result+torch.gather(logs,2,ids[:,:,None]).squeeze(-1)
                sums,ordered=self.advance(d,sums,ordered,ids,index)
            return result
        result=torch.zeros(actions.shape[:2],device=actions.device,dtype=torch.float64)
        # Coalesce identical prefix trees across requested baskets. Complexity
        # is linear in J for one observed basket; enumeration is only for V1/training.
        for index in range(j):
            if index:
                # The action set is shared across batch rows in the enumerated path.
                shared=bool(torch.equal(actions,actions[:1].expand_as(actions)))
            else:shared=True
            if shared:
                prefixes,inverse=torch.unique(actions[0,:,:index],dim=0,return_inverse=True) if index else (actions[0,:1,:0],torch.zeros(actions.shape[1],device=actions.device,dtype=torch.long))
                logs=self.conditional(d,prefixes[None].expand(b,-1,-1),index)[:,inverse]
            else:logs=self.conditional(d,actions[:,:,:index],index)
            result=result+torch.gather(logs,2,actions[:,:,index,None]).squeeze(-1)
        return result

    def advance(self,d,sums,ordered,ids,index):
        b,p=ids.shape
        physical=torch.gather(d['physical'][:,index],1,ids[:,:,None].expand(b,p,3))
        embeddings=tuple(self.prefix(torch.cat((encoded[:,index,None].expand(b,p,self.width),physical),-1)) for encoded in (d['item'],d['zero_item']))
        quantity=torch.gather(d['local']['quantities'][:,index],1,ids)
        return tuple(a+b for a,b in zip(sums,embeddings)),ordered|(quantity>0)

    def sample(self,d):
        b,j,_=d['logs'].shape; selected=torch.zeros((b,1,j),device=d['logs'].device,dtype=torch.long)
        sums=tuple(torch.zeros((b,1,self.width),device=selected.device) for _ in range(2));ordered=torch.zeros((b,1),device=selected.device,dtype=torch.bool)
        logprob=torch.zeros(b,device=selected.device,dtype=torch.float64)
        for index in range(j):
            logits=self.conditional(d,selected[:,:,:index],index,tuple(s/max(1,index) for s in sums),ordered)[:,0]
            action=torch.distributions.Categorical(logits=logits).sample()
            logprob=logprob+torch.gather(logits,1,action[:,None])[:,0]
            sums,ordered=self.advance(d,sums,ordered,action[:,None],index)
            selected[:,:,index]=action[:,None]
        return selected[:,0],logprob
