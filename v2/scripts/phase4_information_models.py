"""Copy-only A/B architectures. No production class or saved weight is edited."""
import copy
import torch
from torch import nn
from phase4_conditioned_runout import ConditionedRunoutPolicy,at_stock
from phase4_scaling_copies import make,ScaledLinear,ranges
from phase4_single import normalize_context

VARIANTS=('B2b','Bhead4','A1','A2','A3','A4')


def first_linear(old,inputs,outputs,bounds,columns,rows=None):
    dummy=nn.Linear(inputs,outputs,bias=old.bias is not None,dtype=old.weight.dtype)
    result=ScaledLinear(dummy,bounds,fold=False)
    with torch.no_grad():
        result.scale[columns]=old.scale;result.low[columns]=old.low;result.high[columns]=old.high
        if rows is None:
            result.weight.zero_();result.weight[:,columns]=old.weight
            if old.bias is not None:result.bias.copy_(old.bias)
        else:
            result.weight[:rows].zero_();result.weight[:rows,columns]=old.weight
            if old.bias is not None:result.bias[:rows].copy_(old.bias)
    return result


def widen_heads(actor,width=256):
    bounds=ranges();g,p=actor.head,actor.phi
    first=first_linear(g[0],68,width,bounds['G'],list(range(68)),rows=64)
    last=nn.Linear(width,1,dtype=torch.float64)
    with torch.no_grad():last.weight.zero_();last.weight[:,:64].copy_(g[-1].weight);last.bias.copy_(g[-1].bias)
    actor.head=nn.Sequential(first,nn.Tanh(),last)
    first=first_linear(p[0],104,width,bounds['phi'],list(range(104)),rows=64)
    middle=nn.Linear(width,width);last=nn.Linear(width,1)
    with torch.no_grad():
        middle.weight[:64].zero_();middle.weight[:64,:64].copy_(p[2].weight);middle.bias[:64].copy_(p[2].bias)
        last.weight.zero_();last.weight[:,:64].copy_(p[-1].weight);last.bias.copy_(p[-1].bias)
    actor.phi=nn.Sequential(first,nn.Tanh(),middle,nn.Tanh(),last)
    condition=first_linear(actor.phi_condition,3,width,bounds['condition'],list(range(3)),rows=64)
    with torch.no_grad():condition.weight[64:].zero_()
    actor.phi_condition=condition
    return actor


class StateEmbedded(ConditionedRunoutPolicy):
    """Uses private64-state IDs: deliberately invalid for production inference."""
    def __init__(self,base,mode):
        super().__init__(64);self.load_state_dict(base.state_dict(),strict=False)
        # Replace all modules, retaining scaled buffers from the base copy.
        for name in ('menu','item','pool','head','phi','condition_item','condition_pool','phi_condition'):
            setattr(self,name,copy.deepcopy(getattr(base,name)))
        self.embed_G=mode in ('A1','A2');self.embed_phi=mode in ('A1','A3')
        self.state_embedding=nn.Embedding(64,32)
        nn.init.normal_(self.state_embedding.weight,mean=0.,std=1.)
        bounds=ranges()
        if self.embed_G:
            b=([*bounds['G'][0],*([None]*32)],[*bounds['G'][1],*([None]*32)])
            self.head[0]=first_linear(base.head[0],100,64,b,list(range(68)))
        if self.embed_phi:
            b=([*bounds['phi'][0],*([None]*32)],[*bounds['phi'][1],*([None]*32)])
            self.phi[0]=first_linear(base.phi[0],136,64,b,list(range(104)))
    def features(self,w,stock,price,local):
        if 'copy_state_id' not in w:raise ValueError('Diagnostic per-state embeddings require private64-state IDs; not a production decoder')
        original=super().features(w,stock,price,local)
        return torch.cat((original,self.state_embedding(w['copy_state_id'])),-1)
    def coupling(self,features,h,gate):
        if not self.embed_G:return super().coupling(features[:,:-32],h,gate)
        shape=h.shape;flat=h.reshape(len(h),-1)
        def raw(x):
            physical=torch.stack((torch.log1p(x),x/(1+x),torch.sin(2*torch.pi*x),torch.cos(2*torch.pi*x)),-1)
            size=x.shape[1]
            inputs=torch.cat((features[:,:64,None].transpose(1,2).expand(len(x),size,64),physical,
                features[:,-32:,None].transpose(1,2).expand(len(x),size,32)),-1).double()
            return self.head(inputs).squeeze(-1)
        return ((raw(flat)-raw(torch.zeros_like(flat)))*gate[:,None]).reshape(shape)
    def phi_grid(self,features,context,cover,threshold,gate):
        if not self.embed_phi:return super().phi_grid(features[:,:-32],context,cover,threshold,gate)
        b,j,a=cover.shape;m=threshold.shape[1];condition=features[:,64:64+3*j].reshape(b,j,3)
        x=torch.cat((features[:,:64,None,None,None].permute(0,2,3,4,1).expand(b,j,m,a,64),
            context[:,:,None,None].expand(b,j,m,a,32),self.cover_features(cover)[:,:,None].expand(b,j,m,a,4),
            self.cover_features(threshold)[:,None,:,None].expand(b,j,m,a,4),
            features[:,-32:,None,None,None].permute(0,2,3,4,1).expand(b,j,m,a,32)),-1)
        hidden=self.phi[0](x)+self.phi_condition(condition)[:,:,None,None]
        return self.phi[1:](hidden).squeeze(-1).double()*gate[:,None,None,None]
    def phi_selected(self,features,context,cover,threshold,gate):
        if not self.embed_phi:return super().phi_selected(features[:,:-32],context,cover,threshold,gate)
        b,j,p=cover.shape;condition=features[:,64:64+3*j].reshape(b,j,3)
        x=torch.cat((features[:,:64,None,None].permute(0,2,3,1).expand(b,j,p,64),
            context[:,:,None].expand(b,j,p,32),self.cover_features(cover),self.cover_features(threshold)[:,None].expand(b,j,p,4),
            features[:,-32:,None,None].permute(0,2,3,1).expand(b,j,p,32)),-1)
        hidden=self.phi[0](x)+self.phi_condition(condition)[:,:,None]
        return self.phi[1:](hidden).squeeze(-1).double()*gate[:,None,None]


def widen_trunk(base):
    width=256;actor=ConditionedRunoutPolicy(width);actor.menu=copy.deepcopy(base.menu)
    for name in ('item','condition_item'):
        old=getattr(base,name);new=getattr(actor,name)
        with torch.no_grad():
            new[0].weight[:64].copy_(old[0].weight);new[0].bias[:64].copy_(old[0].bias)
            new[2].weight[:64].zero_();new[2].weight[:64,:64].copy_(old[2].weight);new[2].bias[:64].copy_(old[2].bias)
    with torch.no_grad():
        actor.pool[0].weight[:64].zero_()
        for block in range(3):actor.pool[0].weight[:64,block*width:block*width+64].copy_(base.pool[0].weight[:,block*64:(block+1)*64])
        actor.pool[0].weight[:64,3*width:].copy_(base.pool[0].weight[:,192:]);actor.pool[0].bias[:64].copy_(base.pool[0].bias)
        actor.pool[2].weight[:64].zero_();actor.pool[2].weight[:64,:64].copy_(base.pool[2].weight);actor.pool[2].bias[:64].copy_(base.pool[2].bias)
        actor.condition_pool.weight[:64].zero_()
        for block in range(3):actor.condition_pool.weight[:64,block*width:block*width+64].copy_(base.condition_pool.weight[:,block*64:(block+1)*64])
        actor.condition_pool.bias[:64].copy_(base.condition_pool.bias)
    bounds=ranges();g_bounds=([None]*256+bounds['G'][0][64:],[None]*256+bounds['G'][1][64:])
    p_bounds=([None]*256+bounds['phi'][0][64:],[None]*256+bounds['phi'][1][64:])
    actor.head=copy.deepcopy(base.head);actor.phi=copy.deepcopy(base.phi);actor.phi_condition=copy.deepcopy(base.phi_condition)
    actor.head[0]=first_linear(base.head[0],260,64,g_bounds,list(range(64))+list(range(256,260)))
    actor.phi[0]=first_linear(base.phi[0],296,64,p_bounds,list(range(64))+list(range(256,296)))
    return actor


def model(variant):
    if variant not in VARIANTS:raise ValueError(variant)
    actor,state=make('2b');torch.manual_seed(20261227)
    if variant=='Bhead4':actor=widen_heads(actor)
    elif variant in ('A1','A2','A3'):actor=StateEmbedded(actor,variant)
    elif variant=='A4':actor=widen_trunk(actor)
    return actor,state
