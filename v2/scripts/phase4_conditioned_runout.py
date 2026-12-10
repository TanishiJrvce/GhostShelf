"""Same G(min)+product-phi decoder with exact per-product conditioning.

New conditioning paths are zero-output at warm start. Normalization, physical
pack scoring and K0 gating are inherited without modifying the decoder family.
"""
import torch
from torch import nn
from phase4_runout_product import RunoutProductPolicy
from phase4_history_runout_base import local_economics
from phase4_single import normalize_context
from phase4_basket import take_world

def single_conditions(w):
 if 'single_conditions' in w:return w['single_conditions']
 b,j=w['money'].shape;s=w['base_values'].shape[-1];device=w['money'].device
 expanded=take_world(w,torch.arange(b,device=device).repeat_interleave(s))
 stocks=(torch.arange(s,device=device).float()*.5)[None,:,None].expand(b,s,j).reshape(b*s,j)
 valid=(torch.arange(s,device=device)[None,None,:]*.5<=w['context'][:,:,5,None]+1e-8)
 reorder=[];noorder=[]
 for price in range(3):
  local=local_economics(expanded,stocks,torch.full((b*s,),price,device=device,dtype=torch.long))
  logits=(-local['base_q']/expanded['sigma'].double()[:,None,None]).masked_fill(~local['feasible'],-torch.inf)
  padded=~valid.permute(0,2,1).reshape(b*s,j)
  if bool((~torch.isfinite(logits).any(-1)&~padded).any()):raise RuntimeError('No valid independent action at a real state')
  logits=torch.where(padded[:,:,None],torch.zeros_like(logits),logits)
  probability=logits.softmax(-1).reshape(b,s,j,-1).permute(0,2,1,3)
  positive=w['quantities']>0
  reorder.append((probability*positive[:,:,None]).sum(-1).masked_fill(~valid,1.))
  noorder.append((probability*(~positive)[:,:,None]).sum(-1).masked_fill(~valid,0.))
 p=torch.stack(reorder,2);q=torch.stack(noorder,2);n=3*s
 kernel=torch.zeros((b,j,n,n),device=device,dtype=torch.float64)
 usage=w['context'][:,:,4].double();destination=((torch.arange(s,device=device)[None,None,:]*.5-usage[:,:,None]).clamp(min=0)*2).round().long()
 transition=w['transition'].double();transition=transition/transition.sum(-1,keepdim=True)
 for price in range(3):
  block=kernel[:,:,price*s:(price+1)*s]
  for future in range(3):
   block.scatter_add_(3,(future*s+destination)[:,:,:,None],(q[:,:,price]*transition[:,price,future,None,None])[:,:,:,None])
 off=kernel.clone();off.diagonal(dim1=-2,dim2=-1).zero_();matrix=-off
 # This diagonal avoids cancelling1-(1-p) when reorder probability is tiny.
 matrix.diagonal(dim1=-2,dim2=-1).copy_(p.reshape(b,j,n)+off.sum(-1))
 wait=torch.linalg.solve(matrix,q.reshape(b,j,n,1)).reshape(b,j,3,s)
 residual=(matrix@wait.reshape(b,j,n,1)-q.reshape(b,j,n,1)).abs().max()
 if not bool(torch.isfinite(wait).all()) or float(residual.detach())>1e-9 or bool((wait< -1e-10).any()):raise RuntimeError('Independent reorder hitting-time solve failed')
 cover=(torch.arange(s,device=device).double()[None,None,None,:]*.5/usage[:,:,None,None]).expand(b,j,3,s)
 table=torch.stack((p,wait+1.,cover),-1).masked_fill(~valid[:,:,None,:,None],0.)
 # Training batching mixes capacities2–4. Pad unused grid cells to the
 # common declared domain; never truncate a larger world's grid.
 if s<9:table=torch.nn.functional.pad(table,(0,0,0,9-s))
 w['single_conditions']=table
 return table

def at_stock(w,stock,price):
 table=single_conditions(w);x=stock.double()*2
 if bool((x-x.round()).abs().gt(1e-7).any()):raise ValueError('Conditioning is exact on the declared0.5 stock grid')
 b,j=stock.shape;rows=torch.arange(b,device=stock.device)[:,None];items=torch.arange(j,device=stock.device)[None,:]
 value=table[rows,items,price[:,None],x.round().long()]
 return torch.stack((value[:,:,0],torch.log1p(value[:,:,1]),torch.log1p(value[:,:,2])),-1).float()

class ConditionedRunoutPolicy(RunoutProductPolicy):
 version='runout_product_exact_conditioning_distillation_v1'
 def __init__(self,width=64):
  super().__init__(width)
  self.condition_item=nn.Sequential(nn.Linear(35,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
  self.condition_pool=nn.Linear(3*width,width)
  self.phi_condition=nn.Linear(3,width,bias=False)
  nn.init.zeros_(self.condition_pool.weight);nn.init.zeros_(self.condition_pool.bias);nn.init.zeros_(self.phi_condition.weight)
 def features(self,w,stock,price,local):
  original=super().features(w,stock,price,local);condition=at_stock(w,stock,price)
  b,j=stock.shape;context=normalize_context(w['context'].reshape(-1,32)).reshape(b,j,32)
  token=self.condition_item(torch.cat((context,condition),-1))
  residual=self.condition_pool(torch.cat((token.mean(1),token.min(1).values,token.max(1).values),-1))
  return torch.cat((original+residual,condition.flatten(1)),-1)
 def coupling(self,features,h,gate):return super().coupling(features[:,:self.width],h,gate)
 def phi_grid(self,features,context,cover,threshold,gate):
  b,j,a=cover.shape;m=threshold.shape[1];global_=features[:,:self.width];condition=features[:,self.width:].reshape(b,j,3)
  x=torch.cat((global_[:,None,None,None].expand(b,j,m,a,self.width),context[:,:,None,None].expand(b,j,m,a,32),self.cover_features(cover)[:,:,None].expand(b,j,m,a,4),self.cover_features(threshold)[:,None,:,None].expand(b,j,m,a,4)),-1)
  hidden=self.phi[0](x)+self.phi_condition(condition)[:,:,None,None]
  return self.phi[1:](hidden).squeeze(-1).double()*gate[:,None,None,None]
 def phi_selected(self,features,context,cover,threshold,gate):
  b,j,p=cover.shape;global_=features[:,:self.width];condition=features[:,self.width:].reshape(b,j,3)
  x=torch.cat((global_[:,None,None].expand(b,j,p,self.width),context[:,:,None].expand(b,j,p,32),self.cover_features(cover),self.cover_features(threshold)[:,None].expand(b,j,p,4)),-1)
  hidden=self.phi[0](x)+self.phi_condition(condition)[:,:,None]
  return self.phi[1:](hidden).squeeze(-1).double()*gate[:,None,None]
