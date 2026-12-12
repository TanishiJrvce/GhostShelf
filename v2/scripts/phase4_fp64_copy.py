"""Isolated float64 arithmetic reference at unchanged checkpoint weights.

Only explicit FP32 feature casts are removed. Menus, conditioning tables,
feasibility, gating and probabilities retain the original economic definition.
No main-run source is modified.
"""
import copy
import torch
from phase4_conditioned_runout import ConditionedRunoutPolicy
from phase4_single import normalize_context


class Float64Head4(ConditionedRunoutPolicy):
    def __init__(self,original):
        super().__init__(original.width)
        for name in ('menu','item','pool','head','phi','condition_item','condition_pool','phi_condition'):
            setattr(self,name,copy.deepcopy(getattr(original,name)).double())
        self.double()

    @staticmethod
    def cover_features(h):
        h=h.double();return torch.stack((torch.log1p(h),h/(1+h),torch.sin(2*torch.pi*h),torch.cos(2*torch.pi*h)),-1)

    def features(self,w,stock,price,local):
        c=w['context'].double();stock=stock.double();b,j,_=c.shape;sigma=w['sigma'].double()
        cap=c[:,:,5];usage=c[:,:,4];money=w['money'].double();mean_money=money.mean(-1)
        normalized=normalize_context(c.reshape(-1,32)).reshape(b,j,32);cover=stock/usage
        state=torch.stack((stock/cap,cover/(1+cover),torch.log1p(cover)),-1)
        regime=torch.nn.functional.one_hot(price,3).double()[:,None].expand(b,j,3)
        logs=torch.log_softmax((-local['base_q']/sigma[:,None,None]).masked_fill(~local['feasible'],-torch.inf),-1)
        probability=logs.exp();entropy=-(probability*torch.where(torch.isfinite(logs),logs,0)).sum(-1)
        cost=(local['cost']-local['cost'][:,:,:1])/sigma[:,None,None]
        q=(local['base_q']-local['base_q'][:,:,:1])/sigma[:,None,None]
        tokens=torch.stack((local['quantities']/cap[:,:,None],local['after']/cap[:,:,None],torch.asinh(cost),torch.asinh(q),local['short']/usage[:,:,None]),-1)
        menu=self.menu(tokens);valid=local['feasible'];count=valid.sum(-1).clamp(min=1)
        pooled=torch.cat(((menu*valid[:,:,:,None]).sum(2)/count[:,:,None],menu.masked_fill(~valid[:,:,:,None],torch.inf).min(2).values,
            menu.masked_fill(~valid[:,:,:,None],-torch.inf).max(2).values),-1)
        extra=torch.stack((1-probability[:,:,0],entropy/(1+entropy),(probability*local['quantities']).sum(-1)/cap,
            (probability*local['after']).sum(-1)/cap,torch.log1p(count.double())),-1)
        item=self.item(torch.cat((normalized,state,regime,(money/mean_money[:,None])[:,:,None],pooled,extra),-1))
        transition=w['transition'].double();transition=transition/transition.sum(-1,keepdim=True)
        row=transition[torch.arange(b,device=stock.device),price]
        global_=torch.cat((torch.log1p(w['shared'].double()/sigma)[:,None],torch.log(sigma/mean_money)[:,None],
            torch.full_like(sigma,j).log1p()[:,None],cover.min(-1).values[:,None]/(1+cover.min(-1).values[:,None]),row,regime[:,0]),-1)
        original=self.pool(torch.cat((item.mean(1),item.min(1).values,item.max(1).values,global_),-1))
        x=(stock*2).round().long();rows=torch.arange(b,device=stock.device)[:,None];items=torch.arange(j,device=stock.device)[None,:]
        value=w['single_conditions'][rows,items,price[:,None],x].double()
        condition=torch.stack((value[:,:,0],torch.log1p(value[:,:,1]),torch.log1p(value[:,:,2])),-1)
        token=self.condition_item(torch.cat((normalized,condition),-1))
        residual=self.condition_pool(torch.cat((token.mean(1),token.min(1).values,token.max(1).values),-1))
        return torch.cat((original+residual,condition.flatten(1)),-1)


def double_world(world,device):
    return {k:v.to(device=device,dtype=torch.float64 if v.is_floating_point() else v.dtype) for k,v in world.items()}
