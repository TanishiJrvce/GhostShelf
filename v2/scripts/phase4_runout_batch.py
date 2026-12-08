"""Equivalent vectorized policy/pair loss; no change to targets or actor."""
import phase4_runtime
import torch
from torch.nn.functional import pad
from phase4_energy_actor import menu_cash


def collate(records,selections,device):
    j=records[0]['products'];a=max(r['world']['quantities'].shape[-1] for r in records)
    grid=max(r['world']['base_values'].shape[-1] for r in records)
    keys=('context','money','sigma','shared','beta','transition','base_values','quantities','cash','action_valid_by_regime','action_valid')
    bundle={k:[] for k in keys};stocks=[];prices=[];targets=[];exact_logs=[]
    for r,ids in zip(records,selections):
        w=r['world'];count=len(ids);missing=a-w['quantities'].shape[-1];cash,valid=menu_cash(w)
        common={**w,'cash':cash,'action_valid_by_regime':valid}
        for key in keys:
            value=common[key]
            if key=='base_values':value=pad(value,(0,grid-value.shape[-1]))
            elif key in ('quantities','cash','action_valid_by_regime','action_valid'):value=pad(value,(0,missing))
            bundle[key].append(value.expand(count,*value.shape[1:]))
        index=torch.zeros(len(r['actions']),dtype=torch.long)
        for item in range(j):index=index*a+r['actions'][:,item]
        target=torch.zeros((count,a**j),dtype=torch.float64);target[:,index]=r['teacher'][ids].double()
        logs=torch.full_like(target,-torch.inf);logs[:,index]=r['log_teacher'][ids]
        targets.append(target);exact_logs.append(logs);stocks.append(r['stocks'][ids]);prices.append(r['prices'][ids])
    return dict(world={k:torch.cat(v).to(device) for k,v in bundle.items()},stock=torch.cat(stocks).to(device),
        price=torch.cat(prices).to(device),target=torch.cat(targets).to(device),exact_logs=torch.cat(exact_logs).to(device),
        actions=torch.cartesian_prod(*(torch.arange(a,device=device) for _ in range(j))).reshape(-1,j))


def update(actor,records,optimizer,rng,device,states=64,matched=()):
    optimizer.zero_grad();selected=[];parents={b:a for a,b in matched}
    for i,r in enumerate(records):
        selected.append(selected[parents[i]] if i in parents else torch.tensor(rng.integers(len(r['stocks']),size=states)))
    objective=0.;pair_loss=0.
    for j in (2,3):
        indices=[i for i,r in enumerate(records) if r['products']==j]
        if not indices:continue
        batch=collate([records[i] for i in indices],[selected[i] for i in indices],device)
        d=actor.distribution(batch['world'],batch['stock'],batch['price'])
        logs=actor.log_prob(d,batch['actions'][None].expand(len(batch['stock']),-1,-1))
        target=batch['target'];clean=torch.where(torch.isfinite(logs),logs,0)
        loss=(target*(target.clamp(min=1e-300).log()-clean)).sum(-1).sum()/(states*len(records))
        policy_loss=loss;positions={index:k for k,index in enumerate(indices)}
        for a,b in matched:
            if a not in positions:continue
            aa=slice(positions[a]*states,(positions[a]+1)*states);bb=slice(positions[b]*states,(positions[b]+1)*states)
            la=logs[aa];lb=logs[bb];valid=torch.isfinite(la)&torch.isfinite(lb)
            change=torch.where(valid,lb-la,0)
            exact_change=torch.where(valid,batch['exact_logs'][bb]-batch['exact_logs'][aa],0)
            penalty=((target[aa]+target[bb])/2*(change-exact_change).square()).sum(-1).mean()/len(matched)
            loss=loss+penalty;pair_loss+=float(penalty.detach())
        if not torch.isfinite(loss):raise RuntimeError('Vectorized runout loss is nonfinite.')
        loss.backward();objective+=float(policy_loss.detach())
    if not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):raise RuntimeError('Vectorized runout gradient is nonfinite.')
    norm=float(torch.nn.utils.clip_grad_norm_(actor.parameters(),10));optimizer.step()
    return objective,pair_loss,norm
