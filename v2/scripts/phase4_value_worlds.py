"""A consistent independent-value contract for the joint-value decoder.

The frozen single-product neural network is a warm start. Independent policy
evaluation converges before its values are treated as an exact K=0 baseline.
This scales linearly in products and never solves a joint inventory problem.
"""
import phase4_runtime
import torch
from phase4_single import economics,policy_from_value,evaluate_policy


def discounted_order_counts(batch,value):
    model=economics(batch);policy,_=policy_from_value(value,model)
    b,r,s,a=policy.shape;low=model['next_low'][:,None].expand(b,r,s,a);high=model['next_high'][:,None].expand(b,r,s,a)
    local=torch.zeros((b,r,s,s),device=policy.device,dtype=torch.float64)
    local=local.scatter_add(-1,low,policy*(1-model['fraction'][:,None]))
    local=local.scatter_add(-1,high,policy*model['fraction'][:,None])
    kernel=torch.einsum('brij,brt->britj',local,model['transition']).reshape(b,r*s,r*s)
    reward=(policy*(batch['quantities'][:,None,None,:]>0)).sum(-1).reshape(b,r*s)
    counts=torch.linalg.solve(torch.eye(r*s,device=value.device,dtype=torch.float64)[None]-model['beta'][:,None,None]*kernel,reward[:,:,None])[:,:,0].reshape(b,r,s)
    if torch.any(counts< -1e-6) or torch.any(counts>1/(1-model['beta'][:,None,None])+1e-5):raise RuntimeError('Independent order-count forecast violates its probability bounds.')
    return counts


def consistent_values(batch,initial,tolerance=1e-8,max_iterations=100):
    model=economics(batch);value=initial.double();valid=batch['state_valid'][:,None,:]
    for iteration in range(1,max_iterations+1):
        policy,logs=policy_from_value(value,model);value=evaluate_policy(policy,logs,model)
        updated,_=policy_from_value(value,model)
        change=((updated-policy).abs().sum(-1)/2).masked_fill(~valid,0).max()
        if float(change.detach())<=tolerance:
            return value-value[:,:,0:1],iteration
    raise RuntimeError('Independent value baseline did not converge; joint prediction is unavailable.')


@torch.no_grad()
def ensure_consistent_worlds(worlds,device='cpu',batch_size=128):
    entries=[]
    for wi,w in enumerate(worlds):
        for ji in range(w['money'].shape[1]):entries.append((wi,ji))
    max_grid=max(w['base_values'].shape[-1] for w in worlds);max_actions=max(w['quantities'].shape[-1] for w in worlds)
    output=[torch.zeros((1,w['money'].shape[1],3,max_grid),dtype=torch.float64) for w in worlds]
    trip_output=[torch.zeros_like(v) for v in output];iterations=[]
    for start in range(0,len(entries),batch_size):
        selected=entries[start:start+batch_size];b=len(selected)
        context=torch.stack([worlds[i]['context'][0,j].cpu() for i,j in selected]).to(device)
        q=torch.zeros((b,max_actions),device=device);counts=torch.zeros((b,max_actions,2),device=device)
        action_valid=torch.zeros((b,max_actions),device=device,dtype=torch.bool)
        stock=torch.arange(max_grid,device=device).float()[None].expand(b,-1)*.5
        state_valid=stock<=context[:,5,None]+1e-8
        initial=torch.zeros((b,3,max_grid),device=device,dtype=torch.float64)
        for row,(wi,ji) in enumerate(selected):
            w=worlds[wi];a=w['quantities'].shape[-1];s=w['base_values'].shape[-1]
            q[row,:a]=w['quantities'][0,ji].to(device);counts[row,:a]=w['pack_counts'][0,ji].to(device)
            action_valid[row,:a]=w['action_valid'][0,ji].to(device);initial[row,:,:s]=w['base_values'][0,ji].to(device)
        batch=dict(context=context,stocks=stock,quantities=q,pack_counts=counts,action_valid=action_valid,state_valid=state_valid)
        value,n=consistent_values(batch,initial);counts=discounted_order_counts(batch,value).cpu();iterations.append(n);value=value.cpu()
        for row,(wi,ji) in enumerate(selected):output[wi][0,ji]=value[row];trip_output[wi][0,ji]=counts[row]
    result=[]
    for w,v,trips in zip(worlds,output,trip_output):result.append({**w,'base_values':v.to(w['base_values'].device),'base_trips':trips.to(w['base_values'].device)})
    return result,dict(products=len(entries),max_iterations=max(iterations),dtype='float64',price_regime_values_anchored=True,discounted_order_forecasts=True)


def value_world(scenarios,device='cpu',baseline='surrogate'):
    from phase4_worlds import world
    return ensure_consistent_worlds([world(scenarios,device,baseline=baseline)],device)[0][0]
