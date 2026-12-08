"""Independent tensor model for joint soft policy evaluation and improvement.

Used by model-based maximum-entropy RL, with known simulated transitions. This
module never calls the exact solver for joint values or joint policy targets.
"""
import torch
import numpy as np
from phase4_basket import take_world,joint_actions,joint_transition


def prepare(w):
    if len(w['money'])!=1:raise ValueError('One simulated environment per joint reference workspace.')
    j=w['money'].shape[1];device=w['money'].device
    grids=[torch.arange(int(c*2)+1,device=device).float()*.5 for c in w['context'][0,:,5]]
    inventory=torch.cartesian_prod(*grids).reshape(-1,j)
    states=len(inventory);actions=joint_actions(w);a=len(actions)
    estimated=8*((states*3)**2*3+states*3*a*8)
    if estimated>1_200_000_000:raise MemoryError('Joint refinement exceeds its 1.2GB workspace budget; large baskets require the scalable policy.')
    expanded=take_world(w,torch.zeros(states*3,device=device,dtype=torch.long))
    stocks=inventory.repeat(3,1);prices=torch.arange(3,device=device).repeat_interleave(states)
    cost,after,valid=joint_transition(expanded,stocks,prices,actions)
    cost=cost.reshape(3,states,a);valid=valid.reshape(3,states,a)
    x=after[:states].double()*2;lower=x.floor().long();fraction=x-lower
    corners=[];weights=[]
    for mask in range(2**j):
        index=torch.zeros((states,a),device=device,dtype=torch.long);weight=torch.ones((states,a),device=device,dtype=torch.float64);stride=1
        for item in reversed(range(j)):
            upper=(mask>>item)&1
            coordinate=(lower[:,:,item]+upper).clamp(0,len(grids[item])-1)
            index+=coordinate*stride;stride*=len(grids[item])
            weight=weight*(fraction[:,:,item] if upper else (1-fraction[:,:,item]))
        corners.append(torch.where(valid[0],index,torch.zeros_like(index)));weights.append(weight)
    index=corners[0]
    return dict(world=w,expanded=expanded,inventory=inventory,stocks=stocks,prices=prices,actions=actions,
        cost=cost,valid=valid,next=index,corners=corners,weights=weights,s=states,a=a,estimated_workspace_mb=estimated/1024**2)


def evaluate(m,policy,logs):
    w=m['world'];s=m['s'];a=m['a'];local=torch.zeros((3,s,s),device=policy.device,dtype=torch.float64)
    for index,weight in zip(m['corners'],m['weights']):
        local=local.scatter_add(2,index[None].expand(3,-1,-1),policy*weight[None])
    transition=w['transition'][0].double();transition=transition/transition.sum(-1,keepdim=True)
    kernel=torch.einsum('rij,rt->ritj',local,transition).reshape(3*s,3*s)
    clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
    reward=(policy*(m['cost']+w['sigma'][0].double()*clean)).sum(-1).reshape(3*s)
    value=torch.linalg.solve(torch.eye(3*s,device=policy.device,dtype=torch.float64)-w['beta'][0].double()*kernel,reward)
    value=value.reshape(3,s);return value-value[0,0]


def improve(m,value):
    w=m['world'];p=w['transition'][0].double();p=p/p.sum(-1,keepdim=True)
    interpolated=sum(value[:,index]*weight[None] for index,weight in zip(m['corners'],m['weights']))
    future=torch.einsum('rt,tsa->rsa',p,interpolated)
    q=m['cost']+w['beta'][0].double()*future
    logits=(-q/w['sigma'][0].double()).masked_fill(~m['valid'],-torch.inf)
    logits=logits-logits.max(-1,keepdim=True).values
    logs=logits-torch.logsumexp(logits,-1,keepdim=True)
    return logs.exp(),logs


def actor_policy(actor,m,grad=False):
    outputs=[]
    for start in range(0,len(m['stocks']),128):
        n=min(128,len(m['stocks'])-start);ids=torch.arange(start,start+n,device=m['stocks'].device)
        w=take_world(m['expanded'],ids)
        distribution=actor.distribution(w,m['stocks'][ids],m['prices'][ids])
        actions=m['actions'][None].expand(n,-1,-1)
        outputs.append(actor.log_prob(distribution,actions))
    logs=torch.cat(outputs).reshape(3,m['s'],m['a'])
    return logs.exp(),logs


def refine(actor,m,steps):
    if steps<0:
        policy,logs,_=converge(actor,m);return policy,logs
    policy,logs=actor_policy(actor,m)
    for _ in range(steps):
        value=evaluate(m,policy,logs);policy,logs=improve(m,value)
    return policy,logs


def converge(actor,m,tolerance=1e-7,max_steps=100):
    policy,logs=actor_policy(actor,m)
    for step in range(1,max_steps+1):
        updated,updated_logs=improve(m,evaluate(m,policy,logs))
        change=(updated-policy).abs().sum(-1).max()/2
        policy,logs=updated,updated_logs
        if float(change.detach())<=tolerance:return policy,logs,step
    raise RuntimeError('Joint max-entropy planning did not converge; no usable probability output.')


def as_numpy_policy(m,policy,scenario):
    # Joint workspace pads per-item action sets. The reference keeps only real
    # listings; map by their action indices so duplicate-content packs survive.
    from phase4_exact import build_mdp
    reference=build_mdp(scenario)
    lookup={tuple(row):i for i,row in enumerate(m['actions'].cpu().tolist())}
    ix=[lookup[tuple(row)] for row in reference['action_indices']]
    return policy[:,:,ix].detach().cpu().numpy(),reference
