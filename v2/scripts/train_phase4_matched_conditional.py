"""Unbiased conditional policy and sampled parameter-posterior agreement.

Teacher prefixes yield exact next-choice target probabilities. A second
basket is drawn from the balanced teacher mixture for the proper parameter
posterior score. Both expectations equal the enumerated matched objective;
the neural network never scores a Cartesian basket table during updates.
"""
import phase4_runtime as rt
import numpy as np
import torch
from phase4_complete_replay import collate
from phase4_basket import safe_logsumexp
from train_phase4_matched import main


def update(actor,pairs,opt,rng,device):
    opt.zero_grad();policy_losses=[];ratio_losses=[];states=64
    generator=torch.Generator(device=device).manual_seed(int(rng.integers(2**31)))
    for j in (2,3):
        selected=[];selections=[]
        for index in rng.choice(len(pairs[j]),8,replace=False):
            pair=pairs[j][int(index)];ids=torch.as_tensor(rng.integers(len(pair[0]['stocks']),size=states))
            selected.extend(pair);selections.extend([ids,ids])
        b=collate(selected,selections,device);target=b['target'];actions=b['actions'];count=len(target)
        d=actor.distribution(b['world'],b['stock'],b['price'])
        chosen=actions[torch.multinomial(target,1,generator=generator)[:,0]]
        policy=0.
        for index in range(j):
            mask=(actions[None,:,:index]==chosen[:,None,:index]).all(-1)
            weights=target*mask;weights=weights/weights.sum(-1,keepdim=True)
            conditional=torch.zeros((count,b['world']['quantities'].shape[-1]),device=device,dtype=torch.float64)
            conditional.scatter_add_(1,actions[None,:,index].expand(count,-1),weights)
            logs=actor.conditional(d,chosen[:,None,:index],index)[:,0]
            if bool(((conditional>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Conditional policy removes positive target support.')
            policy=policy-(conditional*torch.where(torch.isfinite(logs),logs,0)).sum(-1).mean()
        paired=target.reshape(8,2,states,-1);mixture=paired.mean(1)
        observed=torch.multinomial(mixture.reshape(8*states,-1),1,generator=generator).reshape(8,states)
        basket=actions[observed][:,None].expand(8,2,states,j).reshape(count,1,j)
        learned=actor.log_prob(d,basket)[:,0].reshape(8,2,states)
        posterior_logs=learned-torch.logsumexp(learned,1,keepdim=True)
        truth=torch.gather(paired,3,observed[:,None,:,None].expand(8,2,states,1)).squeeze(-1)
        truth=truth/truth.sum(1,keepdim=True)
        if bool(((truth>0)&~torch.isfinite(posterior_logs)).any()):raise RuntimeError('Parameter score removes positive teacher support.')
        clean=torch.where(torch.isfinite(posterior_logs),posterior_logs,0)
        ratio=(truth*(truth.clamp(min=torch.finfo(truth.dtype).tiny).log()-clean)).sum(1).mean()
        loss=(policy+ratio)/2
        if not torch.isfinite(loss):raise RuntimeError('Sampled matched objective is nonfinite.')
        loss.backward();policy_losses.append(float(policy.detach()));ratio_losses.append(float(ratio.detach()))
    if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Sampled matched gradient is nonfinite.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);opt.step()
    return dict(loss=float(np.mean(policy_losses)+np.mean(ratio_losses)),policy_crossentropy=float(np.mean(policy_losses)),
        parameter_posterior_kl=float(np.mean(ratio_losses)),worlds_per_update=32,states_per_world=states)


if __name__=='__main__':
    main(update_rule=update,output=rt.OUT/'matched_conditional_corrected',warm_start=rt.OUT/'matched_conditional/best.pt',
        extra_sources=('train_phase4_matched_conditional.py',))
