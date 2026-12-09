"""Proper policy and parameter-conditional agreement for matched worlds.

For a balanced pair of parameter worlds, a purchase has marginal probability
(p0+p1)/2 and posterior P(theta=0|action)=p0/(p0+p1). Posterior KL emphasizes
the likelihood ratios used by inference, without unbounded squared log-ratio
targets, arbitrary clipping, or value-level regression. State/action supports
must coincide; differing dynamics are allowed but this is a local score loss,
not a substitute for the downstream hidden-stock recovery test.
"""
import phase4_runtime
import torch


def matched_agreement(target, learned_logs):
    # [pairs,2,states,actions], with physically aligned states/actions.
    if target.ndim!=4 or target.shape[1]!=2 or target.shape!=learned_logs.shape:
        raise ValueError('Supply physically aligned pairs of full policy distributions.')
    if bool(((target>0)&~torch.isfinite(learned_logs)).any()):
        raise RuntimeError('The learned policy removes an action with positive target probability.')
    mass=target.sum(1)
    posterior=torch.where(mass[:,None]>0,target/mass[:,None].clamp(min=torch.finfo(target.dtype).tiny),torch.zeros_like(target))
    possible=torch.isfinite(learned_logs).any(1,keepdim=True)
    safe=torch.where(possible,learned_logs,torch.zeros_like(learned_logs))
    predicted=safe-torch.logsumexp(safe,1,keepdim=True)
    predicted=torch.where(torch.isfinite(predicted),predicted,torch.zeros_like(predicted))
    clean=torch.where(torch.isfinite(learned_logs),learned_logs,torch.zeros_like(learned_logs))
    entropy=target.clamp(min=torch.finfo(target.dtype).tiny).log()
    policy=(target*(entropy-clean)).sum(-1).mean()
    true_log=posterior.clamp(min=torch.finfo(target.dtype).tiny).log()
    ratio=(posterior*(true_log-predicted)).sum(1)
    inference=(mass*.5*ratio).sum(-1).mean()
    return policy+inference,dict(policy_kl=policy.detach(),parameter_posterior_kl=inference.detach())


def controls():
    target=torch.tensor([[[[.8,.2]],[[.2,.8]]]],dtype=torch.float64)
    equal,_=matched_agreement(target,target.log())
    # Permute the two parameter explanations while retaining their action marginal.
    wrong=target.flip(1).log().requires_grad_(); loss,parts=matched_agreement(target,wrong)
    loss.backward()
    if abs(float(equal))>1e-12 or float(parts['parameter_posterior_kl'])<=0 or not torch.isfinite(wrong.grad).all():
        raise RuntimeError('Matched-world likelihood score control failed.')
    return dict(identity_loss=float(equal),swapped_parameter_loss=float(loss.detach()),
        wrong_parameter_posterior_kl=float(parts['parameter_posterior_kl']))


if __name__=='__main__':print(controls())
