"""Log-space inventory belief KL: finite tiny mass is not absent support.

Keep the same likelihood and reported probability beliefs. Only the auxiliary
KL consumes grouped log beliefs, avoiding exp(-846)==0 in float64. No floors,
smoothing, path removal or parameter-grid changes are introduced.
"""
import math
import torch
from phase4_observed_history import PREFIXES


def score_with_log_beliefs(scores,plan,prefixes=PREFIXES):
    device=scores.device;lookup=plan['lookup'].to(device).long();alive=plan['alive'].to(device)
    values=torch.cat((scores.new_zeros(1),scores))[lookup].cumsum(1);n,t,s=lookup.shape;saved={}
    for p in sorted(set(prefixes)|{t}):
        if p>t:continue
        mask=alive[:,p-1];exists=mask.any(-1)
        logs=values[:,p-1].masked_fill(~mask,-torch.inf)
        safe=torch.where(exists[:,None],logs,torch.zeros_like(logs));partition=torch.logsumexp(safe,-1)
        score=torch.where(exists,partition-math.log(s),-torch.inf)
        normalized=torch.where(exists[:,None],safe-partition[:,None],-torch.inf)
        weights=torch.where(exists[:,None],(safe-partition[:,None]).exp(),torch.zeros_like(safe))
        destination=plan['destinations'][p].to(device).long()
        belief=scores.new_zeros((n,s)).scatter_add(1,destination,weights)
        maximum=scores.new_full((n,s),-torch.inf).scatter_reduce(1,destination,normalized,reduce='amax',include_self=True)
        anchor=maximum.gather(1,destination);anchor=torch.where(torch.isfinite(anchor),anchor,torch.zeros_like(anchor))
        shifted=(normalized-anchor).exp()
        mass=scores.new_zeros((n,s)).scatter_add(1,destination,shifted)
        positive=mass>0
        logbelief=torch.where(positive,torch.where(positive,mass,torch.ones_like(mass)).log()+maximum,-torch.inf)
        saved[p]=(score,belief,logbelief)
    return saved[t][0],{p:v for p,v in saved.items() if p in prefixes}


def log_belief_agreement(exact,neural_log):
    if exact.shape!=neural_log.shape:raise ValueError('Beliefs must share the same stock grid.')
    positive=exact>0
    if bool((positive&~torch.isfinite(neural_log)).any()):
        raise RuntimeError('Neural log filter genuinely removes positive exact inventory support.')
    target=torch.where(positive,exact,torch.ones_like(exact)).log()
    predicted=torch.where(positive,neural_log,torch.zeros_like(neural_log))
    return (exact*(target-predicted)).sum(-1).mean()
