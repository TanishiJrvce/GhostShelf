"""Terminal joint-posterior KL, with the inference prior and hidden-stock sum.

No prefix averaging, likelihood-curve, slope, or stock-belief penalty enters
this history objective. Observed quantities marginalize equivalent packs.
The detached-query/replay gradient is the existing bounded-memory chain rule.
"""
import torch
from phase4_observed_history import query_logs, score_observations
from phase4_window_history import score_windows
from phase4_runout_supervision import inference_metrics


def posterior_kl(exact, neural, log_prior=None):
    if exact.dtype!=torch.float64 or neural.dtype!=torch.float64 or exact.shape!=neural.shape:
        raise ValueError('Posterior likelihoods must have matching float64 [histories,candidates] shapes.')
    if log_prior is None:log_prior=exact.new_full((exact.shape[-1],),-torch.log(exact.new_tensor(exact.shape[-1])))
    if log_prior.shape!=(exact.shape[-1],) or not bool(torch.isfinite(log_prior).any()):
        raise ValueError('Supply the same discrete inference prior for every history.')
    e=exact+log_prior;q=neural+log_prior
    if not bool(torch.isfinite(e).any(-1).all()) or not bool(torch.isfinite(q).any(-1).all()):
        raise RuntimeError('A history has no possible posterior candidate; no floors.')
    if bool((torch.isfinite(e)&~torch.isfinite(q)).any()):
        raise RuntimeError('Neural posterior removes positive exact support.')
    e=e-torch.logsumexp(e,-1,keepdim=True);q=q-torch.logsumexp(q,-1,keepdim=True)
    positive=torch.isfinite(e)
    difference=torch.where(positive,e,torch.zeros_like(e))-torch.where(positive,q,torch.zeros_like(q))
    per_history=(e.exp()*difference).sum(-1)
    if not bool(torch.isfinite(per_history).all()):raise RuntimeError('Nonfinite posterior KL.')
    return per_history.mean(),per_history


def subset_histories(group, indices):
    indices=torch.as_tensor(indices,dtype=torch.long)
    if not len(indices) or len(indices.unique())!=len(indices):raise ValueError('History batch must be nonempty without replacement.')
    rows=[]
    for record in group['records']:
        plan=dict(record['plan'])
        for key in ('lookup','alive','initial_log_prior'):
            if key in plan:plan[key]=plan[key][indices]
        plan['destinations']={p:v[indices] for p,v in plan['destinations'].items()}
        # Keep the immutable unique-query table; querying a superset changes
        # neither probabilities nor gradients. Query compaction is separate.
        used=torch.unique(plan['lookup'][plan['alive']]);used=used[used>0]
        mapping=torch.zeros(plan['query_count']+1,dtype=torch.long);mapping[used]=torch.arange(1,len(used)+1)
        plan['lookup']=mapping[plan['lookup'].long()].to(torch.int32)
        for key in ('query_stock','query_price','query_quantities'):plan[key]=plan[key][used-1]
        plan['query_count']=len(used)
        rows.append(dict(record,plan=plan,exact={p:tuple(v[indices] for v in values) for p,values in record['exact'].items()}))
    return dict(group,records=rows,histories=len(indices))


def history_posterior_loss(actor,group,device,backward=False,chunk=32,weight=1.,metrics=False):
    leaves=[];terminal=[]
    weeks=int(group['records'][0]['plan']['lookup'].shape[1])
    for record in group['records']:
        if record['plan']['lookup'].shape[1]!=weeks:raise ValueError('Mixed history horizons in one group.')
        with torch.no_grad():logs=query_logs(actor,record['world'],record['plan'],device,chunk).detach()
        logs.requires_grad_(backward);leaves.append(logs)
        if 'initial_log_prior' in record['plan']:
            values=score_windows(logs,record['plan'])[weeks][0]
        else:values=score_observations(logs,record['plan'],prefixes=(weeks,))[0]
        terminal.append(values)
    exact=torch.stack([r['exact'][weeks][0].to(device) for r in group['records']],-1)
    neural=torch.stack(terminal,-1)
    # Current recovery harness uses a uniform discrete prior over joint cells.
    # Store it explicitly; later market priors must be supplied identically.
    prior=group.get('inference_log_prior')
    if prior is not None:prior=prior.to(device)
    loss,per_history=posterior_kl(exact,neural,prior)
    if backward:
        (weight*loss).backward()
        for record,leaf in zip(group['records'],leaves):
            if len(leaf):query_logs(actor,record['world'],record['plan'],device,chunk,leaf.grad)
    detail=dict(history_loss=float(loss.detach()),posterior_kl=float(loss.detach()),weeks=weeks,histories=group['histories'],
        per_history_kl=per_history.detach().cpu().tolist(),objective='KL(exact joint posterior || neural joint posterior), terminal only',
        initial_stock_prior=group.get('initial_prior','Uniform over candidate stock grid, identical to selection inference'))
    if metrics:
        if prior is not None and not bool((prior==prior[0]).all()):raise ValueError('Recovery summary currently supports only the harness uniform prior.')
        detail['recovery']=inference_metrics(exact.detach().cpu(),neural.detach().cpu(),group)
    return loss,detail
