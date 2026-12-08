"""Batched neural evaluation and bounded physics caching for sigma-unit RL."""
from collections import OrderedDict
import phase4_runtime
import torch
from phase4_joint import prepare
from phase4_joint_value import soft_policy_from_table
from phase4_sigma_critic import cache_table, zero_k


def tensor_bytes(value, seen=None):
    if seen is None: seen = set()
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage(); key = (str(value.device), storage.data_ptr())
        if key in seen: return 0
        seen.add(key); return storage.nbytes()
    if isinstance(value, dict): return sum(tensor_bytes(v, seen) for v in value.values())
    return 0


class WorkspaceCache:
    def __init__(self, collections, device, budget_bytes):
        self.collections = collections; self.device = device; self.budget = budget_bytes
        self.entries = OrderedDict(); self.bytes = 0

    @torch.no_grad()
    def get(self, products, index):
        key = products, index
        if key in self.entries:
            m, size = self.entries.pop(key); self.entries[key] = m, size; return m
        data = self.collections[products]
        w = {k: v.to(self.device) for k, v in data['worlds'][index].items()}
        m = prepare(w)
        if not all(bool(torch.all(weight == 0)) for weight in m['weights'][1:]):
            raise RuntimeError('Compact training physics would discard a nonzero interpolation weight.')
        m.pop('corners'); m.pop('weights')
        m['expanded'] = {k: v.expand(len(m['stocks']), *v.shape[1:]) for k, v in w.items()}
        cached = cache_table(m)
        teacher, logs, _ = soft_policy_from_table(m, data['targets'][index].to(self.device))
        _, _, base_q = soft_policy_from_table(m, cached['base'])
        m.update(cached=cached, teacher=teacher, base_logits=-base_q/cached['sigma'],
                 entropy=-(teacher*torch.where(torch.isfinite(logs), logs, 0)).sum(-1).mean(),
                 setting=index, products=products)
        size = tensor_bytes(m)
        while self.entries and self.bytes+size > self.budget:
            _, (_, old) = self.entries.popitem(last=False); self.bytes -= old
        if size <= self.budget:
            self.entries[key] = m, size; self.bytes += size
        return m


def effect_tables(critic, workspaces):
    """One neural batch for equal-product worlds of different grid sizes."""
    if not workspaces: return []
    if len({m['world']['money'].shape[1] for m in workspaces}) != 1:
        raise ValueError('Group neural batches by product count; do not pad economic items.')
    current = [m['cached']['current'] for m in workspaces]
    anchors = [m['cached']['anchor'] for m in workspaces]
    groups = current+[zero_k(v) for v in current]+anchors+[zero_k(v) for v in anchors]
    bundle = {key: torch.cat([v[key] for v in groups]) for key in groups[0]}
    raw = critic.raw(bundle).double()
    lengths = [len(m['stocks']) for m in workspaces]; total = sum(lengths); count = len(workspaces)*3
    stock_effect = raw[:total]-raw[total:2*total]
    anchor = raw[2*total:2*total+count]-raw[2*total+count:]
    result = []; start = 0
    for i, (m, length) in enumerate(zip(workspaces, lengths)):
        value = stock_effect[start:start+length]-anchor[3*i+m['prices']]
        result.append(value.reshape(3, m['s'])); start += length
    return result


def policy_from_effect(effect, m):
    transition = m['world']['transition'][0].double()
    transition = transition/transition.sum(-1, keepdim=True)
    future = torch.einsum('rt,tsa->rsa', transition, effect[:, m['next']])
    logits = m['base_logits']-m['world']['beta'][0].double()*future
    logs = torch.log_softmax(logits.masked_fill(~m['valid'], -torch.inf), -1)
    return logs.exp(), logs


def policy_update(critic, workspaces, optimizer):
    optimizer.zero_grad(); objective = 0.
    # Accumulate product-count groups before one optimizer step. This retains
    # the exact 32-world objective while bounding retained autograd memory.
    for products in sorted({m['products'] for m in workspaces}):
        group = [m for m in workspaces if m['products'] == products]
        effects = effect_tables(critic, group); losses = []
        for m, effect in zip(group, effects):
            _, logs = policy_from_effect(effect, m)
            clean = torch.where(torch.isfinite(logs), logs, 0)
            losses.append((-(m['teacher']*clean).sum(-1).mean()-m['entropy'])/len(workspaces))
        loss = torch.stack(losses).sum()
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite 32-world policy-agreement loss.')
        loss.backward(); objective += float(loss.detach())
    if not all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None):
        raise RuntimeError('Nonfinite batched sigma-critic gradient.')
    gradient = float(torch.nn.utils.clip_grad_norm_(critic.parameters(), 10))
    optimizer.step(); return objective, gradient


@torch.no_grad()
def assess(critic, cache, limit=None):
    import numpy as np
    records = []; groups = {}
    for products, data in cache.collections.items():
        count = len(data['worlds']) if limit is None else min(limit, len(data['worlds']))
        scores = []
        for start in range(0, count, 8):
            workspaces = [cache.get(products, i) for i in range(start, min(start+8, count))]
            for m, effect in zip(workspaces, effect_tables(critic, workspaces)):
                p, _ = policy_from_effect(effect, m)
                score = float((p-m['teacher']).abs().sum(-1).mean()/2)
                scores.append(score); records.append(dict(products=products, setting=m['setting'], mean_tv=score))
        groups[str(products)] = dict(settings=count, mean_tv=float(np.mean(scores)),
            percentile95_tv=float(np.quantile(scores, .95)), worst_tv=max(scores))
    return dict(passed=all(r['mean_tv'] <= .03 and r['percentile95_tv'] <= .10 for r in groups.values()),
                by_products=groups, records=records)
