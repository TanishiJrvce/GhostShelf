"""Whole-trip mixture actor using joint values and sigma-unit learned scores."""
import phase4_runtime
import torch
from torch import nn
from phase4_basket import TripPolicy, local_economics, safe_logsumexp, take_world
from phase4_value_actor import continuation_features as table_features
from phase4_joint_value import baseline_at
from phase4_sigma_critic import cache_table, effect_table


def delta_table(critic, m):
    cached = m.get('cached') or cache_table(m)
    return cached['sigma']*effect_table(critic, cached)


def direct_future(critic, w, stock, price, local):
    """Four physical anchor counterfactuals, with bounded query memory.

    No joint grid, Bellman update, or Cartesian basket enumeration is used.
    The computation is quadratic in products; query chunks bound memory rather
    than restricting the menu or discarding products.
    """
    b, j, a = local['after'].shape
    cap = w['context'][:, :, 5]; usage = w['context'][:, :, 4]
    skip = local['after'][:, :, 0]
    best = local['base_q'].masked_fill(~local['feasible'], torch.inf).argmin(-1)
    solo = torch.gather(local['after'], 2, best[:, :, None])[:, :, 0]
    full = local['after'].masked_fill(~local['feasible'], -torch.inf).max(-1).values
    current = torch.gather(w['context'][:, :, 15:18], 2, price[:, None, None].expand(b, j, 1))[:, :, 0]*w['money']
    clock = torch.sqrt(torch.clamp(2*w['shared']/(w['context'][:, :, 2]*current*usage).sum(-1), min=1))
    desired = torch.minimum(torch.clamp(usage*clock[:, None]-usage, min=0), cap-usage)
    ids = (local['after']-desired[:, :, None]).abs().masked_fill(~local['feasible'], torch.inf).argmin(-1)
    synced = torch.gather(local['after'], 2, ids[:, :, None])[:, :, 0]
    transition = w['transition'].double(); transition = transition/transition.sum(-1, keepdim=True)
    rows = torch.arange(b, device=stock.device)
    probability = transition[rows, price]
    result = []
    for anchor in (skip, solo, full, synced):
        columns = []
        for item in range(j):
            states = anchor[:, None, :].expand(b, a, j).clone()
            states[:, :, item] = torch.minimum(local['after'][:, item], cap[:, item, None])
            owners = rows.repeat_interleave(a); states = states.reshape(-1, j)
            pieces = []
            for start in range(0, len(states), 512):
                owner = owners[start:start+512]; part = take_world(w, owner)
                # Physics/cash arithmetic is float64; the frozen neural model's
                # continuous state inputs use its float32 compute dtype.
                inventory = states[start:start+512].float(); expected = torch.zeros(len(owner), device=stock.device, dtype=torch.float64)
                for regime in range(3):
                    r = torch.full((len(owner),), regime, device=stock.device, dtype=torch.long)
                    base, _ = baseline_at(part, inventory, r)
                    effect = critic(part, inventory, r)-(base*part['money']).sum(-1)
                    expected = expected+probability[owner, regime]*effect
                pieces.append(expected)
            columns.append(torch.cat(pieces).reshape(b, a))
        result.append(torch.stack(columns, 1))
    result = torch.stack(result, 1)
    return result-result[:, :, :, :1]


class SigmaTripPolicy(TripPolicy):
    version = 'sigma_actor_v1'

    def __init__(self, width=64, plans=4):
        if plans != 4: raise ValueError('The four physical counterfactual plans are explicit.')
        super().__init__(width, plans); self.width = width
        self.action = nn.Sequential(nn.Linear(2*width+7, width), nn.Tanh(), nn.Linear(width, plans))
        nn.init.zeros_(self.action[-1].weight); nn.init.zeros_(self.action[-1].bias)
        nn.init.zeros_(self.mixture.weight); nn.init.zeros_(self.mixture.bias)

    def distribution(self, w, stock, price, critic=None, table=None, future=None):
        local = local_economics(w, stock, price)
        item, global_state = self.features(w, stock, price)
        _, zero_global = self.features({**w, 'shared': torch.zeros_like(w['shared'])}, stock, price)
        b, j, a = local['quantities'].shape
        if future is None:
            if critic is None: raise ValueError('A frozen joint critic or precomputed future features is required.')
            future = table_features(critic, w, stock, price, local, table) if table is not None else direct_future(critic, w, stock, price, local)
        normalized = (future/w['sigma'].double()[:, None, None, None]).permute(0, 2, 3, 1).float()
        cap = w['context'][:, :, 5]; usage = w['context'][:, :, 4]
        physical = torch.stack((local['quantities']/cap[:, :, None], local['after']/cap[:, :, None],
                                local['short']/usage[:, :, None]), -1).float()
        def scores(global_features, future_features):
            inputs = torch.cat((item[:, :, None].expand(b, j, a, -1),
                global_features[:, None, None].expand(b, j, a, -1), physical, future_features), -1)
            return self.action(inputs).permute(0, 3, 1, 2).double()
        residual = scores(global_state, normalized)-scores(zero_global, torch.zeros_like(normalized))
        sigma = w['sigma'].double()
        logits = -local['base_q'][:, None]/sigma[:, None, None, None]
        logits = logits-w['beta'].double()[:, None, None, None]*future/sigma[:, None, None, None]+residual
        logits = logits.masked_fill(~local['feasible'][:, None], -torch.inf)
        logits = logits-torch.logsumexp(logits, -1, keepdim=True)
        zero = logits[:, :, :, 0]
        weights = torch.log_softmax(self.mixture(global_state).double(), -1)+zero.sum(-1)
        weights = weights-torch.logsumexp(weights, -1, keepdim=True)
        logits = logits-zero[:, :, :, None]
        z = torch.logsumexp(logits, -1); positive = safe_logsumexp(logits[:, :, :, 1:], -1)
        suffix = torch.flip(torch.cumsum(torch.flip(z, (-1,)), -1), (-1,))-z
        first = positive+suffix; nonempty = safe_logsumexp(first, -1)
        trip_adjust = (self.trip(global_state)-self.trip(zero_global)).double()[:, 0]
        charge = -w['shared'].double()/sigma+trip_adjust
        score = safe_logsumexp(weights+nonempty, -1)+charge
        return dict(logits=logits, logweights=weights, first=first, nonempty=nonempty,
            nonempty_score=score, logz=torch.nn.functional.softplus(score), charge=charge, local=local)


def policy_table(actor, critic, m, future=None, indices=None):
    if indices is None: indices = torch.arange(len(m['stocks']), device=m['stocks'].device)
    table = delta_table(critic, m) if future is None else None
    logs = []
    for ids in indices.split(128):
        w = take_world(m['expanded'], ids)
        d = actor.distribution(w, m['stocks'][ids], m['prices'][ids], critic, table,
                               None if future is None else future[ids])
        logs.append(actor.log_prob(d, m['actions'][None].expand(len(ids), -1, -1)))
    logs = torch.cat(logs)
    if len(indices) == len(m['stocks']): logs = logs.reshape(3, m['s'], m['a'])
    return logs.exp(), logs


@torch.no_grad()
def cache_future(critic, m):
    table = delta_table(critic, m); chunks = []
    for ids in torch.arange(len(m['stocks']), device=m['stocks'].device).split(128):
        w = take_world(m['expanded'], ids)
        local = local_economics(w, m['stocks'][ids], m['prices'][ids])
        chunks.append(table_features(critic, w, m['stocks'][ids], m['prices'][ids], local, table))
    return torch.cat(chunks)
