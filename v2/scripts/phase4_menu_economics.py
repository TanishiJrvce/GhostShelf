"""Lossless variable-tier/pack menu primitives and differentiable single DP.

Menu costs are compiled independently of neural feature dimensions. An action
is a physical order or a vector of listing counts; equal quantities from
different pack compositions remain separate economic choices.
"""
from itertools import product
import math
import phase4_runtime
import torch
from phase2_schedule import total_cost
from phase4_joint_value import baseline_at


def context_from_menus(world,menus):
    """Truthful primary-regime descriptors; full cash tensors stay authoritative.

    The compact fields describe the first tier and first two listings only.
    All additional tiers/compositions remain in the full menu encoding. Never
    leave stale descriptors from a scenario whose menu has been replaced.
    """
    c=world['context'].clone();kinds={'flat':27,'case':28,'all_units':29,'incremental':30,'pack':31}
    if len(menus)!=c.shape[1]:raise ValueError('Supply menus for every product.')
    for item,regimes in enumerate(menus):
        menu=regimes[0];kind=menu['model']
        if kind=='flat' and float(c[0,item,10])>1:kind='case'
        if kind not in kinds:raise ValueError('Unresolved menu cannot supply decoder features.')
        c[0,item,8:10]=0;c[0,item,11:15]=0;c[0,item,27:32]=0;c[0,item,kinds[kind]]=1
        if menu.get('breaks'):
            c[0,item,8]=menu['breaks'][0];c[0,item,9]=menu['discounts'][0]/menu['base_price']
        if kind=='pack':
            for slot,listing in enumerate(sorted(menu['packs'],key=lambda p:p['quantity'])[:2]):
                c[0,item,11+2*slot]=listing['quantity'];c[0,item,12+2*slot]=listing['cost']/world['money'][0,item]
    return c


def compile_menu(menus, capacity, order_multiple=1.):
    if len(menus) != 3 or capacity <= 0 or order_multiple <= 0:
        raise ValueError('Specify three price-state menus and positive physical capacity/order unit.')
    if any(m['model'] == 'unresolved' for m in menus):
        raise ValueError('An unresolved frozen menu cannot supply behavioral costs.')
    pack = any(m['model'] == 'pack' for m in menus)
    if pack and not all(m['model'] == 'pack' for m in menus):
        raise ValueError('A pack/whole-unit regime change needs an explicit common listing identity.')
    if pack:
        sizes = sorted({float(p['quantity']) for m in menus for p in m['packs']})
        if any(q <= 0 for q in sizes): raise ValueError('Pack contents must be positive.')
        labels = [counts for counts in product(*(range(math.floor(capacity/q)+1) for q in sizes))
                  if sum(n*q for n, q in zip(counts, sizes)) <= capacity+1e-9]
        q = [sum(n*u for n, u in zip(counts, sizes)) for counts in labels]
        cash = []; valid = []
        for menu in menus:
            prices = {float(p['quantity']): float(p['cost']) for p in menu['packs']}
            valid.append([all(count == 0 or size in prices for size, count in zip(sizes, counts)) for counts in labels])
            cash.append([sum(count*prices.get(size, 0.) for size, count in zip(sizes, counts)) for counts in labels])
    else:
        q = [i*order_multiple for i in range(math.floor(capacity/order_multiple)+1)]
        labels = [(value,) for value in q]
        cash = [[total_cost(menu, value) for value in q] for menu in menus]
        valid = [[True]*len(q) for _ in menus]
        sizes = []
    cash = torch.tensor(cash, dtype=torch.float64)
    if not bool(torch.isfinite(cash).all()) or bool(torch.any(cash < 0)):
        raise ValueError('The supplied menu implies nonfinite or negative acquisition costs.')
    return dict(quantities=torch.tensor(q, dtype=torch.float32),
        cash=cash, action_valid_by_regime=torch.tensor(valid),
        labels=labels, pack_sizes=sizes, source_breaks=[list(m.get('breaks', [])) for m in menus])


def single_model(context, quantities, cash, action_valid, stocks, state_valid):
    """All costs in per-product base-price units; no shared trip cost here."""
    c = context.double(); q = quantities.double(); stock = stocks.double()
    available = stock[:, :, None]+q[:, None]
    physical = available <= c[:, 5, None, None]+1e-8
    valid = physical[:, None]&action_valid[:, :, None]&state_valid[:, None, :, None]
    valid = valid.clone(); valid[:, :, :, 0] |= ~state_valid[:, None]
    after = torch.clamp(available-c[:, 4, None, None], min=0)
    short = torch.clamp(c[:, 4, None, None]-available, min=0)
    after = torch.where(physical, after, torch.zeros_like(after))
    prices = c[:, 15:18]
    cost = cash.double()[:, :, None]+c[:, 1, None, None, None]*(q[:, None, None] > 0)
    cost = cost+c[:, 2, None, None, None]*prices[:, :, None, None]*after[:, None]
    cost = cost+c[:, 3, None, None, None]*short[:, None]
    grid = stock.shape[1]; x = after/.5
    low = x.floor().long().clamp(0, grid-1); high = (low+1).clamp(max=grid-1)
    fraction = torch.where(high == low, torch.zeros_like(x), x-low)
    transition = c[:, 18:27].reshape(-1, 3, 3); transition = transition/transition.sum(-1, keepdim=True)
    return dict(cost=cost, valid=valid, low=low, high=high, fraction=fraction,
                transition=transition, beta=c[:, 7], sigma=c[:, 6], state_valid=state_valid)


def single_policy(value, m):
    b, r, s = value.shape; a = m['low'].shape[-1]
    low = torch.gather(value, 2, m['low'].reshape(b, 1, -1).expand(b, r, -1)).reshape(b, r, s, a)
    high = torch.gather(value, 2, m['high'].reshape(b, 1, -1).expand(b, r, -1)).reshape(b, r, s, a)
    future = torch.einsum('brt,btsa->brsa', m['transition'], low*(1-m['fraction'][:, None])+high*m['fraction'][:, None])
    q = m['cost']+m['beta'][:, None, None, None]*future
    logs = torch.log_softmax((-q/m['sigma'][:, None, None, None]).masked_fill(~m['valid'], -torch.inf), -1)
    return logs.exp(), logs


def single_evaluate(policy, logs, m, counts=False):
    b, r, s, a = policy.shape
    low = m['low'][:, None].expand(b, r, s, a); high = m['high'][:, None].expand(b, r, s, a)
    local = torch.zeros((b, r, s, s), dtype=torch.float64, device=policy.device)
    local = local.scatter_add(-1, low, policy*(1-m['fraction'][:, None]))
    local = local.scatter_add(-1, high, policy*m['fraction'][:, None])
    kernel = torch.einsum('brij,brt->britj', local, m['transition']).reshape(b, r*s, r*s)
    if counts:
        reward = (policy*(m['quantities'][:, None, None] > 0)).sum(-1).reshape(b, r*s)
    else:
        clean = torch.where(torch.isfinite(logs), logs, 0)
        reward = (policy*(m['cost']+m['sigma'][:, None, None, None]*clean)).sum(-1).reshape(b, r*s)
    value = torch.linalg.solve(torch.eye(r*s, dtype=torch.float64, device=policy.device)[None]-
                m['beta'][:, None, None]*kernel, reward[:, :, None])[:, :, 0].reshape(b, r, s)
    return value


def independent_values(context, quantities, cash, action_valid, stocks, state_valid):
    """Differentiable policy evaluation; all variable menu options are retained."""
    m = single_model(context, quantities, cash, action_valid, stocks, state_valid)
    m['quantities'] = quantities
    value = torch.zeros((len(context), 3, stocks.shape[1]), dtype=torch.float64, device=context.device)
    for iteration in range(1, 101):
        policy, logs = single_policy(value, m)
        value = single_evaluate(policy, logs, m)
        updated, updated_logs = single_policy(value, m)
        change = ((updated-policy).abs().sum(-1)/2).masked_fill(~state_valid[:, None], 0).max()
        if float(change.detach()) <= 1e-8:
            counts = single_evaluate(updated, updated_logs, m, counts=True)
            return value-value[:, :, :1], counts, iteration
    raise RuntimeError('The complete-menu independent DP did not converge.')


def local_economics(w, stock, price):
    c = w['context'].double(); q = w['quantities'].double(); money = w['money'].double()
    b, j, a = q.shape
    rows = torch.arange(b, device=q.device)[:, None]; items = torch.arange(j, device=q.device)[None]
    current_price = c[rows, items, 15+price[:, None]]*money
    available = stock.double()[:, :, None]+q
    after = torch.clamp(available-c[:, :, 4, None], min=0)
    short = torch.clamp(c[:, :, 4, None]-available, min=0)
    valid = w['action_valid_by_regime'][rows, items, price[:, None]]&(available <= c[:, :, 5, None]+1e-8)
    cash = w['cash'][rows, items, price[:, None]].double()
    cost = cash+c[:, :, 1, None]*money[:, :, None]*(q > 0)
    cost = cost+c[:, :, 2, None]*current_price[:, :, None]*after+c[:, :, 3, None]*money[:, :, None]*short
    grid = w['base_values'].shape[-1]; x = (after/.5).clamp(0, grid-1)
    low = x.floor().long(); high = (low+1).clamp(max=grid-1); fraction = x-low
    values = w['base_values'].double()
    lower = torch.gather(values, 3, low[:, :, None].expand(b, j, 3, a))
    upper = torch.gather(values, 3, high[:, :, None].expand(b, j, 3, a))
    interpolated = lower*(1-fraction[:, :, None])+upper*fraction[:, :, None]
    transition = w['transition'].double(); transition = transition/transition.sum(-1, keepdim=True)
    future = (interpolated*transition[torch.arange(b, device=q.device), price][:, None, :, None]).sum(2)*money[:, :, None]
    return dict(cost=cost, feasible=valid, after=after, short=short, quantities=q,
                base_q=cost+w['beta'].double()[:, None, None]*future)
