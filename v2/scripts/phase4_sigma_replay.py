"""Vectorized whole-trip policy improvement replay with variable menu sizes."""
import phase4_runtime
import torch
from torch.nn.functional import pad
from phase4_basket import take_world
from phase4_sigma_actor import cache_future


@torch.no_grad()
def record(critic, m):
    return dict(world={k: v.cpu() for k, v in m['world'].items()}, stocks=m['stocks'].cpu(),
        prices=m['prices'].cpu(), actions=m['actions'].cpu(),
        teacher=m['teacher'].reshape(-1, m['a']).float().cpu(),
        future=cache_future(critic, m).float().cpu(), products=m['world']['money'].shape[1],
        action_columns=m['world']['quantities'].shape[-1])


def collate(records, selections, device):
    if not records or len(records) != len(selections): raise ValueError('Supply records and their selected stock rows.')
    products = records[0]['products']
    if any(r['products'] != products for r in records): raise ValueError('Group replay batches by product count.')
    actions = max(r['action_columns'] for r in records)
    grid = max(r['world']['base_values'].shape[-1] for r in records)
    packed = {key: [] for key in records[0]['world']}; stocks = []; prices = []; future = []; target = []
    for r, ids in zip(records, selections):
        w = r['world']; count = len(ids); missing = actions-r['action_columns']
        for key, value in w.items():
            if key in ('base_values', 'base_trips'): value = pad(value, (0, grid-value.shape[-1]))
            elif key in ('quantities', 'action_valid'): value = pad(value, (0, missing))
            elif key == 'pack_counts': value = pad(value, (0, 0, 0, missing))
            packed[key].append(value.expand(count, *value.shape[1:]))
        stocks.append(r['stocks'][ids]); prices.append(r['prices'][ids])
        future.append(pad(r['future'][ids], (0, missing)))
        indices = torch.zeros(len(r['actions']), dtype=torch.long)
        for item in range(products): indices = indices*actions+r['actions'][:, item]
        teacher = torch.zeros((count, actions**products), dtype=torch.float32)
        teacher[:, indices] = r['teacher'][ids]; target.append(teacher)
    w = {key: torch.cat(value).to(device) for key, value in packed.items()}
    action_set = torch.cartesian_prod(*(torch.arange(actions, device=device) for _ in range(products))).reshape(-1, products)
    return dict(world=w, stock=torch.cat(stocks).to(device), price=torch.cat(prices).to(device),
        future=torch.cat(future).double().to(device), target=torch.cat(target).double().to(device), actions=action_set)


def predict(actor, batch):
    distribution = actor.distribution(batch['world'], batch['stock'], batch['price'], future=batch['future'])
    actions = batch['actions'][None].expand(len(batch['stock']), -1, -1)
    logs = actor.log_prob(distribution, actions)
    return logs.exp(), logs


def update(actor, grouped_batches, optimizer):
    optimizer.zero_grad(); total = sum(len(b['stock']) for b in grouped_batches); objective = 0.
    for batch in grouped_batches:
        _, logs = predict(actor, batch); target = batch['target']
        clean = torch.where(torch.isfinite(logs), logs, 0)
        loss = (target*(target.clamp(min=1e-300).log()-clean)).sum(-1).sum()/total
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite vectorized policy-improvement replay loss.')
        loss.backward(); objective += float(loss.detach())
    finite = torch.stack([torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None]).all()
    if not bool(finite): raise RuntimeError('Nonfinite whole-trip actor gradient.')
    norm = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 10))
    optimizer.step(); return objective, norm
