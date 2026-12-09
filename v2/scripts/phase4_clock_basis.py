"""Exact single-product bridge costs for shared future-visit templates.

Each template postpones the next ordering opportunity by t periods and uses
the independent soft value thereafter. Costs remain additive within a template;
the common visit interval supplies coordination. These are policy features,
not a claim that the buyer is forced to follow a particular future calendar.
"""
import phase4_runtime
import torch
from phase4_energy_actor import local_economics


def bridge_profiles(w, stock, price):
    local = local_economics(w, stock, price)
    c = w['context'].double(); money = w['money'].double()
    b, j, a = local['quantities'].shape
    horizon = int(torch.ceil((c[:, :, 5]/c[:, :, 4]).max()).detach())
    if horizon < 1: raise ValueError('The declared storage coverage must be positive.')
    available = stock.double()[:, :, None]+local['quantities']
    available = torch.where(local['feasible'], available, torch.zeros_like(available))
    beta = w['beta'].double(); usage = c[:, :, 4, None]
    price_levels = c[:, :, 15:18]*money[:, :, None]
    probability = torch.nn.functional.one_hot(price, 3).double()
    transition = w['transition'].double(); transition = transition/transition.sum(-1, keepdim=True)
    current_price = (price_levels*probability[:, None]).sum(-1)
    first_holding = c[:, :, 2, None]*current_price[:, :, None]*local['after']
    first_shortage = c[:, :, 3, None]*money[:, :, None]*local['short']
    cash_and_line = local['cost']-first_holding-first_shortage
    running = torch.zeros_like(cash_and_line); profiles = []; ending = []
    grid = w['base_values'].shape[-1]
    for t in range(1, horizon+1):
        after = torch.clamp(available-usage*t, min=0)
        before = torch.clamp(available-usage*(t-1), min=0)
        shortage = torch.clamp(usage-before, min=0)
        expected_price = (price_levels*probability[:, None]).sum(-1)
        period = c[:, :, 2, None]*expected_price[:, :, None]*after+c[:, :, 3, None]*money[:, :, None]*shortage
        running = running+beta[:, None, None]**(t-1)*period
        probability = torch.einsum('br,brt->bt', probability, transition)
        x = (after/.5).clamp(0, grid-1); low = x.floor().long(); high = (low+1).clamp(max=grid-1)
        fraction = x-low
        values = w['base_values'].double()
        lower = torch.gather(values, 3, low[:, :, None].expand(b, j, 3, a))
        upper = torch.gather(values, 3, high[:, :, None].expand(b, j, 3, a))
        future = ((lower*(1-fraction[:, :, None])+upper*fraction[:, :, None])*probability[:, None, :, None]).sum(2)*money[:, :, None]
        total = cash_and_line+running+beta[:, None, None]**t*future
        extra = total-local['base_q']
        profiles.append(extra-extra[:, :, :1]); ending.append(after)
    extra = torch.stack(profiles, 1)
    if float(extra[:, 0].detach().abs().masked_fill(~local['feasible'], 0).max()) > 1e-5:
        raise RuntimeError('The one-period bridge must reproduce the independent continuation exactly.')
    return dict(extra=extra, after=torch.stack(ending, 1), horizon=horizon, local=local)
