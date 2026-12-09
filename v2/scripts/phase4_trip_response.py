"""Differentiable, economically justified discounted-trip response supervision."""
import torch


def discounted_trip_rate(logs,record):
    r,s,a=logs.shape;device=logs.device
    # The model outputs normalized log probabilities; this normalization only
    # removes floating-point row drift and is differentiated transparently.
    p=torch.softmax(logs,-1)
    destinations=record['next_indices'].to(device)[None].expand(r,s,a)
    local=p.new_zeros((r,s,s)).scatter_add(2,destinations,p)
    transition=record['transition'].to(device)
    kernel=(local[:,:,None,:]*transition[:,None,:,None]).reshape(r*s,r*s)
    trip=(record['physical_quantities'].to(device)>0).any(-1).to(p.dtype)
    immediate=(p*trip).sum(-1).reshape(-1)
    # Match the actual simulated beta, including its stored precision.
    beta=record['world']['beta'][0].to(device).double()
    value=torch.linalg.solve(torch.eye(r*s,device=device,dtype=p.dtype)-beta*kernel,immediate)
    return (1-beta)*value[:s].mean()


def response_loss(rates,exact_rates,grid,coordinates,sigma):
    """K monotonicity and slope agreement at fixed consumption/primitives.

    Outputs are rates in [0,1], without a learned horizon multiplier. Exact
    slopes, rather than a universal curvature limit, preserve genuine sharp
    responses at low sigma. Joint re-estimation is not constrained by this loss.
    """
    q=rates.reshape(grid);e=exact_rates.reshape(grid)
    k=torch.as_tensor(coordinates[1],device=q.device,dtype=q.dtype)/sigma
    if bool((k.diff()<=0).any()):raise ValueError('K/sigma grid must increase.')
    learned=q.diff(dim=1)/k.diff()[None];target=e.diff(dim=1)/k.diff()[None]
    monotonicity=torch.relu(learned).square().mean()
    slope_match=(learned-target).square().mean()
    rate_match=(q-e).square().mean()
    return monotonicity+slope_match+rate_match,dict(monotonicity=monotonicity,slope_match=slope_match,rate_match=rate_match)
