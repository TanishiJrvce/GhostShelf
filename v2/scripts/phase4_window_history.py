"""Cached 52-week history supervision with candidate-specific exact stock priors.

The stationary distribution is joint in observed price and hidden stock. Each
candidate conditions its own prior on the first observed price; neither model
is given the true hidden starting stock. Selection retains its 156-week prior.
"""
import numpy as np
import torch
from phase4_stationary import stationary
from phase4_history_data import reference_from_record
from phase4_observed_history import compile_observations, query_logs
from phase4_history_objective import history_agreement
from phase4_logbeliefs import log_belief_agreement

PREFIXES = (1, 2, 4, 13, 52)


def stationary_joint(record):
    m = reference_from_record(record)
    policy = record['teacher'].numpy()
    regimes, states, _ = policy.shape
    local = np.zeros((regimes, states, states), dtype=np.float64)
    for price in range(regimes):
        for stock in range(states):
            local[price, stock] = np.bincount(m['next_indices'][stock], weights=policy[price, stock], minlength=states)
    kernel = (local[:, :, None, :] * m['price_transition'][:, None, :, None]).reshape(regimes * states, regimes * states)
    if abs(kernel.sum(-1) - 1).max() > 100 * np.finfo(float).eps * regimes * states:
        raise RuntimeError('Exact stationary history kernel is not stochastic.')
    probability, diagnostic = stationary(kernel)
    return probability.reshape(regimes, states), diagnostic


def simulate_stationary(record, joint, count, seed):
    rng = np.random.default_rng(seed)
    m = reference_from_record(record)
    states = len(m['inventory'])
    initial = rng.choice(joint.size, count, p=joint.reshape(-1))
    price, stock = initial // states, initial % states
    quantities, prices = [], []
    for _ in range(156):
        cdf = record['teacher'].numpy()[price, stock].cumsum(-1)
        cdf[:, -1] = 1
        action = (rng.random(count)[:, None] > cdf).sum(-1)
        quantities.append(m['quantities'][action])
        prices.append(price.copy())
        stock = m['next_indices'][stock, action]
        cdf = m['price_transition'][price].cumsum(-1)
        cdf[:, -1] = 1
        price = (rng.random(count)[:, None] > cdf).sum(-1)
    q, p = np.stack(quantities, 1), np.stack(prices, 1)
    # These are three correlated windows per base history, not 3x independent histories.
    return np.concatenate([q[:, t:t+52] for t in (0, 52, 104)]), np.concatenate([p[:, t:t+52] for t in (0, 52, 104)])


def score_windows(scores, plan):
    device = scores.device
    lookup = plan['lookup'].to(device).long()
    alive = plan['alive'].to(device)
    initial = plan['initial_log_prior'].to(device)
    values = torch.cat((scores.new_zeros(1), scores))[lookup].cumsum(1)
    n, weeks, states = lookup.shape
    saved = {}
    for prefix in PREFIXES:
        if prefix > weeks:
            continue
        logs = (values[:, prefix-1] + initial).masked_fill(~alive[:, prefix-1], -torch.inf)
        exists = torch.isfinite(logs).any(-1)
        safe = torch.where(exists[:, None], logs, torch.zeros_like(logs))
        partition = torch.logsumexp(safe, -1)
        score = torch.where(exists, partition, -torch.inf)
        normalized = torch.where(exists[:, None], safe-partition[:, None], -torch.inf)
        destination = plan['destinations'][prefix].to(device).long()
        belief = scores.new_zeros((n, states)).scatter_add(1, destination, normalized.exp())
        maximum = scores.new_full((n, states), -torch.inf).scatter_reduce(1, destination, normalized, reduce='amax', include_self=True)
        anchor = maximum.gather(1, destination)
        anchor = torch.where(torch.isfinite(anchor), anchor, torch.zeros_like(anchor))
        mass = scores.new_zeros((n, states)).scatter_add(1, destination, (normalized-anchor).exp())
        positive = mass > 0
        logbelief = torch.where(positive, torch.where(positive, mass, torch.ones_like(mass)).log()+maximum, -torch.inf)
        saved[prefix] = score, belief, logbelief
    return saved


def compact_windows(records, joints, truth_index, seed, coordinates, paths=8, device='cpu'):
    quantities, prices = simulate_stationary(records[truth_index], joints[truth_index], paths, seed+100000)
    rows = []
    for record, joint in zip(records, joints):
        plan, teacher = compile_observations(record, quantities, prices, PREFIXES)
        mass = joint.sum(-1)
        if (mass[prices[:, 0]] <= 0).any():
            raise RuntimeError('Observed price has zero stationary mass under candidate; no prior floor.')
        prior = joint[prices[:, 0]] / mass[prices[:, 0], None]
        logs = np.full_like(prior, -np.inf)
        np.log(prior, out=logs, where=prior > 0)
        plan['initial_log_prior'] = torch.as_tensor(logs, dtype=torch.float64)
        scored = score_windows(teacher.to(device), plan)
        exact = {p:tuple(v.detach().cpu() for v in values) for p,values in scored.items()}
        rows.append(dict(world=record['world'], plan=plan, exact=exact))
    costs = coordinates[1]
    return dict(records=rows, grid=tuple(len(x) for x in coordinates), coordinates=coordinates,
                truth=[coordinates[0][truth_index//len(costs)], costs[truth_index%len(costs)]],
                seed=seed, products=3, histories=paths*3, base_histories=paths,
                window_weeks=52, windows_per_history=3, initial_prior='Exact candidate stationary stock conditional on observed initial price')


def window_loss(actor, group, device, backward=False, chunk=32, weight=1.):
    leaves, filtered = [], []
    for record in group['records']:
        with torch.no_grad():
            logs = query_logs(actor, record['world'], record['plan'], device, chunk).detach()
        logs.requires_grad_(backward)
        leaves.append(logs)
        filtered.append(score_windows(logs, record['plan']))
    terms, beliefs, details = [], [], {}
    for prefix in PREFIXES:
        exact = torch.stack([r['exact'][prefix][0].to(device) for r in group['records']], -1)
        neural = torch.stack([f[prefix][0] for f in filtered], -1)
        loss, parts = history_agreement(exact, neural, group['grid'], group['coordinates'])
        terms.append(loss)
        for record, values in zip(group['records'], filtered):
            score, belief, _ = record['exact'][prefix]
            valid = torch.isfinite(score).to(device)
            if bool(valid.any()):
                beliefs.append(log_belief_agreement(belief.to(device)[valid], values[prefix][2][valid]))
        details[str(prefix)] = {k:float(v.detach()) for k,v in parts.items()}
    loss = torch.stack(terms).mean() + torch.stack(beliefs).mean()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('Nonfinite stationary-window history loss.')
    if backward:
        (loss*weight).backward()
        for record, leaf in zip(group['records'], leaves):
            if len(leaf):
                query_logs(actor, record['world'], record['plan'], device, chunk, leaf.grad)
    return loss, dict(history_loss=float(loss.detach()), prefixes=details)
