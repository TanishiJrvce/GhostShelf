"""Bounded batched exact-policy solves for offline stationary-window targets."""
from dataclasses import replace, asdict
import numpy as np
import torch
from phase4_complete_world import complete_world, prepare_complete
from phase4_joint_value import soft_policy_from_table
from phase4_history_data import independent_world, full_menus
from phase4_window_history import stationary_joint, compact_windows


@torch.no_grad()
def batched_control(models):
    shapes = {(m['s'], m['a']) for m in models}
    if len(shapes) != 1:
        raise ValueError('Batch only candidates sharing state/action dimensions.')
    states = models[0]['s']
    device = models[0]['cost'].device
    values = torch.zeros((len(models), 3, states), dtype=torch.float64, device=device)
    policies = [soft_policy_from_table(m, v)[:2] for m, v in zip(models, values)]
    def evaluate_batch(policies):
        matrices, rewards = [], []
        for m, (policy, logs) in zip(models, policies):
            local = torch.zeros((3, states, states), dtype=torch.float64, device=device)
            for index, weight in zip(m['corners'], m['weights']):
                local.scatter_add_(2, index[None].expand(3, -1, -1), policy*weight[None])
            transition = m['world']['transition'][0].double()
            transition = transition / transition.sum(-1, keepdim=True)
            kernel = torch.einsum('rij,rt->ritj', local, transition).reshape(3*states, 3*states)
            clean = torch.where(torch.isfinite(logs), logs, torch.zeros_like(logs))
            rewards.append((policy*(m['cost']+m['world']['sigma'][0].double()*clean)).sum(-1).reshape(3*states))
            matrices.append(torch.eye(3*states, device=device, dtype=torch.float64)-m['world']['beta'][0].double()*kernel)
        result = torch.linalg.solve(torch.stack(matrices), torch.stack(rewards)[..., None])[..., 0].reshape(-1, 3, states)
        return result - result[:, :1, :1]
    for iteration in range(1, 101):
        values = evaluate_batch(policies)
        updated = [soft_policy_from_table(m, v)[:2] for m, v in zip(models, values)]
        change = max(float((a[0]-b[0]).abs().sum(-1).max()/2) for a,b in zip(updated, policies))
        policies = updated
        if change <= 1e-7:
            break
    else:
        raise RuntimeError('Batched exact control failed its unchanged policy convergence tolerance.')
    values = evaluate_batch(policies)
    # Match the scalar target's per-price value gauge exactly.
    values = values - values[:, :, :1]
    return [soft_policy_from_table(m, v)[:2] for m,v in zip(models, values)], iteration


def record_from_model(scenario, menus, world, metadata, model, policy, logs):
    columns = torch.nonzero(model['valid'].any((0, 1)), as_tuple=False)[:, 0]
    actions = model['actions'][columns]
    quantities = torch.stack([world['quantities'][0,k,actions[:,k]] for k in range(3)], -1)
    transition = world['transition'][0].double()
    transition = transition / transition.sum(-1, keepdim=True)
    return dict(world={k:v.cpu() for k,v in world.items()}, inventory=model['inventory'].cpu(),
                physical_quantities=quantities.cpu(), next_indices=model['next'][:,columns].cpu(),
                transition=transition.cpu(), teacher_logs=logs[:,:,columns].cpu(), teacher=policy[:,:,columns].cpu(),
                scenario=asdict(scenario), menus=menus, menu_metadata=metadata)


@torch.no_grad()
def window_world(seed, device='cpu', paths=8, candidate_batch=2):
    if candidate_batch < 1:
        raise ValueError('Positive candidate batch required.')
    rng = np.random.default_rng(seed)
    base = independent_world(seed+3, 3)
    menus = full_menus(base, 0, rng)
    usages = np.arange(.5, base.items[0].capacity/2+.01, .5).tolist()
    costs = np.arange(0, 4.01, .5).tolist()
    candidates = [replace(base, items=(replace(base.items[0], usage=usage),)+base.items[1:], shared_order_cost=k)
                  for usage in usages for k in costs]
    truth_index = int(rng.integers(len(candidates)))
    records, joints, diagnostics = [], [], []
    for start in range(0, len(candidates), candidate_batch):
        scenarios = candidates[start:start+candidate_batch]
        compiled = [complete_world(s, menus, device) for s in scenarios]
        models = [prepare_complete(w) for w,_ in compiled]
        targets, iterations = batched_control(models)
        for scenario,(w,metadata),m,(p,logs) in zip(scenarios,compiled,models,targets):
            record = record_from_model(scenario, menus, w, metadata, m, p, logs)
            joint, check = stationary_joint(record)
            diagnostics.append(dict(control_iterations=iterations, stationary=check))
            records.append(record)
            joints.append(joint)
        del compiled, models, targets
    result = compact_windows(records, joints, truth_index, seed, (usages, costs), paths, device)
    result['target_checks'] = diagnostics
    return result
