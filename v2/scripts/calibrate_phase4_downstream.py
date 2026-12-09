"""Downstream decoder-error calibration, distinct from the full V2 encoder.

Joint discrete inference of product-1 usage and shared trip cost; other
parameters known. Exact synthetic histories, hidden starting stock, observed
prices/physical quantities only. Exact and neural posteriors use identical
data, prior, candidates and filter. No decoder training or gate relaxation.
"""
import argparse
import hashlib
import itertools
import json
import time
from dataclasses import replace, asdict
import phase4_runtime as rt
import numpy as np
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare, as_numpy_policy
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_sigma_actor import delta_table, cache_table
from phase4_value_actor import policy_table
from phase4_energy_actor import EnergyTripPolicy
from phase4_train_sigma_actor import feature_critic
from phase4_exact import build_mdp, solve
from run_phase4_sigma_test import peak_memory_mb

OUT = rt.OUT/'downstream_calibration'
LEVELS = (0., .25, .5, .75, 1.)
MASS_CHECKS = []


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprints():
    return dict(script=sha(rt.ROOT/'scripts/calibrate_phase4_downstream.py'),
        actor=sha(rt.OUT/'energy_actor/actor_best.pt'), critic=sha(rt.OUT/'sigma_actor_global/feature_critic.pt'))


def models(device):
    saved = torch.load(rt.OUT/'energy_actor/actor_best.pt', map_location=device, weights_only=True)
    actor = EnergyTripPolicy(saved['width']).to(device); actor.load_state_dict(saved['state_dict']); actor.eval()
    return actor, feature_critic(device)


@torch.no_grad()
def policies(scenario, actor, critic, device):
    w = value_world([scenario], device, baseline='exact'); m = prepare(w)
    value, _ = control_target(m); exact, _, _ = soft_policy_from_table(m, value)
    m['cached'] = cache_table(m)
    neural, _ = policy_table(actor, critic, m, table=delta_table(critic, m))
    p, _ = as_numpy_policy(m, exact, scenario); q, _ = as_numpy_policy(m, neural, scenario)
    mdp = build_mdp(scenario)
    for policy in (p, q):
        if not np.isfinite(policy).all() or not np.allclose(policy.sum(-1), 1, atol=1e-8, rtol=0):
            raise RuntimeError('Invalid downstream policy; do not smooth/renormalize.')
    return mdp, p, q


def histories(m, p, count, weeks, seed):
    rng = np.random.default_rng(seed); state = rng.integers(len(m['inventory']), size=count); price = np.zeros(count, dtype=int)
    quantities = []; prices = []; states = []
    for _ in range(weeks):
        cdf = p[price, state].cumsum(-1); cdf[:, -1] = 1
        action = (rng.random(count)[:, None] > cdf).sum(-1)
        quantities.append(m['quantities'][action]); prices.append(price.copy()); states.append(state.copy())
        state = m['next_indices'][state, action]
        price = (rng.random(count)[:, None] > m['price_transition'][price].cumsum(-1)).sum(-1).clip(max=2)
    return np.stack(quantities, 1), np.stack(prices, 1), np.stack(states, 1)


def likelihood(m, p, quantities, prices, burn=0):
    """Forward filter; pack compositions sharing quantities are marginalized."""
    n, weeks, j = quantities.shape; s = len(m['inventory']); a = len(m['quantities'])
    alpha = np.full((n, s), 1/s); score = np.zeros(n); alive = np.ones(n, bool)
    # Quantities reveal the purchased physical basket. Sum only compatible
    # compositions, retaining every pack identity with those quantities.
    labels, ids = np.unique(m['quantities'], axis=0, return_inverse=True)
    choices = [np.flatnonzero(ids == k) for k in range(len(labels))]
    observed = np.full((n, weeks), -1, dtype=int)
    for k, label in enumerate(labels): observed[(quantities == label).all(-1)] = k
    if (observed < 0).any(): return np.full(n, -np.inf)
    for t in range(weeks):
        next_alpha = np.zeros_like(alpha)
        for group in np.unique(observed[:, t]):
            rows = np.flatnonzero(observed[:, t] == group); actions = choices[group]
            probability = p[prices[rows, t, None, None], np.arange(s)[None, :, None], actions[None, None, :]]
            weights = alpha[rows, :, None]*probability
            destination = m['next_indices'][:, actions][None]+np.arange(len(rows))[:, None, None]*s
            next_alpha[rows] = np.bincount(destination.reshape(-1), weights=weights.reshape(-1), minlength=len(rows)*s).reshape(len(rows), s)
        normalizer = next_alpha.sum(-1); valid = normalizer > 0
        alive &= valid
        if t >= burn:
            score[valid] += np.log(normalizer[valid])
        alpha = np.divide(next_alpha, normalizer[:, None], out=np.zeros_like(next_alpha), where=valid[:, None])
    score[~alive] = -np.inf
    return score


def posterior(loglik, candidates, truth):
    maximum = loglik.max(1)
    if not np.isfinite(maximum).all(): raise RuntimeError('All candidate histories impossible; no silent likelihood floor.')
    weights = np.exp(loglik-maximum[:, None]); weights /= weights.sum(1)[:, None]
    values = np.array(candidates); mean = weights@values
    low = np.zeros_like(mean); high = np.zeros_like(mean)
    for k in range(2):
        support = np.unique(values[:, k]); mass = np.stack([weights[:, values[:, k] == v].sum(1) for v in support], 1)
        cumulative = mass.cumsum(1); cumulative[:, -1] = 1
        low[:, k] = support[(cumulative < .05).sum(1)]; high[:, k] = support[(cumulative < .95).sum(1)]
    coverage = (low <= truth)&(truth <= high)
    return dict(mean=mean, low=low, high=high, coverage=coverage,
                impossible_candidate_histories=int(np.isneginf(loglik).sum()))


def finite_outcomes(m, policy, burn=52, weeks=104):
    """Deterministic expected finite-horizon outcomes; no Monte Carlo noise."""
    r, s, a = policy.shape; occupancy = np.zeros((r, s)); occupancy[0, 0] = 1
    totals = np.zeros(4)
    quantity = m['quantities'].sum(-1); trip = m['trip'].astype(float)
    stock = m['next_stock'].sum(-1); shortage = m['shortage'].sum(-1)
    row_error = float(abs(policy.sum(-1)-1).max()); largest_drift = 0.
    if row_error > 1e-8: raise RuntimeError('Policy row mass error exceeds the separately checked numerical budget.')
    for t in range(burn+weeks):
        flow = occupancy[:, :, None]*policy
        if t >= burn:
            totals += np.array([(flow*quantity).sum(), (flow*trip).sum(), (flow*stock).sum(), (flow*shortage).sum()])
        local = np.stack([np.bincount(m['next_indices'].reshape(-1), weights=f.reshape(-1), minlength=s) for f in flow])
        occupancy = m['price_transition'].T@local
        drift = abs(occupancy.sum()-1); largest_drift = max(largest_drift, float(drift))
        # A matrix with row sums in [1-e,1+e] propagates unit mass
        # within [(1-e)^t,(1+e)^t]. Keep that measured error visible.
        bound = np.expm1((t+1)*np.log1p(row_error))+100*(t+1)*np.finfo(float).eps*r*s*a
        if drift > bound: raise RuntimeError('Outcome mass drift exceeds measured-row and floating-point error bound.')
    MASS_CHECKS.append(dict(max_row_mass_error=row_error, max_horizon_mass_drift=largest_drift))
    return totals/weeks


def filter_controls():
    m = solve(scenarios(2, 2, 113907, small=True)[1]); p = m['policy']
    data, prices, _ = histories(m, p, 3, 6, 123907)
    alpha = np.full((3, len(m['inventory'])), 1/len(m['inventory'])); dense_score = np.zeros(3)
    for t in range(6):
        weights = alpha[:, :, None]*p[prices[:, t]]*(data[:, t, None] == m['quantities'][None]).all(-1)[:, None]
        nxt = np.stack([np.bincount(m['next_indices'].reshape(-1), weights=w.reshape(-1), minlength=alpha.shape[1]) for w in weights])
        mass = nxt.sum(-1); dense_score += np.log(mass); alpha = nxt/mass[:, None]
    difference = float(np.max(abs(dense_score-likelihood(m, p, data, prices))))
    if difference > 1e-10: raise RuntimeError('Quantity-compatible filter differs from full-action filter.')
    return difference


def one_world(j, index, args, actor, critic):
    started = time.perf_counter(); base = scenarios(args.worlds+1, j, 630901+j, small=True)[index+1]
    # Fixed candidate grid, then draw truth from the SAME prior (conditional SBC).
    usages = np.arange(.5, base.items[0].capacity/2+.01, .5)
    costs = np.arange(0, 4.01, .5)
    candidates = list(itertools.product(usages, costs)); rng = np.random.default_rng(730901+j*100+index)
    truth_index = int(rng.integers(len(candidates))); truth = np.array(candidates[truth_index])
    def candidate(u, k): return replace(base, items=(replace(base.items[0], usage=float(u)),)+base.items[1:], shared_order_cost=float(k))
    true = candidate(*truth); mdp, p, q = policies(true, actor, critic, args.device)
    independent = solve(true)
    reference_error = float(np.abs(independent['policy']-p).sum(-1).mean()/2)
    if reference_error > 1e-5: raise RuntimeError('GPU/CPU planning reference mismatch.')
    data, prices, states = histories(mdp, p, args.paths, 156, 830901+j*100+index)
    level_logs = [[] for _ in LEVELS]
    for c, (u, k) in enumerate(candidates):
        cm, cp, cq = (mdp, p, q) if c == truth_index else policies(candidate(u, k), actor, critic, args.device)
        for v, level in zip(level_logs, LEVELS): v.append(likelihood(cm, (1-level)*cp+level*cq, data, prices))
    posteriors = [posterior(np.stack(v, 1), candidates, truth) for v in level_logs]
    exact = posteriors[0]; neural = posteriors[-1]
    # Known-parameter decomposition fixtures: flatten menu, then change desired usage.
    flat = replace(true, items=tuple(replace(it, schedule='flat', order_multiple=1., packs=(), breakpoint=0., discount_fraction=0.) for it in true.items))
    higher = replace(flat, items=tuple(replace(it, usage=min(it.capacity/2, it.usage+.5)) for it in flat.items))
    results = []
    for setting in (true, flat, higher):
        mm, pp, qq = (mdp, p, q) if setting is true else policies(setting, actor, critic, args.device)
        results.append((finite_outcomes(mm, pp), finite_outcomes(mm, qq)))
    exact_out = np.stack([v[0] for v in results]); neural_out = np.stack([v[1] for v in results])
    def summary(v): return dict(consumption_mean=float(v['mean'][:, 0].mean()), trip_cost_mean=float(v['mean'][:, 1].mean()),
        coverage90=v['coverage'].mean(0).tolist(), impossible_candidate_histories=v['impossible_candidate_histories'])
    shifts = neural['mean']-exact['mean']; se = exact['mean'].std(0, ddof=1)
    # Across-dataset estimator SD, not Monte Carlo SE of its averaged bias.
    standardized_rms = [float(np.sqrt(np.mean(shifts[:, k]**2))/se[k]) if se[k] > 1e-10 else None for k in range(2)]
    occupied_tv = np.abs(p-q).sum(-1)/2
    row = dict(products=j, world=index, truth=truth.tolist(), scenario=asdict(true), candidates=len(candidates),
        reference_tv=reference_error, mean_policy_tv=float(occupied_tv.mean()),
        occupied_policy_tv=float(occupied_tv[prices[:, 52:], states[:, 52:]].mean()),
        exact=summary(exact), neural=summary(neural),
        exact_sampling_sd=se.tolist(), decoder_bias=shifts.mean(0).tolist(),
        decoder_rms_shift=np.sqrt((shifts**2).mean(0)).tolist(),
        decoder_rms_shift_in_sampling_sd=standardized_rms,
        exact_outcomes=exact_out.tolist(), neural_outcomes=neural_out.tolist(),
        exact_repackaging=(exact_out[1]-exact_out[0]).tolist(), neural_repackaging=(neural_out[1]-neural_out[0]).tolist(),
        exact_expansion_fixture=(exact_out[2]-exact_out[1]).tolist(), neural_expansion_fixture=(neural_out[2]-neural_out[1]).tolist(),
        expansion_desired_units_change=sum(it.usage for it in higher.items)-sum(it.usage for it in flat.items),
        note='Conditional two-parameter recovery; other costs/consumptions known. Expansion is a declared within-domain usage change, not estimated elasticity; zero change is recorded when all products are already at the upper usage bound.',
        seconds=time.perf_counter()-started)
    row['numerical_mass_checks'] = MASS_CHECKS.copy(); MASS_CHECKS.clear()
    row['interpolation_diagnostic'] = [dict(neural_fraction=level, mean_policy_tv=level*row['mean_policy_tv'],
        coverage90=post['coverage'].mean(0).tolist(), decoder_bias=(post['mean']-exact['mean']).mean(0).tolist(),
        decoder_rms_shift=np.sqrt(((post['mean']-exact['mean'])**2).mean(0)).tolist()) for level, post in zip(LEVELS, posteriors)]
    rt.dump(OUT/args.stage/f'world_{j}_{index}.json', row)
    np.savez_compressed(OUT/args.stage/f'posterior_{j}_{index}.npz', truth=truth, candidates=np.array(candidates), exact_mean=exact['mean'], neural_mean=neural['mean'],
        level_mean=np.stack([p['mean'] for p in posteriors]), level_coverage=np.stack([p['coverage'] for p in posteriors]),
        exact_coverage=exact['coverage'], neural_coverage=neural['coverage'], exact_low=exact['low'], exact_high=exact['high'], neural_low=neural['low'], neural_high=neural['high'])
    print(json.dumps({k: row[k] for k in ('products','world','truth','mean_policy_tv','decoder_rms_shift_in_sampling_sd','seconds')}), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=('dry','full'), default='dry')
    ap.add_argument('--worlds', type=int, default=8); ap.add_argument('--paths', type=int, default=64)
    ap.add_argument('--device', choices=('cpu','cuda'), default='cpu'); args = ap.parse_args()
    if args.stage == 'dry' and args.device != 'cpu': raise ValueError('The first dry run must use CPU.')
    if args.stage == 'full':
        dry = json.loads((OUT/'dry/manifest.json').read_text())
        if dry['status'] != 'COMPLETE' or dry['fingerprints'] != fingerprints(): raise RuntimeError('Pass the current CPU dry path first.')
    torch.set_num_threads(1); start = time.perf_counter(); output = OUT/args.stage; output.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='RUNNING', fingerprints=fingerprints(), args=vars(args), decoder_training=False, threshold_changed=False)
    rt.dump(output/'manifest.json', manifest)
    try:
        manifest['filter_control_max_difference'] = filter_controls()
        actor, critic = models(args.device); rows = []
        for j in (2, 3):
            for i in range(2 if args.stage == 'dry' else args.worlds): rows.append(one_world(j, i, args, actor, critic))
        manifest.update(status='COMPLETE', worlds=len(rows), seconds=time.perf_counter()-start, peak_cpu_mb=peak_memory_mb())
        if args.device == 'cuda': manifest['peak_gpu_mb'] = torch.cuda.max_memory_allocated()/1024**2
    except BaseException as e: manifest.update(status='FAILED', error=str(e)); raise
    finally: rt.dump(output/'manifest.json', manifest)


if __name__ == '__main__': main()
