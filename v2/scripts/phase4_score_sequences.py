"""Compare grid errors with visited-state errors and purchase histories.

This is validation diagnosis, not a change to the pre-existing gates. The same
512 paths, 156 weeks and 52-week burn-in are used. No policy is refined here.
"""
import argparse
import json
import time
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_exact import solve
from phase4_worlds import scenarios
from phase4_sigma_actor import SigmaTripPolicy
from phase4_energy_actor import EnergyTripPolicy
from phase4_sigma_replay import collate, predict
from phase4_sequences import GATE, gaps, tv_hist, summarize, histories
from run_phase4_sigma_test import peak_memory_mb


def simulate(solution, policy, uniforms):
    paths, weeks, _ = uniforms.shape; r, s, a = policy.shape
    if not np.isfinite(policy).all() or np.any(policy < 0) or not np.allclose(policy.sum(-1), 1, atol=1e-8, rtol=0):
        raise RuntimeError('An evaluated action distribution is invalid; do not renormalize away the error.')
    cdf = np.minimum(np.cumsum(policy, -1), 1); cdf[:, :, -1] = 1
    offsets = 2*np.arange(r*s, dtype=float)
    flattened = (cdf.reshape(r*s, a)+offsets[:, None]).reshape(-1)
    state = np.zeros(paths, dtype=int); price = np.zeros(paths, dtype=int)
    transition = np.cumsum(solution['price_transition'], -1)
    visits = np.zeros(r*s, dtype=np.int64); before = np.zeros_like(visits); orders = []
    for week in range(weeks):
        rows = price*s+state
        target = uniforms[:, week, 0]+offsets[rows]
        action = np.searchsorted(flattened, target, side='left')-rows*a
        if np.any((action < 0)|(action >= a)): raise RuntimeError('The row-wise CDF sampler crossed a row boundary.')
        q = solution['quantities'][action]
        if week >= GATE['burnin']:
            visits += np.bincount(rows, minlength=r*s); orders.append(q)
        else: before += np.bincount(rows, minlength=r*s)
        state = solution['next_indices'][state, action]
        price = (transition[price] < uniforms[:, week, 1, None]).sum(-1)
    return np.stack(orders, 1), visits.reshape(r, s), before.reshape(r, s)


def metrics(a, b, exact):
    j = a.shape[-1]
    ma = ((a > 0)*(2**np.arange(j))[None, None]).sum(-1)
    mb = ((b > 0)*(2**np.arange(j))[None, None]).sum(-1)
    return dict(pattern_tv=tv_hist(ma[:, :-1]*(2**j)+ma[:, 1:], mb[:, :-1]*(2**j)+mb[:, 1:], 4**j),
        gap_tv=float(np.mean([tv_hist(gaps(a[:, :, k] > 0), gaps(b[:, :, k] > 0), 14) for k in range(j)])),
        quantity_tv=float(np.mean([tv_hist(np.rint(a[:, :, k]*2), np.rint(b[:, :, k]*2),
            int(exact['scenario'].items[k].capacity*2)+1) for k in range(j)])),
        absolute_trip_frequency_error=float(abs((a > 0).any(-1).mean()-(b > 0).any(-1).mean())))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('dry', 'full'), default='dry')
    parser.add_argument('--model', choices=('sigma', 'energy'), default='sigma'); args = parser.parse_args()
    torch.set_num_threads(1); started = time.perf_counter()
    folder = runtime.OUT/('sigma_actor_global' if args.model == 'sigma' else 'energy_actor')
    saved = torch.load(folder/'actor_best.pt', weights_only=True, map_location='cpu')
    actor = (SigmaTripPolicy if args.model == 'sigma' else EnergyTripPolicy)(saved['width'])
    actor.load_state_dict(saved['state_dict']); actor.eval()
    rows = []; count = 2 if args.stage == 'dry' else 32
    if args.stage == 'full':
        dry = json.loads((folder/'sequence_dry_run.json').read_text())
        if dry['status'] != 'PASS': raise RuntimeError('Run the CPU sequence fixture before full scoring.')
    for j in (2, 3):
        settings = scenarios(32, j, 207314+j, small=True)
        for index in (range(1, 2) if args.stage == 'dry' else range(count)):
            exact = solve(settings[index])
            record_path = runtime.DATA/'sigma_actor_replay'/('validation_'+str(j))/(str(index)+'.pt')
            record = torch.load(record_path, weights_only=True, map_location='cpu')
            lookup = {tuple(row): a for a, row in enumerate(record['actions'].tolist())}
            mapping = [lookup[tuple(row)] for row in exact['action_indices']]
            pieces = []
            with torch.no_grad():
                for ids in torch.arange(len(record['stocks'])).split(128):
                    batch = collate([record], [ids], 'cpu'); pieces.append(predict(actor, batch)[0].numpy())
            policy = np.concatenate(pieces).reshape(3, -1, len(record['actions']))[:, :, mapping]
            tv = np.abs(policy-exact['policy']).sum(-1)/2
            uniforms = np.random.default_rng(920000+j*100+index).random((GATE['paths'], GATE['weeks'], 2))
            a, visits, before = simulate(exact, exact['policy'], uniforms)
            b, actor_visits, _ = simulate(exact, policy, uniforms)
            if args.stage == 'dry':
                original = histories(exact, exact['policy'], uniforms)
                if not np.array_equal(a, original): raise RuntimeError('Optimized CDF sampling differs from the original sequence implementation.')
                identity = metrics(a, a, exact)
                if any(identity.values()): raise RuntimeError('The identity sequence control did not return zero.')
                wrong = np.zeros_like(policy); wrong[:, :, 0] = 1
                empty, _, _ = simulate(exact, wrong, uniforms)
                if metrics(a, empty, exact)['absolute_trip_frequency_error'] <= .05:
                    raise RuntimeError('The deliberately wrong policy was not detected.')
            row = dict(products=j, setting=index, uniform_grid_tv=float(tv.mean()),
                reference_visited_state_tv=float((tv*visits).sum()/visits.sum()),
                actor_visited_state_tv=float((tv*actor_visits).sum()/actor_visits.sum()),
                initial_period_visited_state_tv=float((tv*before).sum()/before.sum()), **metrics(a, b, exact))
            rows.append(row)
            if (index+1) % 8 == 0: print(f'Sequence/occupancy diagnosis: {j} products, {index+1}/32', flush=True)
    groups = {}
    for j in (2, 3):
        group = [r for r in rows if r['products'] == j]
        groups[str(j)] = dict(sequence=summarize(group),
            uniform_grid_tv=float(np.mean([r['uniform_grid_tv'] for r in group])),
            reference_visited_state_tv=float(np.mean([r['reference_visited_state_tv'] for r in group])),
            actor_visited_state_tv=float(np.mean([r['actor_visited_state_tv'] for r in group])),
            initial_period_visited_state_tv=float(np.mean([r['initial_period_visited_state_tv'] for r in group])))
    report = dict(status='PASS' if args.stage == 'dry' else 'SCORED', actor_step=saved['step'],
        stage=args.stage, model=args.model, seconds=time.perf_counter()-started, by_products=groups,
        records=rows, gate=GATE, evaluation_split='Previously used validation worlds; not untouched final V1.',
        threshold_changed=False, inference_joint_dp_updates=0)
    report['peak_cpu_working_set_mb'] = peak_memory_mb()
    destination = 'sequence_dry_run.json' if args.stage == 'dry' else 'sequence_occupancy_validation.json'
    runtime.dump(folder/destination, report); print(json.dumps({k: v for k, v in report.items() if k not in ('records', 'gate')}, indent=2))


if __name__ == '__main__': main()
