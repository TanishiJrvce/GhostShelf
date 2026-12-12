"""Queued CPU-only scale diagnostic. Never trains or selects a decoder.

All candidate usage values are COMMON to the identical products, and each
candidate reconstructs stock from the recorded true initial stock and orders.
The exact macro action probability is divided by its labelled multiplicity.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/p4/head4_generalisation_30000'
OUT = RUN / 'identical_scale_final'
K_GRID = [i * .5 for i in range(9)]
USAGE_GRID = [.5, 1.]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def prepare():
    # Independent deterministic seeds, pinned before the final decoder exists.
    import numpy as np
    existing = json.loads((ROOT / 'results/p4/generalisation_copies/inventory.json').read_text())
    known = set(existing['known_seed_registry'])
    known.update(r['seed'] for g in ('training', 'fresh', 'historical') for r in existing[g])
    registry = ROOT / 'data/simulated/phase4/expanded_training_2000/registry.json'
    def collect(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if 'seed' in k and isinstance(x, int): known.add(x)
                elif isinstance(x, (dict, list)): collect(x)
        elif isinstance(v, list):
            for x in v: collect(x)
    collect(json.loads(registry.read_text()))
    path = OUT / 'protocol.json'
    if path.exists():
        v = json.loads(path.read_text())
        if v['source_sha256'] != sha(__file__):
            raise RuntimeError('Queued diagnostic source changed; preserve and explicitly review protocol')
        return v
    rows = []
    for j in (3, 5, 10, 15):
        for i in range(4):
            seed = 1200000000 + j * 100 + i
            history_seed = 1210000000 + j * 100 + i
            if seed in known or history_seed in known:
                raise RuntimeError('New diagnostic seed overlaps existing registry')
            rng = np.random.default_rng(seed)
            rows.append(dict(products=j, index=i, seed=seed, history_seed=history_seed,
                             K=float(rng.uniform(0, 4)), sigma=float(rng.uniform(.05, .30)),
                             usage=float(rng.choice(USAGE_GRID))))
    value = dict(status='QUEUED_AFTER_HEAD4_FINAL', CPU_only=True, diagnostic_only=True,
                 checkpoint_step=30000, capacity=2, menu='flat', quantum=.5,
                 worlds_per_size=4, histories_per_world=8, weeks=156,
                 K_grid=K_GRID, usage_grid=USAGE_GRID,
                 usage_estimand='One common usage shared by every identical product; not focal-only usage',
                 prior='Uniform joint K x common-usage grid; true initial stock known',
                 generating_prior=dict(K='Uniform(0,4)', sigma='Uniform(.05,.30)',
                                       usage='Discrete uniform(.5,1), capacity2 design support'),
                 seed_overlap=0, worlds=rows, source_sha256=sha(__file__),
                 warning='Identical products create frequent earliest-runout ties: stress test, not typical stores. J>3 is extrapolation.',
                 timing_report_required_before_J15=True,
                 final_decoder_rerun_required=True,
                 training_or_selection_changes=False)
    dump(path, value)
    return value


def stock_paths(data, usage, capacity):
    import numpy as np
    from phase4_exact import item_actions
    from validate_phase4_symmetric_exact import scenario
    q = item_actions(scenario(data['initial_stock'].shape[1], capacity, 'flat').items[0])[0]
    result = np.empty_like(data['stocks'])
    stock = data['initial_stock'].copy()
    possible = np.ones(len(stock), dtype=bool)
    for t in range(data['weeks']):
        result[:, t] = stock
        available = stock + q[data['actions'][:, t]]
        possible &= (available <= capacity + 1e-9).all(1)
        stock = np.maximum(available - usage, 0)
    return dict(data, stocks=result), possible


def posteriors(logs, truth):
    import numpy as np
    # logs is (histories, usage, K), with the same uniform prior in both paths.
    maximum = logs.max(axis=(1, 2), keepdims=True)
    if not np.isfinite(maximum).all():
        raise RuntimeError('History impossible under all grid candidates')
    p = np.exp(logs - maximum)
    p /= p.sum(axis=(1, 2), keepdims=True)
    p = p.sum(1)
    grid = np.array(K_GRID)
    cdf = p.cumsum(1)
    cdf[:, -1] = 1
    low = grid[(cdf < .05).sum(1)]
    high = grid[(cdf < .95).sum(1)]
    return dict(mean=(p @ grid).tolist(), low=low.tolist(), high=high.tolist(),
                coverage=float(((low <= truth) & (truth <= high)).mean()),
                mean_width=float((high - low).mean()), probability=p.tolist())


def model_world(s):
    from phase4_complete_world import complete_world
    from phase4_menu_inputs import scenario_menus
    from phase4_conditioned_runout import single_conditions
    w = complete_world(s, scenario_menus(s), 'cpu')[0]
    w['single_conditions'] = single_conditions(w)
    return w


def stationary_occupancy(m):
    """Sparse macro kernel, no exponential labelled-state matrix."""
    import numpy as np
    from scipy.sparse import coo_matrix
    n = len(m['states'])
    transition = np.asarray(m['scenario'].price_transition)
    rows, cols, values = [], [], []
    for r in range(3):
        for q in range(3):
            rows.append(r * n + m['src'])
            cols.append(q * n + m['dst'])
            values.append(m['mass'][r] * transition[r, q])
    kernel = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(3 * n, 3 * n)).tocsr()
    if np.max(np.abs(np.asarray(kernel.sum(1)).ravel() - 1)) > 1e-10:
        raise RuntimeError('Macro transition rows do not sum to one')
    p = np.full(3 * n, 1 / (3 * n))
    for iteration in range(100000):
        # Laziness removes periodicity without changing the stationary measure.
        new = .5 * (p + kernel.T @ p)
        residual = float(np.abs(kernel.T @ new - new).sum())
        p = new
        if residual < 1e-12:
            return p.reshape(3, n), dict(residual_L1=residual, iterations=iteration + 1)
    raise RuntimeError('Stationary occupancy did not converge; never substitute uniform weights')


def occupancy_TV(actor, w, m):
    import numpy as np
    import torch
    from phase4_symmetric_histories import representative_actions
    occupancy, detail = stationary_occupancy(m)
    values = np.zeros_like(occupancy)
    max_mass_error = 0.
    for price, state in np.ndindex(occupancy.shape):
        if occupancy[price, state] == 0:
            continue
        counts = m['states'][state]
        stock = np.repeat(np.arange(len(counts)) * .5, counts)
        with torch.no_grad():
            d = actor.distribution(w, torch.tensor(stock[None], dtype=torch.float32),
                                   torch.tensor([price]))
            lo, hi = m['starts'][state:state + 2]
            offset = int(lo)
            mass = 0.
            iterator = iter(representative_actions(m['scenario'], counts))
            while True:
                actions = list(itertools.islice(iterator, 256))
                if not actions: break
                logs = actor.log_prob(d, torch.tensor(np.array(actions), dtype=torch.long)[None])[0].numpy()
                p = np.exp(logs + m['logmult'][offset:offset + len(actions)])
                values[price, state] += float(np.abs(p - m['mass'][price, offset:offset + len(actions)]).sum() / 2)
                mass += float(p.sum())
                offset += len(actions)
            if offset != hi:
                raise RuntimeError('Macro action index alignment failed')
            max_mass_error = max(max_mass_error, abs(mass - 1))
    if max_mass_error > 1e-5:
        raise RuntimeError('Macro neural probabilities fail normalization')
    return dict(mean=float((values * occupancy).sum()), max=float(values.max()),
                max_normalization_error=max_mass_error, weighting='Exact macro stationary occupancy',
                stationary=detail), values, occupancy


def exact_model(s, folder):
    """Checkpoint each complete solve; no partly written teacher is reusable."""
    import numpy as np
    from phase4_symmetric_exact import solve
    key = hashlib.sha256(json.dumps(dict(scenario=asdict(s),
        solver=sha(ROOT / 'scripts/phase4_symmetric_exact.py')), sort_keys=True).encode()).hexdigest()
    path = folder / f'exact_{key}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            m = {k: z[k] for k in z.files}
    else:
        m = solve(s, store_keys=False)
        save_npz(path, {k: np.asarray(m[k]) for k in ('states', 'starts', 'src', 'dst', 'mass', 'logmass', 'logmult')})
    m['states'] = [tuple(x) for x in m['states']]
    m['lookup'] = {counts: i for i, counts in enumerate(m['states'])}
    m['scenario'] = s
    return m


def save_npz(path, values):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.pending')
    with temp.open('wb') as f:
        np.savez_compressed(f, **values)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    dump(path.with_suffix('.sha256.json'), dict(path=str(path), sha256=sha(path)))


def run_world(row, actor, provenance):
    import numpy as np
    import torch
    from phase4_symmetric_histories import simulate, exact_likelihood
    from run_phase4_known_stock import neural_likelihood
    from validate_phase4_symmetric_exact import scenario, memory
    folder = OUT / f"J{row['products']}/world_{row['seed']}"
    target = folder / 'result.json'
    if target.exists():
        result = json.loads(target.read_text())
        if result['checkpoint'] != provenance: raise RuntimeError('Checkpoint mismatch on resume')
        return result
    start = time.perf_counter()
    s = scenario(row['products'], 2, 'flat')
    s = replace(s, items=tuple(replace(it, usage=row['usage']) for it in s.items),
                shared_order_cost=row['K'], sigma=row['sigma'])
    dump(folder / 'world.json', dict(**row, scenario=asdict(s), checkpoint=provenance))
    m = exact_model(s, folder)
    data_path = folder / 'histories.npz'
    if data_path.exists():
        with np.load(data_path, allow_pickle=False) as z: data = {k: z[k] for k in z.files}
        data.update(histories=8, weeks=156, known_initial_stock=True)
    else:
        data = simulate(m, 8, 156, row['history_seed'])
        save_npz(data_path, {k: data[k] for k in ('stocks', 'actions', 'prices', 'initial_stock')})
    # Macro neural action aggregation requires exchangeability. Test simultaneous
    # stock/action relabelling on these actual histories before relying on it.
    w = model_world(s)
    permutation_error = 0.
    with torch.no_grad():
        for h in range(8):
            stock = torch.tensor(data['stocks'][h:h+1, 0], dtype=torch.float32)
            action = torch.tensor(data['actions'][h:h+1, 0], dtype=torch.long)[:, None]
            price = torch.tensor(data['prices'][h:h+1, 0], dtype=torch.long)
            first = actor.log_prob(actor.distribution(w, stock, price), action)
            second = actor.log_prob(actor.distribution(w, stock.flip(-1), price), action.flip(-1))
            permutation_error = max(permutation_error, float(abs(first-second).max()))
    if permutation_error > 1e-5:
        raise RuntimeError('Neural exchangeability check failed; macro TV is not trustworthy')
    tv_path = folder / 'TV.json'
    if tv_path.exists(): tv = json.loads(tv_path.read_text())
    else:
        tv, values, occupancy = occupancy_TV(actor, w, m)
        save_npz(folder / 'occupancy_TV.npz', dict(TV=values, exact_stationary_occupancy=occupancy))
        dump(tv_path, tv)
    del m
    exact = np.full((8, len(USAGE_GRID), len(K_GRID)), -np.inf)
    neural = exact.copy()
    for u, usage in enumerate(USAGE_GRID):
        paths, possible = stock_paths(data, usage, 2)
        for k, cost in enumerate(K_GRID):
            candidate_path = folder / f'candidate_{u}_{k}.npz'
            if candidate_path.exists():
                with np.load(candidate_path, allow_pickle=False) as z:
                    exact[:, u, k] = z['exact']; neural[:, u, k] = z['neural']
                continue
            candidate = replace(s, items=tuple(replace(it, usage=usage) for it in s.items), shared_order_cost=cost)
            a, b = np.full(8, -np.inf), np.full(8, -np.inf)
            if possible.any():
                m = exact_model(candidate, folder)
                subset = {name: value[possible] if name in ('stocks','actions','prices','initial_stock') else value for name, value in paths.items()}
                subset['histories'] = int(possible.sum())
                a[possible] = exact_likelihood(m, subset)
                b[possible] = neural_likelihood(actor, model_world(candidate), subset)
                del m
            save_npz(candidate_path, dict(exact=a, neural=b, possible=possible))
            exact[:, u, k] = a; neural[:, u, k] = b
            dump(OUT / 'progress.json', dict(status='RUNNING', products=row['products'], seed=row['seed'],
                                            usage_index=u, K_index=k, checkpoint=provenance))
    ep, np_ = posteriors(exact, row['K']), posteriors(neural, row['K'])
    delta = np.array(np_['mean']) - ep['mean']
    result = dict(status='COMPLETE', label='known initial stock', world=row, checkpoint=provenance,
        action_TV=tv, exact=ep, neural=np_, displacement=delta.tolist(),
        K_RMS_displacement=float(np.sqrt((delta**2).mean())), signed_bias=float(delta.mean()),
        seconds_this_invocation=time.perf_counter()-start, memory=memory(),
        max_permutation_logprob_error=permutation_error,
        extrapolation=row['products'] > 3, constant_ties_stress_test=True)
    dump(target, result)
    return result


def summarize(j, rows, elapsed):
    import numpy as np
    shifts = np.array([r['displacement'] for r in rows])
    result = dict(status='COMPLETE', products=j, worlds=4, histories=32,
                  label='known initial stock; identical-product tie stress test',
                  action_TV=float(np.mean([r['action_TV']['mean'] for r in rows])),
                  K_RMS_displacement=float(np.sqrt((shifts**2).mean())),
                  signed_bias=float(shifts.mean()),
                  exact_coverage=float(np.mean([r['exact']['coverage'] for r in rows])),
                  neural_coverage=float(np.mean([r['neural']['coverage'] for r in rows])),
                  exact_width=float(np.mean([r['exact']['mean_width'] for r in rows])),
                  neural_width=float(np.mean([r['neural']['mean_width'] for r in rows])),
                  seconds_this_invocation=elapsed, worlds_detail=rows)
    dump(OUT / f'J{j}/summary.json', result)
    return result


def check():
    import numpy as np
    from phase4_symmetric_exact import solve, labelled_policy
    from phase4_symmetric_histories import simulate, exact_likelihood
    from phase4_exact import solve as joint
    from validate_phase4_symmetric_exact import scenario
    reports=[]
    for j in (2,3):
        s=scenario(j,2,'flat');m=solve(s);reference=joint(s,tolerance=1e-11)
        error=float(abs(labelled_policy(m,reference)-reference['policy']).sum(-1).max()/2)
        data=simulate(m,2,12,1220000000+j)
        paths,possible=stock_paths(data,.5,2)
        assert possible.all() and np.array_equal(paths['stocks'],data['stocks'])
        max_ll=0.
        for usage in USAGE_GRID:
            candidate=replace(s,items=tuple(replace(it,usage=usage) for it in s.items))
            cm=solve(candidate,store_keys=False);cr=joint(candidate,tolerance=1e-11)
            paths,possible=stock_paths(data,usage,2)
            for h in np.flatnonzero(possible):
                direct=0.
                for t in range(12):
                    si=np.flatnonzero((cr['inventory']==paths['stocks'][h,t]).all(1))[0]
                    ai=np.flatnonzero((cr['action_indices']==paths['actions'][h,t]).all(1))[0]
                    direct+=cr['logpolicy'][paths['prices'][h,t],si,ai]
                subset=dict(paths,histories=1,stocks=paths['stocks'][h:h+1],actions=paths['actions'][h:h+1],prices=paths['prices'][h:h+1])
                max_ll=max(max_ll,float(abs(exact_likelihood(cm,subset)[0]-direct)))
        occupancy,stationary=stationary_occupancy(m)
        if error>=1e-8 or max_ll>=1e-8:raise RuntimeError('Exact labelled comparison failed')
        reports.append(dict(products=j,max_policy_TV=error,max_candidate_history_loglik_error=max_ll,
                            stationary=stationary,occupancy_sum=float(occupancy.sum())))
    # Known-stock capacity violation is impossible, not a low neural score.
    a=dict(initial_stock=np.array([[2.,2.]]),stocks=np.zeros((1,1,2)),actions=np.ones((1,1,2),int),weeks=1)
    assert not stock_paths(a,.5,2)[1].any()
    result=dict(status='PASS',CPU_only=True,source_sha256=sha(__file__),rows=reports,
                candidate_specific_stock_paths=True,capacity_violation_check=True,GPU_initialized=False)
    dump(OUT/'cpu_check.json',result)
    print(json.dumps(result))


def run(stage):
    import torch
    from phase4_information_models import model
    from diagnose_phase4_fresh_recovery15000 import setup
    from hold_phase4_system_awake import SystemAwake
    setup()
    protocol=prepare()
    check_result=json.loads((OUT/'cpu_check.json').read_text())
    if check_result['status']!='PASS' or check_result['source_sha256']!=sha(__file__):
        raise RuntimeError('Source-matched CPU correctness check required')
    if json.loads((RUN/'manifest.json').read_text())['status']!='COMPLETE':
        raise RuntimeError('Head4 must finish training and its final evaluation first')
    path=RUN/'checkpoints/step_030000.pt'
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['step']!=30000:raise RuntimeError('Must use final checkpoint30000')
    actor=model('Bhead4')[0];actor.load_state_dict(state['state_dict']);actor.eval()
    for p in actor.parameters():p.requires_grad_(False)
    provenance=dict(path=str(path),step=30000,sha256=sha(path))
    dump(OUT/'checkpoint.json',provenance)
    sizes=(3,5,10) if stage=='first' else (15,)
    if stage=='15':
        marker=json.loads((OUT/'pre15_timing_reported.json').read_text())
        if not marker.get('reported') or marker['checkpoint_sha256']!=provenance['sha256']:
            raise RuntimeError('Report measured J3/5/10 times before J15')
    with SystemAwake():
        for j in sizes:
            start=time.perf_counter()
            rows=[run_world(row,actor,provenance) for row in protocol['worlds'] if row['products']==j]
            summarize(j,rows,time.perf_counter()-start)
    dump(OUT/'progress.json',dict(status='AWAITING_PRE15_TIMING_REPORT' if stage=='first' else 'COMPLETE',
                                 checkpoint=provenance,CPU_only=True))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('prepare','check','first','15'),required=True)
    a=p.parse_args()
    if a.stage=='prepare':print(json.dumps(prepare()))
    elif a.stage=='check':
        from diagnose_phase4_fresh_recovery15000 import setup
        setup();check()
    else:run(a.stage)


if __name__=='__main__':main()
