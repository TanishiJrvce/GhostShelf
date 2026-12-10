"""CPU-only saved-checkpoint diagnostics 1(RMSE),2(reach),3(refits),4(TV).

No optimizer, recovery/selection, or production training code is changed.
Reuses the fixed reporting sample and the frozen quality mask and gauge.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import phase4_runtime as rt
from phase4_conditioned_runout import ConditionedRunoutPolicy, single_conditions
from phase4_distillation_evaluation import EVAL, specification
from phase4_io import save_torch
from phase4_history_data import primitive_cache
from phase4_menu_economics import local_economics
from phase4_single import normalize_context
from phase4_projection_distillation_loss import loss
from phase4_projection_gauge import canonical, quality
from phase4_free_history_projection import fit, marginal, logsum
from diagnose_phase4_free_projection_recovery import teacher
from generate_phase4_distillation_targets import baselines

PARENT = rt.OUT / 'projection_distillation'
OUT = PARENT / 'stop_diagnostics'
STEPS = (0, 25, 50, 75, 100)


def load_actor(step):
    path = PARENT / f'checkpoints/step_{step:06d}.pt'
    state = torch.load(path, weights_only=True, map_location='cpu')
    actor = ConditionedRunoutPolicy(state['width'])
    actor.load_state_dict(state['state_dict'], strict=True)
    actor.eval()
    return actor, hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(actor, world, stock, price, target):
    """Same differentiable gauge transform as the production supervised loss."""
    local = local_economics(world, stock, price)
    features = actor.features(world, stock, price, local)
    j = stock.shape[1]
    context = normalize_context(world['context'].reshape(-1, 32)).reshape(1, j, 32)
    gate = world['shared'].double() / world['sigma'].double()
    gate = gate / (1 + gate)
    minima = torch.as_tensor(target['minimums'], dtype=torch.float64)
    g = actor.coupling(features, minima[None], gate)[0]
    phis, shifts = [], []
    for item in range(j):
        values = torch.as_tensor(target[f'phi_values{item}'], dtype=torch.float64)
        cover = torch.zeros((1, j, len(values)), dtype=torch.float64)
        cover[0, item] = values[:, 1]
        raw = actor.phi_selected(features, context, cover, values[:, 0][None], gate)[0, item]
        groups = torch.searchsorted(minima, values[:, 0].contiguous())
        counts = torch.zeros_like(minima).scatter_add(0, groups, torch.ones_like(raw))
        if bool((counts == 0).any()):
            raise RuntimeError('Missing supervised phi category')
        shift = torch.zeros_like(minima).scatter_add(0, groups, raw) / counts
        phis.append(raw - shift[groups])
        shifts.append(shift)
    g = g + torch.stack(shifts).sum(0)
    return (g - g[-1]).numpy(), [p.numpy() for p in phis]


def geometry(data, seed, split):
    """Recompute exact action probabilities once per candidate, then cache."""
    path = OUT / 'geometry' / f'{split}_{seed}.pt'
    identity = dict(sample_sha256=hashlib.sha256((EVAL / 'worlds' / f'{split}_{seed}.pt').read_bytes()).hexdigest(),
                    teacher_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if path.exists():
        old = torch.load(path, weights_only=True, map_location='cpu')
        if old['identity'] != identity:
            raise RuntimeError('Geometry cache identity mismatch')
        return old['rows']
    result = {}
    for candidate in sorted({r['candidate'] for r in data['rows'] if r['accepted']}):
        record = teacher(dict(world=data['worlds'][candidate]))
        base_tables, covers = baselines(record)
        for r in data['rows']:
            if not r['accepted'] or r['candidate'] != candidate:
                continue
            state, price = r['state'], r['price']
            exact = record['teacher_logs'][price, state].numpy()
            valid = np.flatnonzero(np.isfinite(exact))
            cover = covers[state][valid]
            minima = np.asarray(r['target']['minimums'])
            reached = cover.min(-1)
            distance = abs(reached[:, None] - minima[None, :])
            ids = distance.argmin(-1)
            if float(distance[np.arange(len(ids)), ids].max()) > 1e-7:
                raise RuntimeError('Feasible basket has an unlabelled earliest runout')
            # This enumerates ALL feasible labelled pack actions, including
            # economically unlikely actions; no probability cutoff is used.
            support = np.bincount(ids, minlength=len(minima)) > 0
            probability = np.bincount(ids, weights=np.exp(exact[valid]), minlength=len(minima))
            if abs(probability.sum() - 1) > 1e-8:
                raise RuntimeError('Exact earliest-runout mass does not normalize')
            inverses = []
            for item in range(3):
                values = np.asarray(r['target'][f'phi_values{item}'])
                actual = np.column_stack((reached, cover[:, item]))
                delta = abs(actual[:, None, :] - values[None, :, :]).max(-1)
                inverse = delta.argmin(-1)
                if float(delta[np.arange(len(inverse)), inverse].max()) > 1e-7:
                    raise RuntimeError('Feasible phi category absent from target')
                inverses.append(inverse)
            base = base_tables[price][state][valid]
            energy = np.asarray(r['target']['G'])[ids].copy()
            for item, inverse in enumerate(inverses):
                energy += np.asarray(r['target'][f'phi{item}'])[inverse]
            free_logs = base - energy
            free_logs -= logsum(free_logs)
            key = f'{candidate}:{price}:{state}'
            result[key] = dict(reachable=support, exact_m_probability=probability,
                valid_actions=record['actions'][valid], exact_logs=exact[valid],
                base_logs=base, cover=cover, free_logs=free_logs,
                minimum_inverse=ids, phi_inverse=inverses)
    save_torch(path, primitive_cache(dict(identity=identity, rows=result)))
    return result


def summarize(rows):
    result = {}
    for split in ('training', 'heldout'):
        result[split] = {}
        for label, flag in (('tied', True), ('untied', False)):
            subset = [r for r in rows if r['split'] == split and r['tied'] == flag]
            valid = [r for r in subset if r['accepted']]
            by_world = []
            for seed in sorted({r['seed'] for r in valid}):
                group = [r for r in valid if r['seed'] == seed]
                by_world.append({name:float(np.mean([r[name] for r in group])) for name in (
                    'G_MSE', 'phi_MSE', 'G_exact_probability_weighted_MSE',
                    'G_reachable_SSE', 'G_unreachable_SSE', 'reachable_entries', 'unreachable_entries',
                    'TV_network_free', 'TV_network_exact', 'TV_free_exact')})
            average = {name:float(np.mean([r[name] for r in by_world])) for name in by_world[0]}
            total_sse = sum(r['G_reachable_SSE']+r['G_unreachable_SSE'] for r in valid)
            unreachable_entries = sum(r['unreachable_entries'] for r in valid)
            reachable_entries = sum(r['reachable_entries'] for r in valid)
            result[split][label] = dict(attempted=len(subset), accepted=len(valid),
                G_RMSE_sigma=average['G_MSE']**.5, phi_RMSE_sigma=average['phi_MSE']**.5,
                G_exact_probability_weighted_RMSE_sigma=average['G_exact_probability_weighted_MSE']**.5,
                G_reachable_RMSE_sigma=(sum(r['G_reachable_SSE'] for r in valid)/reachable_entries)**.5 if reachable_entries else None,
                G_unreachable_RMSE_sigma=(sum(r['G_unreachable_SSE'] for r in valid)/unreachable_entries)**.5 if unreachable_entries else None,
                reachable_entries=reachable_entries, unreachable_entries=unreachable_entries,
                reachable_squared_error_share=sum(r['G_reachable_SSE'] for r in valid)/total_sse if total_sse else None,
                unreachable_squared_error_share=sum(r['G_unreachable_SSE'] for r in valid)/total_sse if total_sse else None,
                TV_network_free=average['TV_network_free'], TV_network_exact=average['TV_network_exact'],
                TV_free_exact=average['TV_free_exact'],
                aggregation='G/phi and weighted-G MSE equal-world/equal-state, matching original report. Reach/unreach SSE shares pool labelled entries.')
    return result


@torch.no_grad()
def checkpoint_diagnostic(step, pilot=False):
    actor, sha = load_actor(step)
    spec = specification()
    rows = []
    tick = time.perf_counter()
    for split in ('training', 'heldout'):
        seeds = spec[split][:1] if pilot else spec[split]
        for seed in seeds:
            destination = OUT / 'state_worlds' / f'{step}_{split}_{seed}.json'
            if destination.exists():
                saved = json.loads(destination.read_text())
                if saved['checkpoint_sha256'] != sha:
                    raise RuntimeError('Checkpoint hash changed')
                rows.extend(saved['rows'])
                continue
            data = torch.load(EVAL / 'worlds' / f'{split}_{seed}.pt', weights_only=True, map_location='cpu')
            meta = geometry(data, seed, split)
            for w in data['worlds'].values():
                single_conditions(w)
            world_rows = []
            for r in data['rows']:
                row = {k:r[k] for k in ('seed','candidate','price','tied','state','accepted','reason') if k in r}
                row['split'] = split
                if r['accepted']:
                    w, target = data['worlds'][r['candidate']], r['target']
                    stock = torch.as_tensor(target['stock'], dtype=torch.float32)[None]
                    price = torch.tensor([r['price']])
                    g, phi = predictions(actor, w, stock, price, target)
                    delta2 = (g - np.asarray(target['G']))**2
                    pmse = np.mean([np.mean((p-np.asarray(target[f'phi{i}']))**2) for i,p in enumerate(phi)])
                    value, detail = loss(actor, w, stock, price, target)
                    if abs(float(value)-.5*(delta2.mean()+pmse)) > 1e-9:
                        raise RuntimeError('Diagnostic potential transform differs from production loss')
                    geom = meta[f'{r["candidate"]}:{r["price"]}:{r["state"]}']
                    reachable = np.asarray(geom['reachable'])
                    distribution = actor.distribution(w, stock, price)
                    logs = actor.log_prob(distribution, geom['valid_actions'][None])[0].numpy()
                    if not np.isfinite(logs).all() or abs(np.exp(logs).sum()-1) > 1e-7:
                        raise RuntimeError('Neural feasible basket policy does not normalize')
                    free, exact = np.exp(np.asarray(geom['free_logs'])), np.exp(np.asarray(geom['exact_logs']))
                    row.update(detail, G_reachable_SSE=float(delta2[reachable].sum()),
                        G_unreachable_SSE=float(delta2[~reachable].sum()),
                        reachable_entries=int(reachable.sum()), unreachable_entries=int((~reachable).sum()),
                        G_exact_probability_weighted_MSE=float(delta2 @ np.asarray(geom['exact_m_probability'])),
                        TV_network_free=float(abs(np.exp(logs)-free).sum()/2),
                        TV_network_exact=float(abs(np.exp(logs)-exact).sum()/2),
                        TV_free_exact=float(abs(free-exact).sum()/2))
                world_rows.append(row)
            rt.dump(destination, dict(checkpoint_sha256=sha, rows=world_rows))
            rows.extend(world_rows)
            rt.dump(OUT/'state_progress.json',dict(step=step,split=split,seed=seed,rows_done=len(rows),CPU_only=True))
    result = dict(step=step, checkpoint_sha256=sha, strata=summarize(rows), rows=rows,
                  seconds=time.perf_counter()-tick, CPU_only=True, posthoc_diagnostic=True,
                  purpose='Not checkpoint selection; update100 remains the fixed pilot result')
    rt.dump(OUT/('state_pilot.json' if pilot else f'states_{step:06d}.json'),result)
    return result


def initialized_fit(target, base, cover, seed):
    """Same IPF order, tolerances, cycle limit; only initial potentials differ."""
    target = target-logsum(target)
    base = base-logsum(base)
    minimum = cover.min(-1)
    statistics = [minimum[:,None]] + [np.column_stack((minimum,cover[:,j])) for j in range(3)]
    rng = np.random.default_rng(seed)
    features=[]
    for statistic in statistics:
        values,inverse=np.unique(statistic,axis=0,return_inverse=True)
        potential=rng.normal(0.,1.,len(values)) if seed is not None else np.zeros(len(values))
        features.append(dict(values=values,inverse=inverse,goal=marginal(target,inverse,len(values)),potential=potential))
    logs=base+sum(f['potential'][f['inverse']] for f in features)
    logs-=logsum(logs)
    for cycles in range(1,1001):
        for f in features:
            delta=f['goal']-marginal(logs,f['inverse'],len(f['goal']))
            f['potential']+=delta;logs+=delta[f['inverse']];logs-=logsum(logs)
        log_residual=max(float(abs(marginal(logs,f['inverse'],len(f['goal']))-f['goal']).max()) for f in features)
        residual=max(float(abs(np.exp(marginal(logs,f['inverse'],len(f['goal'])))-np.exp(f['goal'])).max()) for f in features)
        if residual<1e-10 and log_residual<1e-7:break
    reconstructed=base+sum(f['potential'][f['inverse']] for f in features)
    reconstructed-=logsum(reconstructed)
    if abs(reconstructed-logs).max()>1e-8:raise RuntimeError('Refit potential reconstruction failed')
    return dict(logs=logs,features=features,cycles=cycles,marginal_residual=residual,
        log_marginal_residual=log_residual,TV=float(abs(np.exp(logs)-np.exp(target)).sum()/2),
        converged=residual<1e-10 and log_residual<1e-7,zero_K=False)


def refits():
    spec=specification();rng=np.random.default_rng(20261216)
    worlds=sorted(int(s) for s in rng.choice(spec['training'],4,replace=False))
    samples=[]
    for flag in (True,False):
        for index,seed in enumerate(worlds):
            data=torch.load(EVAL/'worlds'/f'training_{seed}.pt',weights_only=True,map_location='cpu')
            eligible={}
            for row in data['rows']:
                if row['accepted'] and row['tied']==flag:
                    # At K0 both allowed initial functions are exactly zero:
                    # such states cannot test initialization sensitivity.
                    if float(data['worlds'][row['candidate']]['shared'][0])>0:
                        eligible[(row['candidate'],row['price'],row['state'])]=row
            count=7 if index==0 else 6
            if len(eligible)<count:raise RuntimeError('Insufficient distinct accepted positive-K states in fixed refit worlds')
            rows=list(eligible.values())
            for chosen in rng.choice(len(rows),count,replace=False):samples.append(dict(seed=seed,**{k:rows[int(chosen)][k] for k in ('candidate','price','state','tied')}))
    rt.dump(OUT/'refit_specification.json',dict(worlds=worlds,samples=samples,seed=20261216,
        initializations=['zero potentials','independent N(0,1) logit potentials; seed20261217+sample index'],
        max_cycles=1000,absolute_residual_acceptance=1e-8,log_residual_acceptance=1e-5,
        positive_K_only_reason='K0 gate forces identical zero functions, so two distinct allowed initializations do not exist',
        no_replacement_of_rejected_refits=True))
    rows=[]
    for index,s in enumerate(samples):
        destination=OUT/'refits'/f'{index:02d}.json'
        if destination.exists():rows.append(json.loads(destination.read_text()));continue
        data=torch.load(EVAL/'worlds'/f'training_{s["seed"]}.pt',weights_only=True,map_location='cpu')
        geom=geometry(data,s['seed'],'training')[f'{s["candidate"]}:{s["price"]}:{s["state"]}']
        target,base,cover=(np.asarray(geom[k]) for k in ('exact_logs','base_logs','cover'))
        tick=time.perf_counter()
        first=initialized_fit(target,base,cover,None)
        second=initialized_fit(target,base,cover,20261217+index)
        if index==0:
            reference=fit(target,base,cover)
            difference=max(float(abs(reference['logs']-first['logs']).max()),
                max(float(abs(a['potential']-b['potential']).max()) for a,b in zip(reference['features'],first['features'])))
            if difference>1e-12:raise RuntimeError('Zero-start diagnostic IPF differs from unchanged production fit')
        a,b=canonical(first,base),canonical(second,base)
        reachable=np.asarray(geom['reachable']);difference2=(a['G']-b['G'])**2
        row=dict(s,first_accepted=quality(first),second_accepted=quality(second),
            G_reachable_MSE=float(difference2[reachable].mean()) if reachable.any() else None,
            G_unreachable_MSE=float(difference2[~reachable].mean()) if (~reachable).any() else None,
            phi_MSE=float(np.mean([np.mean((u-v)**2) for u,v in zip(a['phi'],b['phi'])])),
            policy_TV_between_refits=float(abs(np.exp(first['logs'])-np.exp(second['logs'])).sum()/2),
            first_cycles=first['cycles'],second_cycles=second['cycles'],
            first_marginal_residual=first['marginal_residual'],second_marginal_residual=second['marginal_residual'],
            first_log_marginal_residual=first['log_marginal_residual'],second_log_marginal_residual=second['log_marginal_residual'],
            seconds=time.perf_counter()-tick)
        rt.dump(destination,row);rows.append(row)
        rt.dump(OUT/'refit_progress.json',dict(completed=len(rows),total=50,CPU_only=True))
    summary={}
    for label,flag in [('tied',True),('untied',False),('all',None)]:
        group=[r for r in rows if flag is None or r['tied']==flag]
        both=[r for r in group if r['first_accepted'] and r['second_accepted']]
        summary[label]=dict(states=len(group),both_accepted=len(both),
            G_reachable_RMS_sigma=float(np.sqrt(np.mean([r['G_reachable_MSE'] for r in both]))) if both else None,
            G_unreachable_RMS_sigma=None if all(r['G_unreachable_MSE'] is None for r in group) else float(np.sqrt(np.mean([r['G_unreachable_MSE'] for r in both if r['G_unreachable_MSE'] is not None]))),
            phi_RMS_sigma=float(np.sqrt(np.mean([r['phi_MSE'] for r in both]))) if both else None,
            maximum_policy_TV_between_refits=max((r['policy_TV_between_refits'] for r in both),default=None))
    result=dict(status='COMPLETE',summary=summary,rows=rows,CPU_only=True,training_changed=False)
    rt.dump(OUT/'refits.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('pilot','states','refits'),required=True)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    if args.stage=='pilot':
        result=checkpoint_diagnostic(0,pilot=True)
        print(json.dumps(dict(seconds=result['seconds'],strata=result['strata'])),flush=True)
    elif args.stage=='states':
        for step in STEPS:
            result=checkpoint_diagnostic(step)
            print(json.dumps(dict(step=step,seconds=result['seconds'],strata=result['strata'])),flush=True)
    else:print(json.dumps(refits()['summary']),flush=True)


if __name__=='__main__':main()
