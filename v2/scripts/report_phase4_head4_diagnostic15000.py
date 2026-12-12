"""Read saved results only; no decoder forward pass, fitting, or training imports."""
import argparse
import csv
import ctypes
import gc
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/p4/head4_generalisation_30000'
POOL = ROOT / 'results/p4/generalisation_copies'
OUT = RUN / 'diagnostic15000'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def parameters(row):
    # Only metadata tensors are touched. Full teacher tensors remain memory mapped.
    path = POOL / 'policies' / f"{row['role']}_{row['products']}_{row['seed']}.pt"
    grid = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    fresh_menus = {}
    if row['role'] == 'fresh':
        fresh_menus = {x['candidate']: x['menus'] for x in read(RUN/'background/fresh_world_parameters.json')['rows'] if x['seed'] == row['seed']}
    records = []
    for ci, r in enumerate(grid['records']):
        w = r['world']
        if 'menus' in r:
            menus = r['menus']
        elif ci in fresh_menus:
            menus = fresh_menus[ci]
        else:
            # Older grids retained exact action quantities/cash and the menu-kind
            # one-hot, rather than original human-readable breakpoint dictionaries.
            # Report those saved values directly; do not regenerate a menu.
            kinds = ('flat','case','all_units','incremental','pack')
            menus = []
            for j in range(row['products']):
                c = w['context'][0,j]
                kind = kinds[int(c[27:32].argmax())]
                menus.append([dict(model=kind, source='saved context and exact action cash',
                    quantities=w['quantities'][0,j].tolist(),
                    cash=w['cash'][0,j,p].tolist()) for p in range(3)])
        records.append(dict(candidate=ci, capacities=w['context'][0, :, 5].tolist(),
                            usage=w['context'][0, :, 4].tolist(),
                            K=float(w['shared'][0]), sigma=float(w['sigma'][0]),
                            menu_types=[('flat','case','all_units','incremental','pack')[int(x)] for x in w['context'][0,:,27:32].argmax(-1)],
                            order_multiple=w['context'][0,:,10].tolist(),
                            menus=menus, price_transition=w['transition'][0].tolist()))
    del grid
    return dict(seed=row['seed'], candidates=records)


def tie_split(rows):
    total = sum(x['TV'] for x in rows)
    ans = {}
    for name, flag in [('tied', True), ('untied', False)]:
        part = [x for x in rows if x['tied'] == flag]
        ans[name] = dict(states=len(part), state_share=len(part)/len(rows),
                         conditional_TV=float(np.mean([x['TV'] for x in part])) if part else None,
                         TV_contribution=sum(x['TV'] for x in part)/len(rows),
                         error_share=sum(x['TV'] for x in part)/total if total else None)
    assert abs(sum(x['TV_contribution'] for x in ans.values()) - total/len(rows)) < 1e-12
    return ans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.GetCurrentProcess.restype = ctypes.c_void_p
    api.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(), 0x40):
        raise ctypes.WinError(ctypes.get_last_error())
    torch.set_num_threads(1)
    start = time.perf_counter()
    inventory = read(POOL/'inventory.json')
    completion = read(RUN/'background/completion_report.json')
    assert completion['status'] == 'COMPLETE_VERIFIED'
    reports = {step: read(RUN/f'evaluations/step_{step:06d}/summary.json') for step in (7500,15000)}
    fresh = [x for x in inventory['fresh'] if x['products'] == 3]
    train = [x for x in inventory['training'] if x['products'] == 3]
    if args.check:
        fresh, train = fresh[:1], train[:1]
    training_parameters = [parameters(x) for x in train]
    gc.collect()
    db = sqlite3.connect((RUN/'background/fresh_free_projections.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    free = {x['seed']: x for x in completion['per_world']}
    world_rows = []
    for row in fresh:
        seed = row['seed']
        saved = read(RUN/f'evaluations/step_015000/fresh_3_{seed}.json')['rows']
        occ = [x for x in saved if x['measure'] == 'occupancy']
        net = float(np.mean([x['TV'] for x in occ]))
        expected = reports[15000]['groups']['fresh_J3']['occupancy']['per_world'][str(seed)]['mean_TV']
        assert abs(net-expected) < 1e-12
        lookup = {(ci,p,st): (tv,accepted) for ci,p,st,tv,accepted in db.execute(
            'SELECT candidate,price,state,TV,accepted FROM fits WHERE seed=?', (seed,))}
        sampled_free = []
        rejected = 0
        for x in occ:
            p, st = divmod(x['original_flat_state'], row['stocks_per_candidate'])
            tv, accepted = lookup[x['candidate'], p, st]
            sampled_free.append(tv)
            rejected += not accepted
        param = parameters(row)
        with np.load(RUN/f'background/exact_histories/3_{seed}.npz', allow_pickle=False) as z:
            truth = int(z['truth_candidate'])
            assert z['quantities'].shape[:2] == (8,156)
        world_rows.append(dict(seed=seed, network_occupancy_TV=net,
             free_occupancy_TV_full_grid=free[seed]['free_exact_TV_occupancy'],
             free_occupancy_TV_same_samples=float(np.mean(sampled_free)),
             sampled_free_rejected=rejected, sampled_states=len(occ),
             network_above_005=net > .05,
             full_grid_free_above_002=free[seed]['free_exact_TV_occupancy'] > .02,
             ties=tie_split(occ), parameters=param,
             history_truth=param['candidates'][truth]))
    db.close()
    distribution = {}
    for measure in ('occupancy','uniform'):
        values = [x['mean_TV'] for x in reports[15000]['groups']['training_J3'][measure]['per_world'].values()]
        distribution[measure] = dict(worlds=len(values),median=float(np.median(values)),
            P90=float(np.quantile(values,.9)),maximum=max(values),above_005=sum(x>.05 for x in values))
    strata = {str(step): {role: {measure: {key: reports[step]['groups'][role][measure][key]
                      for key in ('mean_TV','K_bins','ties')} for measure in ('occupancy','uniform')}
                      for role in ('training_J3','fresh_J3')} for step in (7500,15000)}
    # Marginal ranges describe candidate cells, not a proof of joint support.
    train_cells = [c for w in training_parameters for c in w['candidates']]
    def bounds(key, vector=False):
        values = [v for c in train_cells for v in (c[key] if vector else [c[key]])]
        return [min(values), max(values)]
    menu_types = sorted({m for c in train_cells for m in c['menu_types']})
    ranges = dict(capacity=bounds('capacities',True),usage=bounds('usage',True),K=bounds('K'),sigma=bounds('sigma'),menu_types=menu_types)
    worst = sorted(world_rows,key=lambda x:x['network_occupancy_TV'],reverse=True)[:5]
    status = read(RUN/'background/status.json')
    result = dict(diagnostic_only=True, source_steps=[7500,15000],
       CPU_priority='IDLE', new_fits_or_model_evaluations=0,
       background=status,completion=completion,worlds=world_rows,strata=strata,
       training_distribution=distribution,training_parameter_ranges=ranges,
       training_parameters=training_parameters,worst_five_seeds=[x['seed'] for x in worst],
       methods=dict(network='Native TV on saved fixed samples. Occupancy samples are draws from exact stationary occupancy; means include every K/usage candidate.',
         error_share='Sum of per-state TV in tied or untied current-stock states divided by total TV; includes sampled occupancy frequency. This is not share of squared error or actions changing runout ties.',
         free='Achieved free fit, not a proven lower bound. Full-grid exact-occupancy average and same-sample average both reported. Rejected fits retained in diagnostics.',
         aggregation='Group means equal-weight worlds; K/tie conditional strata use pooled saved sample rows as in existing evaluator, so candidate counts can change their world weights.',
         parameters='Each world evaluated across full candidate grid; truth parameters only describe saved exact history simulation, not the TV average.',
         ranges='Candidate marginal ranges only; overlapping ranges do not prove dense joint coverage.'),
       seconds=time.perf_counter()-start)
    if args.check:
        print(json.dumps(dict(status='CPU_CHECK_PASS',worlds=len(world_rows),training_worlds=len(training_parameters),
                             mean=world_rows[0]['network_occupancy_TV'],seconds=result['seconds'])))
        return
    OUT.mkdir(exist_ok=True)
    (OUT/'details.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'fresh_worlds.csv').open('w',newline='') as f:
        keys=['seed','network_TV','free_full_TV','free_same_sample_TV','network_above_005','free_above_002','tied_error_share','untied_error_share','tied_state_share','tied_conditional_TV','untied_conditional_TV','capacities','usage_at_history_truth','K_at_history_truth','sigma','menu_types','economic_menu_types']
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for x in world_rows:
            t=x['history_truth'];writer.writerow(dict(seed=x['seed'],network_TV=x['network_occupancy_TV'],free_full_TV=x['free_occupancy_TV_full_grid'],free_same_sample_TV=x['free_occupancy_TV_same_samples'],network_above_005=x['network_above_005'],free_above_002=x['full_grid_free_above_002'],tied_error_share=x['ties']['tied']['error_share'],untied_error_share=x['ties']['untied']['error_share'],tied_state_share=x['ties']['tied']['state_share'],tied_conditional_TV=x['ties']['tied']['conditional_TV'],untied_conditional_TV=x['ties']['untied']['conditional_TV'],capacities=t['capacities'],usage_at_history_truth=t['usage'],K_at_history_truth=t['K'],sigma=t['sigma'],menu_types=[[m['model'] for m in product] for product in t['menus']],economic_menu_types='/'.join(t['menu_types'])))
    lines=['# Head4 update15000 saved-output diagnostic','', 'Diagnostic only. No fitting, decoder forward pass, training change, checkpoint choice, or K recovery was performed. CPU IDLE priority. Final30000 remains the result.','',
      '## Background','',f"Exact references: {status['exact_reference_worlds']} fresh worlds x8 histories x156 weeks. Free fits: {completion['free_projection_worlds']} J3 worlds; {completion['full_grid_state_fits']} fits, {completion['accepted']} accepted / {completion['rejected']} rejected. Achieved full-grid occupancy TV mean {completion['free_exact_TV_occupancy_world_mean']:.8f}, max {completion['free_exact_TV_occupancy_world_max']:.8f}. All fits, including rejected, enter the free error diagnostic. These are achieved errors, not certified mathematical lower bounds.",'',
      '## Each fresh J3 world','', 'Network and same-sample free TV use identical saved occupancy samples. Full-grid free TV integrates all stock/price states exactly. Tied error share is the fraction of total TV contributed by tied current-cover states, including their occupancy frequency.','',
      '| Seed | Network TV | Free full / sampled TV | Tied / untied error % | Network >.05 | Free >.02 |','|---|---:|---:|---:|---|---|']
    for x in world_rows:
        lines.append(f"| {x['seed']} | {x['network_occupancy_TV']:.6f} | {x['free_occupancy_TV_full_grid']:.6f} / {x['free_occupancy_TV_same_samples']:.6f} | {100*x['ties']['tied']['error_share']:.1f} / {100*x['ties']['untied']['error_share']:.1f} | {x['network_above_005']} | {x['full_grid_free_above_002']} |")
    lines+=['','## K and tie strata','','Group means equal-weight worlds. Conditional K/tie means reproduce the existing pooled sample aggregation; they are conditional means, not error shares.','', '| Step | Group | Measure | All | K=0 | (0,1] | (1,2] | (2,4] | Tied | Untied |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for step,groups in strata.items():
        for role,measures in groups.items():
            for measure,v in measures.items():
                vals=[v['mean_TV']]+[v['K_bins'][k] for k in ('0','(0,1]','(1,2]','(2,4]')]+[v['ties'][k] for k in ('tied','untied')]
                lines.append(f'| {step} | {role} | {measure} | '+' | '.join(f'{z:.6g}' for z in vals)+' |')
    lines+=['','## Training-world distribution','','| Measure | Worlds | Median | P90 | Max | Count >.05 |','|---|---:|---:|---:|---:|---:|']
    for measure,v in distribution.items():lines.append(f"| {measure} | {v['worlds']} | {v['median']:.6f} | {v['P90']:.6f} | {v['maximum']:.6f} | {v['above_005']} |")
    lines+=['','## World parameters and worst five','','All TV averages span each world\'s full K/consumption grid. K spans0–4; product1 usage varies over its candidate grid. The table below gives the parameter cell used for the separately saved exact histories, explicitly not a single K attached to the TV mean. Full candidate menus, transitions, capacities and usage are in details.json; compact values for all16 worlds are in fresh_worlds.csv.','',f'Three-product training marginal ranges: {json.dumps(ranges)}.','', '| Seed | Capacity vector | History-truth usage | History-truth K | Sigma | Menu types per product |','|---|---|---|---:|---:|---|']
    for x in world_rows:
        t=x['history_truth'];menus='/'.join(t['menu_types'])
        lines.append(f"| {x['seed']} | {t['capacities']} | {t['usage']} | {t['K']:.3g} | {t['sigma']:.6f} | {menus} |")
    lines+=['', 'Five worst seeds: '+', '.join(str(x['seed']) for x in worst)+'.', '', 'Range overlap is descriptive, not proof that the training pool densely covers those joint economics. Worst-world comparisons and parameter-bin contrasts are saved in the companion JSON/CSV; any shared pattern is diagnostic, not a causal attribution.', '', 'Saved inputs only. No run change or checkpoint selection.']
    (ROOT/'docs/phase4_head4_diagnostic15000.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',seconds=result['seconds'],worst_five=result['worst_five_seeds'],distribution=distribution,ranges=ranges,worlds_above_005=sum(x['network_above_005'] for x in world_rows))))


if __name__=='__main__':main()
