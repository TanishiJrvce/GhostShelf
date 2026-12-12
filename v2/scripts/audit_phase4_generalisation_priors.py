"""Describe retained world distributions and generator provenance; no sampling."""
import ctypes
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/p4/generalisation_copies'
OUT=ROOT/'results/p4/head4_generalisation_30000/prior_diagnostic'
KINDS=('flat','case','all_units','incremental','pack')


def group(row):
    path=row['source'].replace('\\','/')
    for name in ('history_windows_two_v2','history_windows_v2','extended_runout_history/training_history','history_training/stream'):
        if name in path:return name
    if row['role']=='fresh':return 'fresh'
    return 'unknown'


def inspect(g,source,name):
    rows=[]
    for index,r in enumerate(g['records']):
        w=r['world'];c=w['context'][0].double();tr=w['transition'][0].double().numpy()
        mode='constant' if np.max(abs(tr-np.eye(3)))<1e-7 else 'deterministic_cycle' if np.max(abs(tr-np.array([[0,1,0],[0,0,1],[1,0,0]])))<1e-7 else 'persistent_markov'
        rows.append(dict(candidate=index,capacity=c[:,5].tolist(),usage=c[:,4].tolist(),
          K=float(w['shared'][0]),sigma=float(w['sigma'][0]),line_cost=c[:,1].tolist(),holding_rate=c[:,2].tolist(),
          shortage_cost=c[:,3].tolist(),money=w['money'][0].tolist(),posted_relative_prices=c[:,15:18].tolist(),
          menu_types=[KINDS[int(x)] for x in c[:,27:32].argmax(-1)],
          price_mode=mode,transition=tr.tolist(),diagonal_stay=np.diag(tr).tolist()))
    return dict(seed=int(g['seed']),products=int(g['products']),source_group=name,source=str(source),
                history_truth=g.get('truth'),coordinates=g['coordinates'],candidates=rows)


def summarize(worlds):
    ans={'worlds':len(worlds),'candidates':sum(len(w['candidates']) for w in worlds)}
    # World-balanced distribution, then candidate-balanced and product-balanced.
    # Quantiles below are marginal cell summaries; discrete counts are per world.
    for key in ('capacity','usage','K','sigma','line_cost','holding_rate','shortage_cost','money'):
        values=[];weights=[]
        for w in worlds:
            for c in w['candidates']:
                v=c[key] if isinstance(c[key],list) else [c[key]]
                values.extend(v);weights.extend([1/(len(worlds)*len(w['candidates'])*len(v))]*len(v))
        order=np.argsort(values);v=np.array(values)[order];wt=np.array(weights)[order];cdf=np.cumsum(wt);cdf/=cdf[-1]
        ans[key]=dict(min=float(v[0]),P10=float(v[np.searchsorted(cdf,.1)]),median=float(v[np.searchsorted(cdf,.5)]),P90=float(v[np.searchsorted(cdf,.9)]),max=float(v[-1]),mean=float(np.average(v,weights=wt)))
    base=[w['candidates'][0] for w in worlds]
    ans['capacity_vectors']=dict(Counter(str(c['capacity']) for c in base))
    ans['menu_patterns']=dict(Counter('/'.join(c['menu_types']) for c in base))
    ans['menu_product_counts']=dict(Counter(k for c in base for k in c['menu_types']))
    ans['price_modes']=dict(Counter(c['price_mode'] for c in base))
    ans['markov_stay_values']=[c['diagonal_stay'][0] for c in base if c['price_mode']=='persistent_markov']
    return ans


def main():
    api=ctypes.WinDLL('kernel32');api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError()
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    inv=json.loads((DATA/'inventory.json').read_text());worlds=[]
    for row in inv['training']+inv['fresh']:
        g=torch.load(row['grid'],map_location='cpu',weights_only=True,mmap=True)
        worlds.append(inspect(g,row['source'],group(row)));del g
    seeds=set(range(1740831,1740847))|set(range(1740931,1740947));found={}
    for path in (ROOT/'data/simulated/phase4/extended_runout_history/selection').glob('*/manifest.json'):
        m=json.loads(path.read_text());spec=m.get('spec',{})
        if m.get('status')=='COMPLETE' and spec.get('seed') in seeds and spec.get('paths')==8:
            g=torch.load(path.with_name('data.pt'),map_location='cpu',weights_only=True,mmap=True)
            found[spec['seed']]=inspect(g,path.with_name('data.pt'),'selection32');del g
    if set(found)!=seeds:raise RuntimeError(f'Selection cache incomplete: {seeds-set(found)}')
    worlds.extend(found.values());groups={}
    for w in worlds:groups.setdefault(f"{w['source_group']}_J{w['products']}",[]).append(w)
    summary={name:summarize(ws) for name,ws in groups.items()}
    result=dict(groups=summary,worlds=worlds,CPU_only=True,priority='IDLE',new_worlds_generated=0,
      measurement='Marginal summaries equal-weight worlds, candidates within world, and products within vector. World menu/price counts use candidate0; these do not vary over K/usage candidates.',
      generator_sources=['scripts/phase4_scenarios.py:sample_single','scripts/phase4_history_data.py:independent_world/full_menus/history_group',
                         'scripts/phase4_batched_history_targets.py:window_world','scripts/prepare_phase4_generalisation.py:inventory/store_grid',
                         'scripts/train_phase4_extended_runout.py:cohort/selection'])
    (OUT/'distributions.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Retained training, fresh and selection prior diagnostic','','No world generation, model evaluation or training change. Values describe saved world tensors, not a regenerated approximation.','',
     '## Generating design and candidate prior','','The current independent_world generator draws each product\'s menu kind independently and uniformly from flat/case/all_units/incremental/pack. Capacity is uniform on{2,3,4}; usage is uniform over0.5-step values from0.5 to capacity/2. Sigma is uniform0.05–0.30. Per-product monetary multiplier is uniform0.8–1.2; primitive line cost is uniform0–1, holding rate log-uniform0.02–0.20, shortage cost uniform4–30, and discounts uniform0.05–0.30. Normalized cost contexts and actual monetary multipliers are separately reported.','',
     'Price process is selected by product1: probability0.2 deterministic three-state temporary-discount cycle, probability0.3 constant prices/identity transition, probability0.5 symmetric persistent Markov chain with diagonal uniform0.5–0.95. Each product samples its own price-vector mode while sharing product1\'s transition. This distinction matters: constant item prices and the shared transition need not have the same mode.','',
     'History grids replace the base continuous K draw with all nine K values0,0.5,...,4, and replace product1 usage with every allowed half-unit value. These are uniform discrete inference/training candidate grids, not continuous K draws. Other products\' usage and sigma are fixed within a world. full_menus(index0) adds a second all-unit/incremental breakpoint or a third pack option. Fresh worlds and selection32 use this history_group-style design. Window worlds use the same independent-world economic generator, even though their original history starts/lengths differ.','',
     'Historical retained caches are reported as their own source groups rather than asserting identical generating laws from current source alone. Their saved menu-pattern and price-process frequencies below expose any earlier deterministic-pattern design. No source group is silently pooled away.','',
     '| Source | Worlds | Sigma min / median / max | Usage min / median / max | Price modes |','|---|---:|---|---|---|']
    for name,s in summary.items():
        si=s['sigma'];u=s['usage'];lines.append(f"| {name} | {s['worlds']} | {si['min']:.5f} / {si['median']:.5f} / {si['max']:.5f} | {u['min']:.3g} / {u['median']:.3g} / {u['max']:.3g} | {s['price_modes']} |")
    lines+=['','All source-specific capacity vectors, usage/K/sigma/cost quantiles, menu patterns, transition matrices, stay probabilities and per-world records are in prior_diagnostic/distributions.json. Analytic source laws and empirical retained draws are distinct: matching ranges do not establish one identical prior.']
    (ROOT/'docs/phase4_head4_prior_diagnostic.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({name:{k:s[k] for k in ('worlds','menu_patterns','price_modes','sigma','holding_rate')} for name,s in summary.items()}),flush=True)


if __name__=='__main__':main()
