"""Saved-tensor prior comparisons and conditional tied-TV trajectories."""
import csv
import ctypes
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.deps-history'))
from scipy.stats import ks_2samp

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'prior_diagnostic'


def test(a,b,key,rng,repeats=9999):
    # Each world contributes a unit-mass ECDF; candidates and product slots
    # receive equal conditional weight. Randomize entire world labels.
    def values(w):
        v=[]
        for c in w['candidates']:
            x=c[key];v.extend(x if isinstance(x,list) else [x])
        return np.array(v,dtype=float)
    aa=[values(w) for w in a];bb=[values(w) for w in b];vv=aa+bb
    support=np.unique(np.concatenate(vv));cdf=np.stack([(v[:,None]<=support).mean(0) for v in vv])
    difference=np.max(abs(cdf[:len(a)].mean(0)-cdf[len(a):].mean(0)))
    exceed=0
    for _ in range(repeats):
        order=rng.permutation(len(vv));d=np.max(abs(cdf[order[:len(a)]].mean(0)-cdf[order[len(a):]].mean(0)))
        exceed+=d>=difference-1e-12
    ma=np.array([x.mean() for x in aa]);mb=np.array([x.mean() for x in bb]);ks=ks_2samp(ma,mb,method='exact')
    return dict(parameter=key,worlds_A=len(a),worlds_B=len(b),median_world_mean_A=float(np.median(ma)),median_world_mean_B=float(np.median(mb)),
       marginal_world_balanced_KS_D=float(difference),cluster_permutation_p=(1+exceed)/(1+repeats),
       world_mean_KS_D=float(ks.statistic),world_mean_KS_p=float(ks.pvalue),permutations=repeats)


def main():
    api=ctypes.WinDLL('kernel32');api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError()
    data=json.loads((OUT/'distributions.json').read_text());worlds=data['worlds'];groups={}
    for w in worlds:groups.setdefault((w['source_group'],w['products']),[]).append(w)
    frequencies={}
    for (name,j),ws in groups.items():
        c=Counter(x for w in ws for x in w['candidates'][0]['menu_types']);frequencies[f'{name}_J{j}']=dict(worlds=len(ws),slots=sum(c.values()),counts=dict(c),fractions={x:c[x]/sum(c.values()) for x in ('flat','case','all_units','incremental','pack')})
    rng=np.random.default_rng(20270120);tests=[]
    for j in (2,3):
        train=[w for w in worlds if w['products']==j and w['source_group'] not in ('fresh','selection32')]
        clean=[w for w in train if w['source_group']!='history_training/stream']
        fresh=groups['fresh',j];selection=groups['selection32',j]
        for label,a in [('training',train),('nonlegacy_training',clean),('fresh',fresh)]:
            for key in ('sigma','capacity','usage','K'):
                result=test(a,selection,key,rng);result.update(comparison=f'{label}_vs_selection_J{j}');tests.append(result)
    order=np.argsort([x['cluster_permutation_p'] for x in tests]);maximum=0.
    for rank,index in enumerate(order):
        maximum=max(maximum,min(1.,tests[int(index)]['cluster_permutation_p']*(len(tests)-rank)))
        tests[int(index)]['Holm_p_24_tests']=maximum
    result=dict(menu_frequencies=frequencies,tests=tests,permutation_seed=20270120,
      sigma_declared_prior='Uniform0.05–0.30 in shared monetary units for all source groups; sample_single log-uniform sigma is overwritten by the multi-product generator.',
      K_definition='Every saved candidate grid has uniform K0:0.5:4. Tests on this evaluated K distribution are exactly D0,p1; this is not a test of history-truth K draws.',
      usage_definition='Product1 usage ranges over the candidate grid, rather than a single generating draw. Product2/3 usage is fixed per world. Candidate/product marginal distributions are world-clustered.',
      methods='9999 fixed-seed whole-world label permutations of the world-balanced marginal KS distance; Monte Carlo p=(1+exceedances)/10000. Also exact two-sample KS on one mean per world, with medians of those world means. Raw and Holm-adjusted p over24 comparisons; no test changes the training run or gate.')
    (OUT/'prior_tests.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'prior_tests.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(tests[0]));writer.writeheader();writer.writerows(tests)
    # Tie means are conditional occupancy means, never contributions to total TV.
    rows=[]
    for step in (7500,15000):
        s=json.loads((RUN/f'evaluations/step_{step:06d}/summary.json').read_text())
        for role in ('fresh','training'):
            for seed,v in s['groups'][role+'_J3']['occupancy']['per_world'].items():
                rows.append(dict(step=step,role=role,seed=int(seed),mean_TV=v['mean_TV'],tied_TV=v['ties']['tied'],untied_TV=v['ties']['untied'],tie_gap=(v['ties']['tied']-v['ties']['untied']) if all(v['ties'][x] is not None for x in ('tied','untied')) else None))
    with (OUT/'conditional_tied_TV_long.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lookup={(x['role'],x['seed'],x['step']):x for x in rows};wide=[]
    for role,seed in sorted({(x['role'],x['seed']) for x in rows}):
        a=lookup[role,seed,7500];b=lookup[role,seed,15000]
        row=dict(role=role,seed=seed)
        for name in ('tied_TV','untied_TV','tie_gap'):
            row[name+'_7500']=a[name];row[name+'_15000']=b[name]
            row[name+'_change']=b[name]-a[name] if a[name] is not None and b[name] is not None else None
        wide.append(row)
    with (OUT/'conditional_tied_TV_by_world.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(wide[0]));writer.writeheader();writer.writerows(wide)
    (OUT/'conditional_tied_TV_by_world.json').write_text(json.dumps(wide,indent=2)+'\n')
    lines=['# Prior tests and conditional tied-TV follow-up','','CPU IDLE priority. Saved results only. No decoder evaluation, new worlds or training change.','',
      '## Case labels and sampling code','','`KINDS=(flat,case,all_units,incremental,pack)`; `independent_world` calls `sample_single(rng,KINDS[int(rng.integers(len(KINDS)))])`: each economic kind has probability1/5. Window training, extended-history training, fresh and selection all call that generator; legacy stream caches use the older deterministic first pattern.','',
      'The fresh call is `scenario=independent_world(seed+j,j); menus=full_menus(scenario,0,rng)`. Selection uses `cohort(...) -> history_group(...) -> independent_world(seed+j,j)`, with the same full_menus(index0) path. Window training calls window_world -> independent_world(seed+products,products).','',
      'In scenario_menus: `elif item.schedule in (flat,case): product.append(dict(model=flat,...))`. In context_from_menus: `if kind==flat and c[0,item,10]>1: kind=case`. Thus case is relabelled flat in the cash-function dictionary, but is not excluded and its order-unit constraint remains in the decoded physical menu and context. Counts below use the economic context flag.','',
      '| Group | Worlds | Product slots | Flat | Case | All-unit | Incremental | Pack |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in frequencies.items():lines.append(f"| {name} | {v['worlds']} | {v['slots']} | "+' | '.join(str(v['counts'].get(k,0)) for k in ('flat','case','all_units','incremental','pack'))+' |')
    lines+=['','## Distribution tests','','Shared sigma prior is uniform0.05–0.30 in every group. Baseline single-product log-uniform sigma is overwritten. Tests cluster observations by world; product and candidate cells are not treated as independent worlds. J3 comparisons use145/141 training vs16 selection, not145 vs32. J2 uses152/148 vs16. K is the evaluated candidate distribution, not history-truth K.','',
      '| Comparison | Parameter | Median world mean A / selection | Marginal KS D | Cluster p | Holm p | World-mean KS p |','|---|---|---:|---:|---:|---:|---:|']
    for x in tests:lines.append(f"| {x['comparison']} | {x['parameter']} | {x['median_world_mean_A']:.6g} / {x['median_world_mean_B']:.6g} | {x['marginal_world_balanced_KS_D']:.5f} | {x['cluster_permutation_p']:.4f} | {x['Holm_p_24_tests']:.4f} | {x['world_mean_KS_p']:.5g} |")
    lines+=['','Permutation p-values have resolution0.0001; at p=.05 Monte Carlo SE is about.0022. The world-mean KS is a separate test that can miss changes in within-world product mixtures; marginal cluster permutation is primary. Holm adjustment spans all24 tests. These are diagnostic associations, not a reason to alter this run.','',
      '## Conditional ties per world','','conditional_tied_TV_by_world.csv and .json contain all16 fresh and145 training J3 worlds, with tied/untied conditional occupancy TV at7500 and15000, their signed changes, and tied-minus-untied gaps. Empty strata are null, not zero. Long form is also retained. The values are read directly from completed evaluation archives.']
    (ROOT/'docs/phase4_head4_prior_tests.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(case_frequencies={k:dict(count=v['counts'].get('case',0),slots=v['slots']) for k,v in frequencies.items()},sigma_tests=[t for t in tests if t['parameter']=='sigma'],conditional_worlds=len(wide))),flush=True)


if __name__=='__main__':main()
