"""Separate candidate-grid balance from simulated-history truth balance."""
import ctypes
import json
from pathlib import Path
import numpy as np
import torch
from report_phase4_prior_tests import test

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'prior_diagnostic'


def main():
    api=ctypes.WinDLL('kernel32');api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError()
    torch.set_num_threads(1)
    d=json.loads((OUT/'distributions.json').read_text());index=json.loads((RUN/'aligned_training_tv/full_history_index.json').read_text());worlds=[]
    for w in d['worlds']:
        if w['source_group']=='fresh':
            with np.load(RUN/f"background/exact_histories/{w['products']}_{w['seed']}.npz",allow_pickle=False) as z:ci=int(z['truth_candidate'])
        else:
            truth=w['history_truth']
            if truth is None:
                path=index.get(f"{w['products']}_{w['seed']}",w['source'])
                g=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                if 'groups' in g:g=next(x for x in g['groups'] if x['seed']==w['seed'] and x['products']==w['products'])
                truth=g['truth'];del g
            ci=w['coordinates'][0].index(truth[0])*len(w['coordinates'][1])+w['coordinates'][1].index(truth[1])
        c=w['candidates'][ci]
        worlds.append(dict(seed=w['seed'],products=w['products'],source_group=w['source_group'],candidates=[dict(history_K=c['K'],history_usage=c['usage'])]))
    rng=np.random.default_rng(20270121);tests=[]
    for j in (2,3):
        train=[w for w in worlds if w['products']==j and w['source_group'] not in ('fresh','selection32')]
        selection=[w for w in worlds if w['products']==j and w['source_group']=='selection32']
        fresh=[w for w in worlds if w['products']==j and w['source_group']=='fresh']
        clean=[w for w in train if w['source_group']!='history_training/stream']
        for name,group in [('training',train),('nonlegacy_training',clean),('fresh',fresh)]:
            for key in ('history_K','history_usage'):
                t=test(group,selection,key,rng);t['comparison']=f'{name}_vs_selection_J{j}';tests.append(t)
    order=np.argsort([t['cluster_permutation_p'] for t in tests]);previous=0.
    for rank,i in enumerate(order):previous=max(previous,min(1.,tests[int(i)]['cluster_permutation_p']*(len(tests)-rank)));tests[int(i)]['Holm_p_12_truth_tests']=previous
    (OUT/'history_truth_prior_tests.json').write_text(json.dumps(dict(worlds=worlds,tests=tests,seed=20270121,
        meaning='Truth candidate of saved histories, separate from the uniform all-candidate policy-training distribution. Old training source cohorts have different original history starts; no histories are simulated here.'),indent=2)+'\n')
    doc=ROOT/'docs/phase4_head4_prior_tests.md'
    lines=['','## Actual history-truth K and usage, separately','','The all-candidate K distribution is fixed by design, so its p1 does not test the simulated truth distribution. This table separately tests each saved history cohort\'s true K and true consumption vector. This includes the original training history truth and the fresh background reference truth. No new histories were generated.','',
           '| Comparison | Parameter | Median world mean A / selection | Cluster p | World-mean KS p | Holm p12 |','|---|---|---:|---:|---:|---:|']
    for t in tests:lines.append(f"| {t['comparison']} | {t['parameter']} | {t['median_world_mean_A']:.6g} / {t['median_world_mean_B']:.6g} | {t['cluster_permutation_p']:.4f} | {t['world_mean_KS_p']:.5g} | {t['Holm_p_12_truth_tests']:.4f} |")
    with doc.open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps([t for t in tests if t['comparison'] in ('training_vs_selection_J3','fresh_vs_selection_J3')]),flush=True)


if __name__=='__main__':main()
