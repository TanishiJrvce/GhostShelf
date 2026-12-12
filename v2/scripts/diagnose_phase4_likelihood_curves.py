"""Owner A: likelihood slopes and sigma bins, using saved terminal curves."""
import argparse
import csv
import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps-history'))
from scipy.special import logsumexp
from scipy.stats import spearmanr
from phase4_background_budget import register

RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'followup_ABC/A'


def curves(ll,nu,nk):
    v=logsumexp(ll.reshape(len(ll),nu,nk),axis=1)-np.log(nu)
    if not np.isfinite(v).all():raise RuntimeError('K marginal has nonfinite support; cannot centre without changing the definition')
    return v,v-v.mean(-1,keepdims=True)


def metrics(exact,neural,k):
    delta=neural-exact;x=k-k.mean();slope=delta@x/(x@x)
    rms=np.sqrt((delta**2).mean(-1));maximum=abs(delta).argmax(-1)
    return delta,slope,rms,maximum


def correlation(x,y):
    return dict(Pearson=float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None,
                Spearman=float(spearmanr(x,y).statistic) if np.std(x)>0 and np.std(y)>0 else None,n=len(x),inferential_p_values=False)


def main():
    api=ctypes.WinDLL('kernel32');api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError()
    register('saved_likelihood_curve_statistics');started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    recovery=json.loads((RUN/'fresh_recovery15000/summary.json').read_text())
    params=json.loads((RUN/'background/fresh_world_parameters.json').read_text())['rows'];sigma={x['seed']:x['sigma'] for x in params}
    records=[];worlds=[]
    for world in recovery['worlds']:
        seed,j=world['seed'],world['products']
        with np.load(RUN/f'background/exact_histories/{j}_{seed}.npz',allow_pickle=False) as z:
            exact=z['exact_loglikelihood'];k=z['K_grid'];usage=z['usage_grid']
        eraw,ec=curves(exact,len(usage),len(k));ranges=np.ptp(eraw,axis=-1)
        for step in (400,15000):
            values=[]
            for ci in range(exact.shape[1]):
                with np.load(RUN/f'fresh_recovery15000/world_{j}_{seed}/candidate_{ci:03d}.npz',allow_pickle=False) as z:values.append(z[f'curve_{step}'])
            neural=np.stack(values,-1);nraw,nc=curves(neural,len(usage),len(k));delta,slope,rms,maximum=metrics(ec,nc,k)
            shifts=world['metrics'][str(step)]['per_history_shift'];local=[]
            for h in range(8):
                r=dict(products=j,seed=seed,step=step,history=h,sigma=sigma[seed],exact_curve_range=float(ranges[h]),
                    delta_RMS=float(rms[h]),max_absolute_delta=float(abs(delta[h,maximum[h]])),K_at_maximum=float(k[maximum[h]]),
                    signed_delta_at_maximum=float(delta[h,maximum[h]]),slope_per_unit_K=float(slope[h]),signed_K_displacement=shifts[h],
                    exact_centred_curve=ec[h].tolist(),neural_centred_curve=nc[h].tolist(),centred_difference=delta[h].tolist())
                records.append(r);local.append(r)
            flat=int(abs(delta).argmax());h,ki=np.unravel_index(flat,delta.shape)
            worlds.append(dict(products=j,seed=seed,step=step,sigma=sigma[seed],exact_range_mean=float(ranges.mean()),exact_range_min=float(ranges.min()),exact_range_max=float(ranges.max()),
                delta_RMS_pooled=float(np.sqrt(np.mean(delta**2))),mean_per_history_RMS=float(rms.mean()),largest_absolute_delta=float(abs(delta[h,ki])),K_at_largest=float(k[ki]),history_at_largest=int(h),
                slope_mean=float(slope.mean()),slope_min=float(slope.min()),slope_max=float(slope.max()),
                within_world_slope_vs_K_displacement=correlation(slope,shifts),within_world_range_vs_absolute_displacement=correlation(ranges,abs(np.array(shifts)))))
    correlations={}
    for j in (2,3,'both'):
        for step in (400,15000):
            rows=[r for r in records if (j=='both' or r['products']==j) and r['step']==step]
            correlations[f'J{j}_step{step}']=dict(slope_vs_signed_displacement=correlation([r['slope_per_unit_K'] for r in rows],[r['signed_K_displacement'] for r in rows]),
                 exact_range_vs_absolute_displacement=correlation([r['exact_curve_range'] for r in rows],[abs(r['signed_K_displacement']) for r in rows]),worlds=len(rows)//8)
    bins=[]
    for j in (2,3):
        for step in (400,15000):
            for lo,hi in ((.05,.10),(.10,.15),(.15,.20),(.20,.30)):
                ws=[w for w in recovery['worlds'] if w['products']==j and lo<=sigma[w['seed']] and (sigma[w['seed']]<hi or hi==.30 and sigma[w['seed']]<=hi)]
                row=dict(products=j,step=step,sigma_low_inclusive=lo,sigma_high=hi,worlds=len(ws),histories=len(ws)*8,seeds=[w['seed'] for w in ws])
                if ws:
                    d=[w['metrics'][str(step)] for w in ws];shift=np.concatenate([x['per_history_shift'] for x in d]);row.update(K_RMS_displacement=float(np.sqrt(np.mean(shift**2))),signed_bias=float(shift.mean()),coverage90=float(np.mean([x['coverage90'] for x in d])),mean_width=float(np.mean([x['mean_width'] for x in d])),exact_coverage90=float(np.mean([x['exact_coverage90'] for x in d])),exact_mean_width=float(np.mean([x['exact_mean_width'] for x in d])))
                else:row.update({key:None for key in ('K_RMS_displacement','signed_bias','coverage90','mean_width','exact_coverage90','exact_mean_width')})
                bins.append(row)
    result=dict(worlds=worlds,histories=records,correlations=correlations,sigma_bins=bins,seconds=time.perf_counter()-started,
                definition='logsumexp over usage minus log(number usage cells), centre each history and each model by its arithmetic mean across all nine K cells. OLS delta versus K with intercept. All ranges/RMS/slopes are log-likelihood units, not normalized posteriors.',
                caution='Correlations are descriptive; histories cluster by world. No likelihood offset, temperature, filtering prior or gate is changed.')
    (OUT/'terminal_curve_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('world_curves',worlds),('sigma_bins',bins)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Likelihood curve and sigma-bin diagnostics','','CPU IDLE; saved curves only. Exact/neural K curves marginalize usage with the uniform prior and are separately centred over K. No training or selection changes.','',
      '| J | Step | Pearson: slope vs signed K shift | Pearson: exact range vs absolute shift | Histories |','|---|---|---:|---:|---:|']
    for name,c in correlations.items():lines.append(f"| {name} | | {c['slope_vs_signed_displacement']['Pearson']:.6f} | {c['exact_range_vs_absolute_displacement']['Pearson']:.6f} | {c['slope_vs_signed_displacement']['n']} |")
    lines+=['','## Per-world centred curves','','Range is the mean of eight per-history exact ranges; min/max ranges and every per-history curve remain in JSON. Delta RMS pools histories and K cells. Largest absolute difference identifies its history and K.','',
      '| J | Seed | Step | Exact range | Delta RMS | Largest abs delta | K at largest | Mean slope |','|---|---|---|---:|---:|---:|---:|---:|']
    for r in worlds:lines.append(f"| {r['products']} | {r['seed']} | {r['step']} | {r['exact_range_mean']:.5f} | {r['delta_RMS_pooled']:.5f} | {r['largest_absolute_delta']:.5f} | {r['K_at_largest']:.1f} | {r['slope_mean']:+.5f} |")
    lines+=['','## Recovery by sigma bin','','Intervals are left-closed/right-open except the final bin includes0.30. Empty bins are NA, not zero.','',
      '| J | Step | Sigma | Worlds | RMS K shift | Bias | Coverage90 | Width | Exact width |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in bins:
        vals=['NA' if r[k] is None else f'{r[k]:.5f}' for k in ('K_RMS_displacement','signed_bias','coverage90','mean_width','exact_mean_width')]
        lines.append(f"| {r['products']} | {r['step']} | {r['sigma_low_inclusive']:.2f}–{r['sigma_high']:.2f} | {r['worlds']} | "+' | '.join(vals)+' |')
    lines+=['','Per-world CSV and full JSON are under followup_ABC/A. Six-world prefix analysis is saved separately when complete. No inference that the neural gap is excused by benchmark uncertainty is made.']
    (ROOT/'docs/phase4_likelihood_curve_diagnostic.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',seconds=result['seconds'],correlations=correlations,sigma_bins=bins)),flush=True)


if __name__=='__main__':main()
