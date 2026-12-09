"""Saved step-200 inference errors versus K/sigma; no model run or training change."""
import csv,json
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort
from scipy.stats import spearmanr

def correlation(x,y):
    return dict(pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(spearmanr(x,y).statistic))

def summarize(rows):
    x=np.array([r['K_sigma'] for r in rows]);bias=np.array([r['absolute_signed_bias'] for r in rows]);rms=np.array([r['rms_displacement'] for r in rows])
    median=float(np.median(x));upper=x>median
    result=dict(worlds=len(rows),median_K_sigma=median,absolute_signed_bias=correlation(x,bias),rms_displacement=correlation(x,rms),groups={})
    for name,mask in [('lower_half',~upper),('upper_half',upper)]:
        result['groups'][name]=dict(worlds=int(mask.sum()),mean_absolute_signed_bias=float(bias[mask].mean()),mean_rms_displacement=float(rms[mask].mean()),
            share_squared_displacement=float((rms[mask]**2).sum()/(rms**2).sum()),positive_added_MSE=float(sum(max(r['added_MSE'],0) for r,m in zip(rows,mask) if m)))
    return result

def main():
    torch.set_num_threads(1)
    s=json.loads((rt.OUT/'extended_runout_history/selection/step_000200.json').read_text());rows=[]
    for w in s['worlds']:
        g=cohort(w['seed'],w['products'],8,'cpu','selection');sigma=float(g['records'][0]['world']['sigma'][0]);K=w['truth'][1]
        rows.append(dict(seed=w['seed'],products=w['products'],K=K,sigma=sigma,K_sigma=K/sigma,signed_bias=w['signed_neural_minus_exact'][1],absolute_signed_bias=abs(w['signed_neural_minus_exact'][1]),rms_displacement=w['rms_displacement'][1],added_MSE=w['absolute_added_mse'][1]))
    result=dict(scope='Saved step200 selection,16 worlds per size; not a causal test or architecture decision',by_products={str(j):summarize([r for r in rows if r['products']==j]) for j in (2,3)},pooled=summarize(rows),three_without_canary=summarize([r for r in rows if r['products']==3 and r['seed']!=1740946]),rows=rows)
    result['positive_K_only']={}
    for j,omit in ((2,False),(3,False),(3,True)):
        subset=[r for r in rows if r['products']==j and r['K']>0 and (not omit or r['seed']!=1740946)]
        x=np.array([r['K_sigma'] for r in subset])
        values={key:correlation(x,np.array([r[key] for r in subset])) for key in ('absolute_signed_bias','rms_displacement')}
        values['worlds']=len(subset)
        result['positive_K_only'][str(j)+('_without_canary' if omit else '')]=values
    out=rt.OUT/'runout_history_v2/bias_scale_diagnostic';rt.dump(out/'summary.json',result)
    with (out/'worlds.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)

if __name__=='__main__':main()
