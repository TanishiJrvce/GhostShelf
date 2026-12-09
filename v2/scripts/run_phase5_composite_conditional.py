"""Conditional focal-history composite on the same saved admission-pilot data."""
import json,time
from pathlib import Path
import numpy as np
from phase4_exact import Item,Scenario
from run_phase5_composite_validation import proxy,likelihood_increments,row_summary,metrics,clean,KGRID,OUT
from run_phase5_thin_slice import peak_memory_mb

def main():
    start=time.perf_counter();destination=OUT/'conditional';destination.mkdir(parents=True,exist_ok=True);rows=[];identity=[]
    for path in sorted((OUT/'pilot').glob('world_*.json')):
        old=json.loads(path.read_text());spec=old['scenario'];spec['items']=tuple(Item(**it) for it in spec['items']);base=Scenario(**spec)
        q=np.array(old['quantities']);prices=np.array(old['price_regimes']);paths=len(q);parts=[]
        for K in KGRID:
            terms=[]
            for focal in range(3):
                m,prior=proxy(base,focal,float(K));observed=np.stack((q[:,:,focal],q.sum(-1)-q[:,:,focal]),-1)
                joint=likelihood_increments(m,observed,prices,prior)
                rest=likelihood_increments(m,observed,prices,prior,observed_columns=[1])
                terms.append(joint-rest)
            parts.append(sum(terms))
        curves=np.stack(parts,-1);scores=curves.sum(1);full=np.array(old['exact_loglikelihood'])
        error=float(abs(scores[:,0]-full[:,0]).max());identity.append(error)
        if error>1e-7:raise RuntimeError('K0 conditional likelihood fails exact independence identity.')
        exact={k:np.array(v) for k,v in old['exact'].items()};estimate=row_summary(scores,old['K']);row=dict(index=old['index'],K=old['K'],exact=exact,raw=estimate)
        rng=np.random.default_rng(8000631+old['index'])
        for length in (13,26):
            blocks=curves.reshape(paths,156//length,length,len(KGRID)).sum(2);bootstrap=[]
            for _ in range(199):
                ids=rng.integers(blocks.shape[1],size=blocks.shape[1]);bootstrap.append(row_summary(blocks[:,ids].sum(1),old['K'])['mean'])
            low,high=np.quantile(np.array(bootstrap),[.05,.95],axis=0)
            row[f'block_{length}']=dict(mean=estimate['mean'],low=np.maximum(0,2*estimate['mean']-high),high=np.minimum(4,2*estimate['mean']-low))
        rows.append(row)
        (destination/path.name).write_text(json.dumps(clean(dict(**row,conditional_loglikelihood=scores,K0_identity_error=error)),indent=2))
        print(json.dumps(dict(worlds_done=len(rows),seconds=time.perf_counter()-start)),flush=True)
    score={k:metrics(rows,k) for k in ('exact','raw','block_13','block_26')}
    for k in ('raw','block_13','block_26'):score[k]['fractional_added_MSE']=(score[k]['mse']-score['exact']['mse'])/score['exact']['mse']
    result=dict(status='COMPLETE',scope='Same12 admission worlds/384 histories; focal history conditional on rest history under explicit sum-stock proxy; nuisance parameters known; not real-data validated',
                metrics=score,K0_identity_error=max(identity),seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
                limitations='Conditional components avoid repeatedly scoring rest marginals but still approximate positive-K joint dependence. Bootstrap intervals are not presumed calibrated.')
    (destination/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
