"""CPU NumPy estimation worker; clustered bootstrap refits each Phase 3 estimator."""
import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

from phase2_runtime import peak_mb
from phase3_stats import bootstrap_weights,interval,divide,bunching_estimate,dollar_notch_cost,within_moments,switch_estimate,familywise_placebos
from phase3_events import numeric,read_rows,estimate_events


def clean(value):
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value


def write_table(folder,name,rows,fields=None):
    rows=[clean(r) for r in rows]
    keys=fields or list(dict.fromkeys(k for r in rows for k in r))
    with (folder/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def histograms(folder,weights):
    designs=json.loads((folder/'bunching_designs.json').read_text())
    source=numeric(folder/'histograms.csv');results=[];costs=[];curves=[];placebos=[];stored={}
    for d in designs:
        rows=source[source[:,0]==d['d']]
        if len(rows):
            rows=rows[(rows[:,2]>=0)&(rows[:,2]<d['bins'])]
        if len(rows):
            ids,inverse=np.unique(rows[:,1].astype(int),return_inverse=True)
            matrix=np.zeros((len(ids),d['bins']))
            np.add.at(matrix,(inverse,rows[:,2].astype(int)),rows[:,3])
            counts=weights[d['market']][:,ids]@matrix
        else:counts=np.zeros((len(weights[d['market']]),d['bins']))
        result=bunching_estimate(counts,d);row={k:d[k] for k in ('d','market','name','kind','channel','period','threshold','window','placebo','primary')}
        row.update(comparisons=int(counts[0].sum()),status=result['status'],**interval(result['mass_fraction']))
        results.append(row);stored[d['d']]=(d,result)
        if d['primary']:
            for i,x in enumerate(result['x']):
                uncertainty=interval(result['prediction'][:,i])
                curves.append(dict(d=d['d'],name=d['name'],market=d['market'],x=float(x),observed=float(counts[0,i]),
                    counterfactual=float(result['prediction'][0,i]),counterfactual_lower=uncertainty['lower'],
                    counterfactual_upper=uncertainty['upper'],identified_bootstraps=uncertainty['identified_bootstraps']))
            # Raw retail shuffling often retains real breaks. Its level mass has
            # no zero null; the independent matched-preperiod test replaces it.
            if d['placebo'] and d['market']=='austin' and d['period']=='all':
                placebos.append((f"{d['market']}_{d['name']}",result['mass_fraction']))
        if d['kind']=='notch' and d['primary']:
            for elasticity in (.5,1.,2.):
                draws=dollar_notch_cost(d['threshold'],result['hole_upper'],elasticity)
                costs.append(dict(market=d['market'],channel=d['channel'],period=d['period'],threshold=d['threshold'],
                    elasticity_assumption=elasticity,hole_right_censored=bool(result['hole_censored'][0]),
                    interpretation='Conditional lower bound' if result['hole_censored'][0] else 'Conditional isoelastic utility cost; not point identified without elasticity',
                    status=result['status'],**interval(draws)))
    changes=[]
    for channel in ('PO','CT','DO'):
        rows={}
        for d,r in stored.values():
            if d['primary'] and d['market']=='austin' and d['channel']==channel:
                rows[(d['threshold'],d['period'])]=r['mass_fraction']
        for old,new,label in ((78000,100000,'state_threshold_change_contrast'),(4000,10000,'placebo_threshold_change_contrast')):
            keys=[(new,'from_2025_09_01'),(new,'before_2025_09_01'),(old,'from_2025_09_01'),(old,'before_2025_09_01')]
            if all(k in rows for k in keys):
                draws=rows[keys[0]]-rows[keys[1]]-rows[keys[2]]+rows[keys[3]]
                changes.append(dict(channel=channel,design=label,status='DESCRIPTIVE_CHANNEL_CONTRAST_CITY_TIMING_UNCONFIRMED',**interval(draws)))
    write_table(folder,'bunching_estimates.csv',results)
    write_table(folder,'notch_costs.csv',costs)
    write_table(folder,'bunching_curves.csv',curves)
    write_table(folder,'threshold_change.csv',changes)
    return placebos


def avoidance(folder,weights):
    source=read_rows(folder/'avoidance_counts.csv');groups=defaultdict(list);output=[]
    for r in source:groups[(r['threshold'],r['channel'],r['period'])].append(r)
    for (threshold,channel,period),rows in groups.items():
        categories=sorted({r['category'] for r in rows});matrix=np.zeros((weights.shape[1],len(categories)))
        for r in rows:matrix[int(r['b']),categories.index(r['category'])]+=float(r['n'])
        totals=weights@matrix
        for i,category in enumerate(categories):
            output.append(dict(threshold=int(threshold),channel=channel,period=period,category=category,
                near_threshold_orders=int(totals[0].sum()),candidate_orders=int(totals[0,i]),
                interpretation='Share of observed near-threshold orders, not an identified share of intentional avoidance',
                **interval(divide(totals[:,i],totals.sum(axis=1)))))
    write_table(folder,'avoidance_shares.csv',output)


def inventory(folder,weights):
    slopes=[];stages=[];gaps=[]
    for market in ('iowa','online_retail_ii'):
        data=numeric(folder/('usage_'+market+'.csv'))
        if not len(data):continue
        b,fe,freq=[data[:,i].astype(int) for i in range(3)];x,y,z=[data[:,i] for i in (3,4,5)]
        print('Bootstrap out-of-period slopes: '+market,flush=True)
        ols,_=within_moments(b,fe,x,y,weights[market],freq)
        valid=np.isfinite(z)
        if valid.any():
            iv,first=within_moments(b[valid],fe[valid],x[valid],y[valid],weights[market],freq[valid],z[valid])
        else:iv=first=np.full_like(ols,np.nan)
        for j,label in enumerate(('1-12','13-26','27-39','40+','pooled_frequency_strata')):
            for method,values in (('lagged_OLS',ols),('year_minus_2_IV',iv)):
                summary=interval(values[:,j])
                slopes.append(dict(market=market,frequency=label,method=method,
                    observations=int(np.sum(valid if j==4 else (valid&(freq==j)))) if method.endswith('IV') else int(len(b) if j==4 else np.sum(freq==j)),
                    status='DESCRIPTIVE_OUT_OF_PERIOD_WITHIN_PRODUCT' if summary['estimate'] is not None else 'NOT_ESTIMABLE_WITHIN_PRODUCT_VARIATION',**summary))
            summary=interval(first[:,j]);weak=summary['lower'] is None or summary['lower']<=0<=summary['upper']
            stages.append(dict(market=market,frequency=label,weak_first_stage=weak,
                interpretation='Lag exclusion is an assumption; a strong first stage does not establish it.',**summary))
        source=read_rows(folder/('gap_'+market+'.csv'))
        for seasonal,gap in sorted({(r['seasonal'],r['gap']) for r in source}):
            rows=[r for r in source if r['seasonal']==seasonal and r['gap']==gap]
            matrix=np.zeros((weights[market].shape[1],3))
            for r in rows:matrix[int(r['b'])]+=[float(r[k]) for k in ('sxx','sxy','n')]
            total=weights[market]@matrix
            gaps.append(dict(market=market,seasonal=seasonal,gap=gap,observations=int(total[0,2]),
                status='WITHIN_BUYER_PRODUCT_CLUSTER_BOOTSTRAP',**interval(divide(total[:,1],total[:,0]))))
    write_table(folder,'inventory_slopes.csv',slopes)
    write_table(folder,'iv_first_stages.csv',stages)
    write_table(folder,'order_size_gap_slopes.csv',gaps)
    observations=numeric(folder/'switch_observations.csv')
    switch=[]
    if len(observations):
        print('Bootstrap weekly transition and EOQ ratios',flush=True)
        result=switch_estimate(observations,weights['iowa'])
        for metric in ('price_elasticity_of_transition','c50','k_over_h'):
            switch.append(dict(market='iowa',metric=metric,observations=len(observations),
                reference_price=result['reference_price'],reference_cycle_weeks=result['reference_cycle_weeks'],
                interpretation='EOQ-implied, conditional on stationary usage and optimal ordering' if metric=='k_over_h' else
                    '50% purchase-occasion probability transition; between-product price association, not a causal elasticity',
                **interval(result[metric])))
    write_table(folder,'weekly_transition.csv',switch)


def run(folder,repetitions,seed):
    start=time.perf_counter();folder=Path(folder)
    clusters=read_rows(folder/'buyer_clusters.csv')
    weights={r['market']:bootstrap_weights(int(r['clusters']),repetitions,seed+i*1009) for i,r in enumerate(sorted(clusters,key=lambda r:r['market']))}
    tests=histograms(folder,weights)
    validation=folder/'retail_validation_v3'
    if validation.exists() and (validation/'contrasts.csv').exists():
        from phase3_retail_stats import estimate as retail_estimate
        retail_rows,retail_tests,price_validation=retail_estimate(validation,weights['online_retail_ii'])
        tests.extend(retail_tests)
        write_table(folder,'retail_validation_estimates.csv',retail_rows)
        write_table(folder,'retail_heldout_price_validation.csv',price_validation)
    print('Bunching and conditional dollar-cost estimates complete',flush=True)
    avoidance(folder,weights['austin'])
    inventory(folder,weights)
    print('Bootstrap product seasonality and horizon responses',flush=True)
    event=estimate_events(folder,weights);tests.extend(event['placebos'])
    for filename,key in [('event_estimates.csv','estimates'),('temporary_cut_responses.csv','temporary'),('purchase_response_fade.csv','fade'),('event_eligibility.csv','eligibility')]:
        write_table(folder,filename,event[key])
    placebo_rows,gate=familywise_placebos(tests)
    estimable=[r for r in placebo_rows if r.get('estimable')]
    families=dict(fake_threshold_4000=any('austin_' in r['test'] and r['test'].endswith('_4000') for r in estimable),
        fake_threshold_10000=any('austin_' in r['test'] and r['test'].endswith('_10000') for r in estimable),
        fake_price_dates=any(r['test'].startswith('fake_price_date') for r in estimable),
        shuffled_schedules=any('shuffled' in r['test'] for r in estimable))
    gate['families_covered']=families
    gate['passed']=gate['passed'] and all(families.values())
    if not all(families.values()):gate['status']='NOT_PASSED_MISSING_IDENTIFIABLE_PLACEBO_FAMILY'
    gate.update(repetitions=repetitions,seed=seed,design_version=3,
        retail_null='Fixed-quantity changes before activation of a future donor break; same held-out buyers, genuinely inactive local menus.',
        legacy_retail_shuffle_role='Diagnostic only: unchanged real breaks violate its old zero-mass null.',
        scope='Phase 3 resampled estimators, conditional on independent menu measurement; full learned-pipeline uncertainty remains a later requirement.')
    write_table(folder,'placebo_tests.csv',placebo_rows)
    (folder/'placebo_gate.json').write_text(json.dumps(clean(gate),indent=2,allow_nan=False),encoding='utf-8')
    (folder/'estimation_runtime.json').write_text(json.dumps(dict(seconds=round(time.perf_counter()-start,3),
        peak_working_set_mb=peak_mb(),device='CPU',repetitions=repetitions,seed=seed),indent=2),encoding='utf-8')
    print(json.dumps(dict(estimation_seconds=round(time.perf_counter()-start,1),peak_mb=peak_mb(),placebo_gate=gate['status'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path);parser.add_argument('--bootstrap-reps',type=int,default=399);parser.add_argument('--seed',type=int,default=17031)
    args=parser.parse_args()
    if args.bootstrap_reps<1:parser.error('Bootstrap repetitions must be positive.')
    run(args.folder,args.bootstrap_reps,args.seed)
