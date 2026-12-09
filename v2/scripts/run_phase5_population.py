"""CPU conditional recovery benchmark, exact decoder and fully mixed K hierarchy.

Both consumption rates and one sharedK per store are unknown. Other costs,
capacities, price process and sigma are known. This is not full encoder V2.
"""
from datetime import date,timedelta
from dataclasses import asdict
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from phase4_exact import Item,Scenario
from phase4_complete_reference import solve_reference
from phase5_history_adapter import buyer_history
from phase5_decoder_interface import attach_frozen_menus,decoder_from_config
from phase5_grid_inference import posterior,check
from run_phase5_thin_slice import histories,peak_memory_mb

OUT=Path(__file__).resolve().parents[1]/'results/p5/population_exact'

def write_json(path,value):
    # JSON null explicitly encodes impossible-candidate log likelihoods. Never
    # emit nonstandard -Infinity or replace them by a finite likelihood floor.
    def encode(v):
        if isinstance(v,(float,np.floating)) and not np.isfinite(v):
            if np.isneginf(v):return None
            raise ValueError('NaN/+infinity may not enter a saved benchmark.')
        if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [encode(x) for x in v]
        return v
    path.write_text(json.dumps(encode(value),indent=2,allow_nan=False))

def lse(x,axis=-1):
    m=np.max(x,axis=axis,keepdims=True);finite=np.isfinite(m)
    safe=np.where(finite,m,0.)
    with np.errstate(divide='ignore'):
        value=np.log(np.exp(x-safe).sum(axis=axis,keepdims=True))+safe
    return np.squeeze(np.where(finite,value,-np.inf),axis=axis)

def one_store(index,weeks,beta,truth_prior="population"):
    rng=np.random.default_rng(6700631+index);Kgrid=np.arange(0,4.01,.5)
    # Declared population; uniform hyperprior includes its exact(mu,tau).
    population=np.exp(-.5*((Kgrid-2.)/1.)**2);population/=population.sum()
    K=float(rng.choice(Kgrid,p=population if truth_prior=="population" else np.full(len(Kgrid),1/len(Kgrid))));items=[];menus=[];usages=[]
    persistence=float(rng.uniform(.6,.95));transition=tuple(tuple(persistence if r==s else (1-persistence)/2 for s in range(3)) for r in range(3))
    kinds=['flat','case','all_units','incremental','pack']
    for j in range(2):
        capacity=int(rng.integers(2,5));grid=np.arange(.5,capacity/2+.01,.5).tolist();usage=float(rng.choice(grid));usages.append(grid)
        price=float(rng.uniform(.8,2.));prices=(price,.9*price,1.1*price);kind=kinds[(index+j)%len(kinds)]
        item=Item(capacity,usage,prices,line_cost=float(rng.uniform(.05,.4)),holding_rate=float(rng.uniform(.04,.15)),order_multiple=2. if kind=='case' else 1.)
        items.append(item);regimes=[]
        for p in prices:
            if kind=='pack':regimes.append(dict(model='pack',packs=[dict(quantity=.5,cost=.51*p),dict(quantity=1.,cost=p),dict(quantity=2.,cost=1.7*p)]))
            elif kind in ('all_units','incremental'):regimes.append(dict(model=kind,base_price=p,breaks=[.5,capacity-.5],discounts=[.05*p,.1*p]))
            else:regimes.append(dict(model='flat',base_price=p,breaks=[],discounts=[]))
        menus.append(regimes)
    scenario=Scenario(tuple(items),K,float(rng.uniform(.08,.25)),beta=beta,price_transition=transition)
    model=solve_reference(scenario,menus);q,prices,_=histories(model,model['policy'],1,weeks,6800631+index)
    origin=date(2025,1,6);rows=[];lookup={}
    for t,values in enumerate(q[0]):
        for j,value in enumerate(values):
            if value>0:rows.append(dict(market='simulation',buyer=f'store{index}',product=f'p{j}',quantity_unit='physical_units',line_id=f'{index}:{t}:{j}',date=(origin+timedelta(days=t*7)).isoformat(),order_id=f'{index}:{t}',quantity=float(value),posted_price=items[j].prices[prices[0,t]],posted_price_provenance='SIMULATED_POSTED'))
        for day in (origin+timedelta(days=t*7),origin+timedelta(days=t*7+6)):
            for j in range(2):lookup[('simulation',f'p{j}',day.strftime('%Y-%m'))]=dict(price_regimes=menus[j],source='SIMULATED_FROZEN_SCHEMA')
    history=buyer_history(rows,origin.isoformat(),(origin+timedelta(days=weeks*7-1)).isoformat(),[(f'p{j}','physical_units') for j in range(2)])
    if not np.array_equal(history['recorded_purchase_quantities'],q[0]):raise RuntimeError('Adapter changed observations.')
    history=attach_frozen_menus(history,lookup);history['price_regimes']=prices[0].tolist()
    decoder=decoder_from_config(dict(backend='exact'),scenario)
    candidates=np.array([(a,b,k) for a in usages[0] for b in usages[1] for k in Kgrid])
    scores=np.array([decoder.log_likelihood(history,dict(K=float(k),consumption=[a,b])) for a,b,k in candidates])
    truth=np.array([items[0].usage,items[1].usage,K]);summary=posterior(scores[None],candidates,truth)
    return dict(index=index,seed=6700631+index,truth=truth.tolist(),candidates=candidates.tolist(),scores=scores.tolist(),
                score_encoding='null means impossible candidate (-infinity log likelihood)',history=history,scenario=asdict(scenario),menus=menus,generating_K_prior=(population.tolist() if truth_prior=="population" else np.full(len(Kgrid),1/len(Kgrid)).tolist()),inference_K_prior=np.full(len(Kgrid),1/len(Kgrid)).tolist(),
                unpooled={k:v[0].tolist() for k,v in summary.items() if k!='weights'},
                capacities=[i.capacity for i in items],sigma=scenario.sigma,beta=beta,known_other_costs=True)

def summary(rows,key):
    mean=np.array([r[key]['mean'] for r in rows]);truth=np.array([r['truth'] for r in rows]);lo=np.array([r[key]['low'] for r in rows]);hi=np.array([r[key]['high'] for r in rows])
    coverage=((lo<=truth)&(truth<=hi)).mean(0)
    return dict(stores=len(rows),parameter_order=['consumption1','consumption2','K'],coverage90=coverage.tolist(),
                rmse=np.sqrt(((mean-truth)**2).mean(0)).tolist(),bias=(mean-truth).mean(0).tolist(),
                mean_interval_width=(hi-lo).mean(0).tolist())

def pool(rows):
    K=np.arange(0,4.01,.5);hypers=[(mu,tau) for mu in np.arange(.5,3.51,.5) for tau in (.5,1.,1.5,2.)]
    priors=np.array([-.5*((K-mu)/tau)**2 for mu,tau in hypers]);priors-=lse(priors)[:,None]
    evidence=[];joint=[]
    for r in rows:
        grid=np.array(r['candidates']);scores=np.array(r['scores']);ids=np.rint(grid[:,2]*2).astype(int)
        logjoint=scores[None]+priors[:,ids]-np.log(len(grid)/len(K));joint.append(logjoint);evidence.append(lse(logjoint))
    hyper=np.sum(evidence,axis=0)-np.log(len(hypers));hyper-=lse(hyper)
    for r,logjoint,normalizer in zip(rows,joint,evidence):
        marginal=lse((logjoint-normalizer[:,None]+hyper[:,None]).T,axis=1)
        result=posterior(marginal[None],r['candidates'],r['truth']);r['pooled']={k:v[0].tolist() for k,v in result.items() if k!='weights'}
    return dict(hyperparameters=hypers,posterior=np.exp(hyper).tolist(),true_hyperparameters=[2.,1.],
                method='Full finite-grid hyperparameter integration, not plug-in empirical Bayes; same histories; sharedK in joint basket likelihood')

def check_hierarchy():
    # Independent enumeration over hyperparameters and both stores' K values
    # catches self-double-counting and premature plug-in hyperparameter use.
    grid=np.array([[.5,.5,k] for k in np.arange(0,4.01,.5)])
    scores=[-.5*((grid[:,2]-1.)/.7)**2,-.5*((grid[:,2]-3.)/1.2)**2]
    rows=[dict(candidates=grid.tolist(),scores=s.tolist(),truth=[.5,.5,2.]) for s in scores]
    fitted=pool(rows);joint=np.zeros((9,9))
    for mu,tau in fitted['hyperparameters']:
        prior=np.exp(-.5*((grid[:,2]-mu)/tau)**2);prior/=prior.sum()
        joint+=np.outer(prior*np.exp(scores[0]),prior*np.exp(scores[1]))/len(fitted['hyperparameters'])
    joint/=joint.sum();expected=[float(joint.sum(axis=1)@grid[:,2]),float(joint.sum(axis=0)@grid[:,2])]
    error=max(abs(r['pooled']['mean'][2]-value) for r,value in zip(rows,expected))
    if error>1e-12:raise RuntimeError('Hierarchical inference differs from brute-force joint posterior.')
    return dict(status='PASS',joint_enumeration_mean_error=error,stores=2)

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--stores',type=int,default=100);ap.add_argument('--weeks',type=int,default=156);ap.add_argument('--stage',choices=['dry','full'],default='dry');ap.add_argument('--beta',type=float,default=.999);args=ap.parse_args()
    if not 0<args.beta<1:raise ValueError('Discount factor must be in(0,1).')
    OUT=OUT/('beta_'+str(args.beta).replace('.','p'))
    if args.stage=='full':
        dry=json.loads((OUT/'dry/manifest.json').read_text())
        if dry['status']!='COMPLETE':raise RuntimeError('Pass CPU population dry run first.')
    check();hierarchy_check=check_hierarchy();start=time.perf_counter();out=OUT/args.stage;out.mkdir(parents=True,exist_ok=True);rows=[]
    manifest=dict(status='RUNNING',stores=args.stores,weeks=args.weeks,beta=args.beta,device='cpu',GPU_training_changed=False)
    try:
        for index in range(args.stores):
            path=out/f'store_{index:04d}.json'
            row=one_store(index,args.weeks,args.beta);rows.append(row);write_json(path,row)
            manifest.update(stores_done=len(rows),seconds=time.perf_counter()-start);(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
            print(json.dumps(dict(stores_done=len(rows),seconds=manifest['seconds'])),flush=True)
        unpooled=summary(rows,'unpooled');hyper=pool(rows);pooled=summary(rows,'pooled')
        result=dict(status='COMPLETE',scope='Conditional exact benchmark: both consumptions and storeK unknown; all other primitives known; not full amortised encoder V2',
                    stores=args.stores,weeks=args.weeks,beta=args.beta,unpooled=unpooled,pooled=pooled,hierarchy=hyper,hierarchy_check=hierarchy_check,
                    seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),rows=rows)
        write_json(out/'summary.json',result);manifest.update(status='COMPLETE',seconds=result['seconds'],peak_cpu_mb=result['peak_cpu_mb'])
        print(json.dumps({k:v for k,v in result.items() if k not in ('rows','hierarchy')}),flush=True)
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:(out/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
