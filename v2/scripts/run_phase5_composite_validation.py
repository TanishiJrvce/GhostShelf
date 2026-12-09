"""Exact3 versus focal+aggregate-rest composite likelihood; CPU admission test.

This initial test deliberately uses commensurate units/common monetary
primitives and flat menus. It is not an aggregation theorem or a real-market
implementation. All consumptions and other costs are known; K alone unknown.
"""
from dataclasses import replace,asdict
from pathlib import Path
import argparse,json,time
import numpy as np
from phase4_exact import Item,Scenario,evaluate
from phase4_complete_reference import build_reference,solve_reference,improve
from phase5_grid_inference import posterior
from run_phase5_thin_slice import histories,peak_memory_mb

OUT=Path(__file__).resolve().parents[1]/'results/p5/composite_validation'
KGRID=np.arange(0,4.01,.5)

def likelihood_increments(model,q,prices,initial=None,observed_columns=None):
    physical=model['quantities']
    if observed_columns is not None:
        q=q[:,:,observed_columns];physical=physical[:,observed_columns]
    n,weeks,_=q.shape;states=len(model['inventory']);logs=model['logpolicy']
    prior=np.full(states,1/states) if initial is None else initial
    if not np.isclose(prior.sum(),1) or (prior<0).any():raise ValueError('Invalid declared stock prior.')
    alpha=np.full((n,states),-np.inf);positive=prior>0;alpha[:,positive]=np.log(prior[positive])
    increments=np.zeros((n,weeks));mapping={}
    for observation in np.unique(q.reshape(-1,q.shape[-1]),axis=0):mapping[tuple(observation)]=np.flatnonzero((physical==observation).all(-1))
    for week in range(weeks):
        following=np.full((n,states),-np.inf)
        labels,inverse=np.unique(q[:,week],axis=0,return_inverse=True)
        for label,observation in enumerate(labels):
            rows=np.flatnonzero(inverse==label);actions=mapping[tuple(observation)]
            flow=alpha[rows,:,None]+logs[prices[rows,week,None,None],np.arange(states)[None,:,None],actions[None,None,:]]
            target=model['next_indices'][:,actions][None]+np.arange(len(rows))[:,None,None]*states
            values=np.full(len(rows)*states,-np.inf);np.logaddexp.at(values,target.ravel(),flow.ravel());following[rows]=values.reshape(-1,states)
        z=np.logaddexp.reduce(following,axis=1)
        if not np.isfinite(z).all():raise RuntimeError('Candidate proxy assigns zero mass to a simulated history; no likelihood floor.')
        increments[:,week]=z;alpha=following-z[:,None]
    return increments

def proxy(base,focal,K):
    rest=[it for j,it in enumerate(base.items) if j!=focal];item=rest[0]
    if any((r.prices,r.holding_rate,r.shortage_cost,r.quantum,r.line_cost)!=(item.prices,item.holding_rate,item.shortage_cost,item.quantum,0.) for r in rest):
        raise ValueError('This admission proxy requires common rest units/primitives and zero line costs.')
    aggregate=replace(item,capacity=sum(r.capacity for r in rest),usage=sum(r.usage for r in rest),order_multiple=1.)
    s=replace(base,items=(base.items[focal],aggregate),shared_order_cost=K)
    menus=[[dict(model='flat',base_price=p,breaks=[],discounts=[]) for p in it.prices] for it in s.items]
    m=build_reference(s,menus)
    # Preserve multiplicities of nominal rest action compositions. This still
    # cannot recover lost individual-capacity/stockout constraints.
    totals=np.add.outer(np.arange(rest[0].capacity+1),np.arange(rest[1].capacity+1)).ravel()
    counts=np.array([(totals==q).sum() for q in m['quantities'][:,1]],float)
    if (counts<=0).any():raise RuntimeError('Rest action has no physical composition.')
    m['cost']-=s.sigma*np.log(counts)[None,None,:]
    value=np.zeros(m['cost'].shape[:2])
    for _ in range(100):
        p,logs=improve(m,value);value=evaluate(m,p,logs);updated,newlogs=improve(m,value)
        if abs(updated-p).sum(-1).max()/2<=1e-8:
            m.update(policy=updated,logpolicy=newlogs);break
    else:raise RuntimeError('Composite reference did not converge.')
    # Push forward the same uniform component-stock prior; uniform aggregate
    # stock would introduce an additional, unnecessary prior mismatch.
    grid=[np.arange(r.capacity/r.quantum+1)*r.quantum for r in rest]
    total_stock=np.add.outer(*grid).ravel()
    prior=np.array([(total_stock==row[1]).sum()/len(total_stock)/(base.items[focal].capacity/base.items[focal].quantum+1) for row in m['inventory']])
    return m,prior

def row_summary(scores,truth):
    grid=KGRID[:,None];p=posterior(scores,grid,[truth])
    return dict(mean=p['mean'][:,0],low=p['low'][:,0],high=p['high'][:,0])

def metrics(rows,key):
    estimates=np.concatenate([r[key]['mean'] for r in rows]);truth=np.concatenate([np.full(len(r[key]['mean']),r['K']) for r in rows]);lo=np.concatenate([r[key]['low'] for r in rows]);hi=np.concatenate([r[key]['high'] for r in rows])
    return dict(histories=len(estimates),rmse=float(np.sqrt(((estimates-truth)**2).mean())),mse=float(((estimates-truth)**2).mean()),bias=float((estimates-truth).mean()),coverage90=float(((lo<=truth)&(truth<=hi)).mean()),mean_interval_width=float((hi-lo).mean()))

def one_world(index,paths,bootstraps):
    rng=np.random.default_rng(7700631+index);price=float(rng.uniform(.8,1.2));holding=float(rng.uniform(.05,.15))
    items=tuple(Item(2,float(rng.choice([.5,1.])),(price,.9*price,1.1*price),line_cost=0.,holding_rate=holding) for _ in range(3))
    K=float(rng.choice(KGRID));base=Scenario(items,K,float(rng.uniform(.1,.25)),beta=.999,price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)))
    menus=[[dict(model='flat',base_price=p,breaks=[],discounts=[]) for p in it.prices] for it in items]
    true=solve_reference(base,menus);q,prices,_=histories(true,true['policy'],paths,156,7800631+index)
    joint=[];composite=[]
    for candidate in KGRID:
        full=true if candidate==K else solve_reference(replace(base,shared_order_cost=float(candidate)),menus)
        joint.append(likelihood_increments(full,q,prices).sum(1));parts=[]
        for focal in range(3):
            m,initial=proxy(base,focal,float(candidate));observed=np.stack((q[:,:,focal],q.sum(-1)-q[:,:,focal]),-1)
            parts.append(likelihood_increments(m,observed,prices,initial))
        composite.append(sum(parts))
    joint=np.stack(joint,-1);composite=np.stack(composite,-1)
    exact=row_summary(joint,K);raw=row_summary(composite.sum(1),K);result=dict(index=index,K=K,known_consumptions=[i.usage for i in items],exact=exact,raw=raw,
        scenario=asdict(base),menus=menus,quantities=q,price_regimes=prices,K_grid=KGRID,
        exact_loglikelihood=joint,composite_loglikelihood=composite.sum(1),composite_weekly_increments=composite)
    for length in (13,26):
        blocks=composite.reshape(paths,156//length,length,len(KGRID)).sum(2)
        estimates=[]
        for _ in range(bootstraps):
            # Resample conditional log-likelihood contributions, retaining
            # their original filtered-stock contexts. Never stitch stock paths.
            selected=rng.integers(blocks.shape[1],size=blocks.shape[1]);score=blocks[:,selected].sum(1)
            estimates.append(row_summary(score,K)['mean'])
        estimates=np.stack(estimates);low,high=np.quantile(estimates,[.05,.95],axis=0)
        result[f'block_{length}']=dict(mean=raw['mean'],low=np.maximum(0,2*raw['mean']-high),high=np.minimum(4,2*raw['mean']-low))
    return result

def clean(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    return value

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['dry','pilot'],required=True);ap.add_argument('--worlds',type=int,default=12);ap.add_argument('--paths',type=int,default=32);ap.add_argument('--bootstraps',type=int,default=199);args=ap.parse_args()
    if args.stage=='pilot' and json.loads((OUT/'dry/summary.json').read_text())['status']!='COMPLETE':raise RuntimeError('Pass representative CPU dry run first.')
    start=time.perf_counter();out=OUT/args.stage;out.mkdir(parents=True,exist_ok=True);rows=[]
    for index in range(args.worlds):
        r=one_world(index,args.paths,args.bootstraps);rows.append(r);(out/f'world_{index:03d}.json').write_text(json.dumps(clean(r),indent=2))
        (out/'progress.json').write_text(json.dumps(dict(status='RUNNING',worlds_done=len(rows),worlds_total=args.worlds,seconds=time.perf_counter()-start)))
        print(json.dumps(dict(worlds_done=len(rows),seconds=time.perf_counter()-start)),flush=True)
    score={key:metrics(rows,key) for key in ('exact','raw','block_13','block_26')}
    for key in ('raw','block_13','block_26'):score[key]['fractional_added_MSE']=(score[key]['mse']-score['exact']['mse'])/score['exact']['mse']
    report=dict(status='COMPLETE',scope='Best-case commensurate-unit flat-menu aggregation admission pilot; known consumption/nuisance primitives; no real-data use',
                worlds=args.worlds,histories_per_world=args.paths,bootstraps=args.bootstraps,metrics=score,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
                uncertainty='Within-store conditional-loglikelihood block-objective bootstrap; basic intervals; not a generative stitched-history bootstrap. Raw intervals are credible intervals; corrected intervals are approximate confidence intervals.',
                limitations='Aggregation makes rest stock fungible and loses individual constraints. Bootstrap does not correct structural point bias. Flat-menu pilot does not validate heterogeneous market menus.')
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
