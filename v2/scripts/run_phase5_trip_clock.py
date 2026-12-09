"""CPU exact solution of the documented coarse trip-clock surrogate."""
from dataclasses import replace
from itertools import product
import argparse,json,time
from pathlib import Path
import numpy as np
from phase4_exact import Item,Scenario,logsumexp
from phase4_complete_reference import solve_reference
from run_phase5_composite_validation import OUT,KGRID,row_summary,metrics,clean
from run_phase5_thin_slice import peak_memory_mb


def clock_model(base,menus,focal,K):
    rest=[i for i in range(len(base.items)) if i!=focal]
    singles=[]
    for j in rest:
        one=replace(base,items=(base.items[j],),shared_order_cost=float(K))
        singles.append(solve_reference(one,[menus[j]]))
    configurations=list(product(*(range(len(s['inventory'])) for s in singles)))
    def clock(stocks):return int(min(np.floor(stock/base.items[j].usage) for stock,j in zip(stocks,rest)))
    clocks=[clock([singles[k]['inventory'][state,0] for k,state in enumerate(ids)]) for ids in configurations]
    C=max(clocks)+1;freq=np.bincount(clocks,minlength=C).astype(float);freq/=freq.sum()
    weight=np.zeros((3,C,2,C))
    for regime in range(3):
        opened=[]
        for single in singles:
            logs=single['logpolicy'][regime]+float(K)/base.sigma*(single['quantities'][:,0]>0)[None]
            logs-=logsumexp(logs,axis=-1)[:,None];opened.append(np.exp(logs))
        for c in range(C):
            ids_for_c=[v for v,k in zip(configurations,clocks) if k==c]
            for ids in ids_for_c:
                for actions in product(*(range(len(s['quantities'])) for s in singles)):
                    mass=np.prod([opened[k][state,action] for k,(state,action) in enumerate(zip(ids,actions))])/len(ids_for_c)
                    event=int(any(singles[k]['quantities'][action,0]>0 for k,action in enumerate(actions)))
                    after=[singles[k]['next_stock'][state,action,0] for k,(state,action) in enumerate(zip(ids,actions))]
                    weight[regime,c,event,clock(after)]+=mass
    if abs(weight.sum((2,3))-1).max()>1e-12:raise RuntimeError('Trip-clock reference weights do not normalize.')
    hazard=weight.sum(-1);reset=np.divide(weight,hazard[:,:,:,None],out=np.zeros_like(weight),where=hazard[:,:,:,None]>0)
    own=solve_reference(replace(base,items=(base.items[focal],),shared_order_cost=0.),[menus[focal]])
    Sf=len(own['inventory']);actions=list(product(range(len(own['quantities'])),(0,1)));A=len(actions);S=Sf*C
    cost=np.zeros((3,S,A));prior=np.full((3,S,A),-np.inf);transition=np.zeros((3,S,A,S));valid=np.zeros((3,S,A),bool)
    for regime in range(3):
        for state in range(Sf):
            for c in range(C):
                row=state*C+c
                for a,(quantity,event) in enumerate(actions):
                    h=hazard[regime,c,event]
                    valid[regime,row,a]=own['valid'][regime,state,quantity] and h>0
                    if h>0:prior[regime,row,a]=np.log(h)
                    cost[regime,row,a]=own['cost'][regime,state,quantity]+K*bool(event or own['quantities'][quantity,0]>0)
                    target=own['next_indices'][state,quantity]
                    transition[regime,row,a,target*C:(target+1)*C]=reset[regime,c,event]
    P=np.asarray(base.price_transition);value=np.zeros((3,S))
    def improve(v):
        future=P@(v-v[0,0]);q=cost+base.beta*np.einsum('rsat,rt->rsa',transition,future)
        logits=np.where(valid,prior-q/base.sigma,-np.inf);logs=logits-logsumexp(logits,axis=-1)[:,:,None]
        return np.exp(logs),logs
    policy,logs=improve(value)
    for iteration in range(100):
        local=np.einsum('rsa,rsat->rst',policy,transition)
        kernel=(local[:,:,None,:]*P[:,None,:,None]).reshape(3*S,3*S)
        if abs(kernel.sum(-1)-1).max()>1e-10:raise RuntimeError('Clock controlled kernel loses mass.')
        relative_logs=np.where(valid,logs-np.where(valid,prior,0),0)
        reward=(policy*(cost+base.sigma*relative_logs)).sum(-1)
        value=np.linalg.solve(np.eye(3*S)-base.beta*kernel,reward.ravel()).reshape(3,S)
        updated,newlogs=improve(value);error=abs(updated-policy).sum(-1).max()/2;policy,logs=updated,newlogs
        if error<=1e-8:break
    else:raise RuntimeError('Clock soft policy iteration did not converge.')
    independent_error=None
    if K==0:
        marginal=policy.reshape(3,Sf,C,len(own['quantities']),2).sum(-1)
        independent_error=float(abs(marginal-own['policy'][:,:,None,:]).max())
        if independent_error>1e-7:raise RuntimeError('K0 focal policy fails exact independence.')
    return dict(policy=policy,logs=logs,kernel=transition,initial=np.tile(freq/Sf,Sf),quantities=np.array([own['quantities'][q,0] for q,e in actions]),events=np.array([e for q,e in actions]),K0_policy_error=independent_error,states=S,iterations=iteration+1)


def score(model,quantities,events,prices,conditional_focal=True):
    n,T=events.shape;S=len(model['initial']);alpha=np.full((n,S),-np.inf);positive=model['initial']>0;alpha[:,positive]=np.log(model['initial'][positive]);increments=np.zeros((n,T))
    kernel=np.full_like(model['kernel'],-np.inf);positive=model['kernel']>0;kernel[positive]=np.log(model['kernel'][positive])
    observations=np.stack((quantities,events),-1) if conditional_focal else events[:,:,None]
    choices=np.stack((model['quantities'],model['events']),-1) if conditional_focal else model['events'][:,None]
    for week in range(T):
        following=np.full_like(alpha,-np.inf);labels,ids=np.unique(observations[:,week],axis=0,return_inverse=True)
        for index,label in enumerate(labels):
            rows=np.flatnonzero(ids==index);matched=np.flatnonzero((choices==label).all(-1))
            for action in matched:
                flow=alpha[rows,:,None]+model['logs'][prices[rows,week],:,action][:,:,None]+kernel[prices[rows,week],:,action,:]
                following[rows]=np.logaddexp(following[rows],np.logaddexp.reduce(flow,axis=1))
        z=np.logaddexp.reduce(following,axis=-1)
        if not np.isfinite(z).all():raise RuntimeError('Clock model removes observed history support; no floor.')
        increments[:,week]=z;alpha=following-z[:,None]
    return increments


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['dry','pilot'],required=True);args=ap.parse_args();start=time.perf_counter()
    out=OUT/('clock_'+args.stage);out.mkdir(parents=True,exist_ok=True);rows=[];errors=[];policy_errors=[]
    sources=sorted((OUT/'pilot').glob('world_*.json'))
    if args.stage=='dry':sources=sources[:1]
    elif json.loads((OUT/'clock_dry/summary.json').read_text())['status']!='COMPLETE':raise RuntimeError('Pass the CPU clock dry run first.')
    for path in sources:
        old=json.loads(path.read_text());spec=old['scenario'];spec['items']=tuple(Item(**it) for it in spec['items']);base=Scenario(**spec)
        q=np.array(old['quantities']);prices=np.array(old['price_regimes']);full=np.array(old['exact_loglikelihood']);paths=len(q)
        if args.stage=='dry':q=q[:4];prices=prices[:4];full=full[:4];paths=4
        all_curves=[];states=[]
        for K in KGRID:
            parts=[]
            for focal in range(3):
                model=clock_model(base,old['menus'],focal,float(K));event=(q[:,:,[j for j in range(3) if j!=focal]]>0).any(-1).astype(int)
                parts.append(score(model,q[:,:,focal],event,prices)-score(model,q[:,:,focal],event,prices,False));states.append(model['states'])
                if K==0:policy_errors.append(model['K0_policy_error'])
            all_curves.append(sum(parts))
        curves=np.stack(all_curves,-1);totals=curves.sum(1);identity=float(abs(totals[:,0]-full[:,0]).max());errors.append(identity)
        if identity>1e-6:raise RuntimeError('Clock conditional history fails K0 independence identity.')
        exact={k:np.array(v)[:paths] for k,v in old['exact'].items()};raw=row_summary(totals,old['K']);row=dict(index=old['index'],K=old['K'],exact=exact,raw=raw)
        rng=np.random.default_rng(8100631+old['index']);bootstrap_count=39 if args.stage=='dry' else 199
        for length in (13,26):
            blocks=curves.reshape(paths,156//length,length,len(KGRID)).sum(2);estimates=[]
            for _ in range(bootstrap_count):
                ids=rng.integers(blocks.shape[1],size=blocks.shape[1]);estimates.append(row_summary(blocks[:,ids].sum(1),old['K'])['mean'])
            low,high=np.quantile(np.array(estimates),[.05,.95],axis=0);row[f'block_{length}']=dict(mean=raw['mean'],low=np.maximum(0,2*raw['mean']-high),high=np.minimum(4,2*raw['mean']-low))
        rows.append(row);(out/path.name).write_text(json.dumps(clean(dict(**row,conditional_loglikelihood=totals,clock_states=states,K0_identity_error=identity)),indent=2))
        print(json.dumps(dict(worlds_done=len(rows),seconds=time.perf_counter()-start)),flush=True)
    scores={key:metrics(rows,key) for key in ('exact','raw','block_13','block_26')}
    for key in ('raw','block_13','block_26'):
        scores[key]['fractional_added_MSE']=(scores[key]['mse']-scores['exact']['mse'])/scores['exact']['mse']
        scores[key]['gate_passed']=scores[key]['fractional_added_MSE']<=.1 and scores[key]['coverage90']>=.85
    result=dict(status='COMPLETE',scope='Same saved three-product worlds; clock surrogate solved exactly; known consumption/nuisance parameters; not real inference',metrics=scores,K0_history_error=max(errors),K0_policy_error=max(policy_errors),seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
                closure='Uniform rest-stock configurations conditional on clock; reset probabilities from exact single-product continuation policies with currentK waived; early rest events allowed; reset draws integrated out')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
