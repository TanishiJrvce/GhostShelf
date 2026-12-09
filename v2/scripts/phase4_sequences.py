"""Held-out sequence validation with common random numbers and a burn-in.

Gates concern the distribution of purchases, joint ordering and gaps. They were
defined before sequence evaluation; no reference policies train the decoder.
"""
import json,time
import numpy as np
import torch
import phase4_runtime as runtime
from phase4_exact import solve,Scenario,Item
from phase4_scenarios import pad_single
from phase4_single import SingleValue,tensors,surrogate_policy
from phase4_worlds import scenarios,world
from phase4_basket import TripPolicy
from phase4_joint import prepare,refine,as_numpy_policy

GATE=dict(mean_pattern_tv=.05,p95_pattern_tv=.15,mean_gap_tv=.05,p95_gap_tv=.15,
    mean_quantity_tv=.05,p95_quantity_tv=.15,mean_absolute_trip_frequency_error=.03,
    paths=512,weeks=156,burnin=52,
    meaning='Equal-setting sequence distribution comparisons; quantity and gap errors averaged within basket, joint two-week purchase patterns retained.')


def histories(solution,policy,uniforms):
    paths,weeks,_=uniforms.shape;state=np.zeros(paths,dtype=int);price=np.zeros(paths,dtype=int)
    cdf=np.cumsum(policy,axis=-1);cdf[:,:,-1]=1.;transition=np.cumsum(solution['price_transition'],axis=-1)
    orders=[]
    for week in range(weeks):
        rows=cdf[price,state];actions=(rows<uniforms[:,week,0,None]).sum(-1)
        q=solution['quantities'][actions];orders.append(q)
        state=solution['next_indices'][state,actions]
        price=(transition[price]<uniforms[:,week,1,None]).sum(-1)
    return np.stack(orders,axis=1)[:,GATE['burnin']:,:]


def tv_hist(a,b,bins):
    ha=np.bincount(a.ravel().astype(int),minlength=bins).astype(float);hb=np.bincount(b.ravel().astype(int),minlength=bins).astype(float)
    if ha.sum()==0 and hb.sum()==0:return 0.
    if min(ha.sum(),hb.sum())==0:return 1.
    return float(np.abs(ha/ha.sum()-hb/hb.sum()).sum()/2)


def gaps(events):
    values=[]
    for row in events:
        positions=np.flatnonzero(row)
        if len(positions)>1:values.extend(np.minimum(np.diff(positions),13))
    return np.array(values,dtype=int)


def comparison(exact,policy,seed):
    rng=np.random.default_rng(seed);u=rng.random((GATE['paths'],GATE['weeks'],2))
    a=histories(exact,exact['policy'],u);b=histories(exact,policy,u);j=a.shape[-1]
    maska=((a>0)*(2**np.arange(j))[None,None,:]).sum(-1);maskb=((b>0)*(2**np.arange(j))[None,None,:]).sum(-1)
    patterns=tv_hist(maska[:,:-1]*(2**j)+maska[:,1:],maskb[:,:-1]*(2**j)+maskb[:,1:],4**j)
    gaps_tv=np.mean([tv_hist(gaps(a[:,:,item]>0),gaps(b[:,:,item]>0),14) for item in range(j)])
    quantities=np.mean([tv_hist(np.rint(a[:,:,item]*2),np.rint(b[:,:,item]*2),int(exact['scenario'].items[item].capacity*2)+1) for item in range(j)])
    return dict(pattern_tv=float(patterns),gap_tv=float(gaps_tv),quantity_tv=float(quantities),
        absolute_trip_frequency_error=float(abs((a>0).any(-1).mean()-(b>0).any(-1).mean())))


def summarize(records):
    score={}
    for key in ('pattern_tv','gap_tv','quantity_tv'):
        v=[r[key] for r in records];score['mean_'+key]=float(np.mean(v));score['p95_'+key]=float(np.quantile(v,.95))
    score['mean_absolute_trip_frequency_error']=float(np.mean([r['absolute_trip_frequency_error'] for r in records]))
    score['passed']=all(score[k]<=GATE[k] for k in score if k!='passed')
    return score


def validate():
    torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    saved=torch.load(runtime.OUT/'single_decoder.pt',weights_only=True,map_location=device)
    single=SingleValue(saved['width']).to(device);single.load_state_dict(saved['state_dict'])
    settings=json.loads((runtime.DATA/'single_final_test_v3_scenarios.json').read_text())[:64]
    singles=[]
    # Reconstruct the held-out settings already used in probability V1. These
    # are sequence tests, not a second parameter selection or training set.
    for index,s in enumerate(settings):
        s['items']=tuple(Item(**{**i,'prices':tuple(i['prices']),'packs':tuple(map(tuple,i['packs']))}) for i in s['items'])
        exact=solve(Scenario(**s));batch=tensors(pad_single([exact]),device)
        with torch.no_grad():p,_,_=surrogate_policy(single,batch,saved['refinement_steps'])
        record=comparison(exact,p[0].cpu().numpy(),5031+index);record.update(setting=index,schedule=exact['scenario'].items[0].schedule);singles.append(record)
    bs=torch.load(runtime.OUT/'basket_decoder.pt',weights_only=True,map_location=device)
    actor=TripPolicy(bs['width'],bs['plans']).to(device);actor.load_state_dict(bs['state_dict'])
    baskets=[]
    basket_v1=json.loads((runtime.OUT/'basket_v1.json').read_text())
    for j,seed in zip((2,3),basket_v1.get('test_seeds',[28231,29231])):
        for index,s in enumerate(scenarios(32,j,seed,small=True)):
            exact=solve(s);m=prepare(world([s],device,baseline='surrogate'))
            with torch.no_grad():p,_=refine(actor,m,bs['refinement_steps'])
            p,_=as_numpy_policy(m,p,s);record=comparison(exact,p,6031+j*100+index)
            record.update(products=j,setting=index);baskets.append(record)
    # An identity test catches sampling/index errors; a deliberately wrong
    # always-skip policy must be detected as a purchase-sequence failure.
    fixture=solve(scenarios(1,2,5551,small=True)[0]);identity=comparison(fixture,fixture['policy'],1)
    wrong=np.zeros_like(fixture['policy']);wrong[:,:,0]=1.;negative=comparison(fixture,wrong,1)
    if max(identity.values())>1e-12 or negative['pattern_tv']<.1:raise RuntimeError('Sequence comparison controls failed.')
    result=dict(gate=GATE,single=summarize(singles),basket=summarize(baskets),
        basket_by_products={str(j):summarize([r for r in baskets if r['products']==j]) for j in (2,3)},
        single_records=singles,basket_records=baskets,identity_control=identity,negative_control=negative,
        real_purchase_rows_used=0)
    result['status']='PASS' if result['single']['passed'] and all(g['passed'] for g in result['basket_by_products'].values()) else 'FAILED'
    runtime.dump(runtime.OUT/'sequence_v1.json',result)
    if result['status']!='PASS':raise RuntimeError('Held-out purchase sequences failed V1; do not freeze.')
    return result
