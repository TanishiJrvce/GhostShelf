"""One CPU exact-decoder store through frozen menus, adapter and joint inference."""
from datetime import date,timedelta
import argparse,json,time
from pathlib import Path
import numpy as np
from phase4_exact import Item,Scenario
from phase4_complete_reference import solve_reference
from phase5_grid_inference import posterior,check
from phase5_history_adapter import buyer_history
from phase5_decoder_interface import attach_frozen_menus,decoder_from_config


def peak_memory_mb():
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    values=Counters();values.cb=ctypes.sizeof(values)
    get=ctypes.windll.kernel32.GetCurrentProcess;get.restype=wintypes.HANDLE
    read=ctypes.windll.psapi.GetProcessMemoryInfo;read.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not read(get(),ctypes.byref(values),values.cb):raise OSError('Could not measure CPU process memory.')
    return values.PeakWorkingSetSize/1024**2


def histories(model,policy,count,weeks,seed):
    rng=np.random.default_rng(seed);state=rng.integers(len(model['inventory']),size=count);price=np.zeros(count,dtype=int)
    orders=[];prices=[]
    for _ in range(weeks):
        cdf=policy[price,state].cumsum(-1);cdf[:,-1]=1.
        action=(rng.random(count)[:,None]>cdf).sum(-1)
        orders.append(model['quantities'][action]);prices.append(price.copy())
        state=model['next_indices'][state,action]
        price=(rng.random(count)[:,None]>model['price_transition'][price].cumsum(-1)).sum(-1).clip(max=2)
    return np.stack(orders,1),np.stack(prices,1),None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--weeks',type=int,default=156);args=ap.parse_args()
    start=time.perf_counter();posterior_check=check();origin=date(2025,1,6)
    scenario=Scenario((Item(2,.5,(1.,.9,1.1),line_cost=.1,holding_rate=.1),Item(2,.5,(1.,.9,1.1),line_cost=.1,holding_rate=.1)),1.5,.1,beta=.98,price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)))
    menus=[[dict(model='incremental',base_price=p,breaks=[.5,1.5],discounts=[.05*p,.1*p]) for p in scenario.items[0].prices],
           [dict(model='pack',packs=[dict(quantity=.5,cost=.51*p),dict(quantity=1.,cost=p),dict(quantity=2.,cost=1.7*p)]) for p in scenario.items[1].prices]]
    reference=solve_reference(scenario,menus);q,prices,_=histories(reference,reference['policy'],1,args.weeks,5700631)
    rows=[]
    for t,quantities in enumerate(q[0]):
        for j,value in enumerate(quantities):
            if value>0:rows.append(dict(market='simulation',buyer='store1',product=f'p{j+1}',quantity_unit='physical_units',line_id=f'{t}_{j}',date=(origin+timedelta(days=t*7)).isoformat(),order_id=f'trip_{t}',quantity=float(value),posted_price=scenario.items[j].prices[prices[0,t]],posted_price_provenance='SIMULATED_POSTED_PRICE'))
    history=buyer_history(rows,origin.isoformat(),(origin+timedelta(days=args.weeks*7-1)).isoformat(),[('p1','physical_units'),('p2','physical_units')])
    if not np.array_equal(history['recorded_purchase_quantities'],q[0]):raise RuntimeError('Adapter changed physical purchases or observation window.')
    lookup={}
    for t in range(args.weeks):
        for day in (origin+timedelta(days=t*7),origin+timedelta(days=t*7+6)):
            for j in (0,1):lookup[('simulation',f'p{j+1}',day.strftime('%Y-%m'))]=dict(price_regimes=menus[j],source='SYNTHETIC_FIXTURE_USING_FROZEN_PHASE2_MENU_SCHEMA')
    history=attach_frozen_menus(history,lookup);history['price_regimes']=prices[0].tolist()
    # Freeze semantics are preserved: no truncation of the two breaks or three listings.
    assert all(v in history['frozen_menus'].values() for v in lookup.values())
    config=dict(backend='exact');decoder=decoder_from_config(config,scenario)
    candidates=[(c1,c2,K) for c1 in (.5,1.) for c2 in (.5,1.) for K in np.arange(0,4.01,.5)]
    scores=np.array([decoder.log_likelihood(history,dict(K=float(K),consumption=[c1,c2])) for c1,c2,K in candidates])[None]
    estimate=posterior(scores,candidates,np.array([.5,.5,1.5]))
    if not np.isfinite(scores[0,candidates.index((.5,.5,1.5))]):raise RuntimeError('True parameters have zero history likelihood.')
    result=dict(status='PIPELINE_COMPLETE',scope='One simulated store; stationary three-regime prices; both consumption rates and sharedK unknown; other costs known; conditional discrete inference, not amortised encoder or population V2',
                weeks=args.weeks,seed=5700631,truth=dict(consumption1=.5,consumption2=.5,K=1.5),posterior_mean=estimate['mean'][0].tolist(),
                interval90_low=estimate['low'][0].tolist(),interval90_high=estimate['high'][0].tolist(),truth_covered=estimate['coverage'][0].tolist(),
                parameter_order=['consumption1','consumption2','K'],candidate_count=len(candidates),decoder_config=config,
                input_rows=len(rows),accounted_rows=history['accounted_rows'],full_menu_records=len(history['frozen_menus']),
                menu_hash=history['menu_sha256'],hidden_initial_stock='Integrated under uniform stock prior',
                seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),posterior_dimension_check=posterior_check,
                real_phase2_menu_join_tested=False,real_data_fitted=False,neural_decoder_used=False)
    out=Path(__file__).resolve().parents[1]/'results/p5/thin_slice';out.mkdir(parents=True,exist_ok=True)
    (out/f'report_{args.weeks}.json').write_text(json.dumps(result,indent=2))
    (out/f'history_{args.weeks}.json').write_text(json.dumps(history,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
