"""CPU-only exact-reference uncertainty/sensitivity; never reads neural results.

Prospective seeds are first completed full-cache worlds in source order.
No training modules/files or acceptance code are modified.
"""
import argparse,hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_stream_pool import paths_for
from phase4_history_data import independent_world
from build_phase4_full_history_cache import cache_path
from phase4_complete_world import prepare_complete
from phase4_batched_history_targets import batched_control
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'acceptance_derivation'

def posterior(group):
    e=torch.stack([r['exact'][156][0] for r in group['records']],-1).numpy()
    w=np.exp(e-e.max(-1,keepdims=True));w/=w.sum(-1,keepdims=True)
    values=np.array([(c,k) for c in group['coordinates'][0] for k in group['coordinates'][1]])
    mean=w@values;var=(w[:,:,None]*(values[None]-mean[:,None,:])**2).sum(1)
    for h in range(len(w)):
        for d in range(values.shape[1]):
            if len(np.unique(values[w[h]>0,d]))==1:var[h,d]=0.
    return w,values,mean,np.sqrt(np.maximum(var,0))

def outcomes(model,policy,weeks=156):
    # Same finite expectation mechanism as calibration finite_outcomes, but
    # the requested uniform starting-stock prior and full156, no burn-in.
    w=model['world'];j=w['money'].shape[1];s=model['s'];q=torch.stack([w['quantities'][0,i,model['actions'][:,i]] for i in range(j)],-1).numpy()
    inventory=model['inventory'].numpy();usage=w['context'][0,:,4].double().numpy()
    after=np.maximum(inventory[:,None]+q[None]-usage,0);short=np.maximum(usage-inventory[:,None]-q[None],0)
    rewards=np.stack((np.broadcast_to(q.sum(-1),(s,len(q))),np.broadcast_to((q>0).any(-1),(s,len(q))),after.sum(-1),short.sum(-1)),-1)
    p=policy.numpy();indices=model['next'].numpy();trans=w['transition'][0].double().numpy();trans/=trans.sum(-1,keepdims=True)
    occupancy=np.zeros((3,s));occupancy[0]=1/s;total=np.zeros(4)
    for _ in range(weeks):
        flow=occupancy[:,:,None]*p;total+=(flow[:,:,:,None]*rewards[None]).sum((0,1,2))
        local=np.stack([np.bincount(indices.ravel(),weights=f.ravel(),minlength=s) for f in flow]);occupancy=trans.T@local
    if abs(occupancy.sum()-1)>1e-8:raise RuntimeError('Finite outcome lost mass.')
    result=total/weeks;result[1]*=52
    return result

def physical_world(world):
    # Exactly sum pack identities with identical physical transitions. This
    # free-energy cash term is for solving probabilities, NOT reported spend.
    sigma=world['sigma'][0].double();parts=[]
    for j in range(world['money'].shape[1]):
        q=world['quantities'][0,j];valid=world['action_valid_by_regime'][0,j]
        support=torch.unique(q[valid.any(0)],sorted=True);cost=[];ok=[]
        for value in support:
            mask=valid&(q[None]==value);possible=mask.any(-1)
            logs=(-world['cash'][0,j]/sigma).masked_fill(~mask,-torch.inf)
            energy=-sigma*torch.logsumexp(logs,-1)
            cost.append(torch.where(possible,energy,torch.zeros_like(energy)));ok.append(possible)
        parts.append((support,torch.stack(cost,-1),torch.stack(ok,-1)))
    count=max(len(v[0]) for v in parts);J=len(parts);result={k:v.clone() for k,v in world.items()}
    result['quantities']=torch.zeros((1,J,count),dtype=world['quantities'].dtype)
    result['cash']=torch.zeros((1,J,3,count),dtype=torch.float64)
    result['action_valid_by_regime']=torch.zeros((1,J,3,count),dtype=torch.bool)
    for j,(q,c,v) in enumerate(parts):
        result['quantities'][0,j,:len(q)]=q;result['cash'][0,j,:,:len(q)]=c;result['action_valid_by_regime'][0,j,:,:len(q)]=v
    result['action_valid']=result['action_valid_by_regime'].any(2)
    result['pack_counts']=torch.zeros((1,J,count,2))
    return result

@torch.no_grad()
def one(source,economics):
    path,_=cache_path(source);g=torch.load(path,weights_only=True,map_location='cpu');w,values,mean,sd=posterior(g)
    row=dict(seed=g['seed'],products=g['products'],histories=g['histories'],coordinates=g['coordinates'],truth=g['truth'],
        exact_posterior_mean=mean.tolist(),exact_posterior_sd=sd.tolist(),mean_posterior_sd=sd.mean(0).tolist(),rms_posterior_sd=np.sqrt((sd**2).mean(0)).tolist())
    if not economics:return row
    maps=[]
    base=independent_world(g['seed']+g['products'],g['products'])
    for r in g['records']:
        world=r['world'];flat={k:v.clone() for k,v in world.items()}
        posted=torch.tensor([[list(item.prices) for item in base.items]],dtype=torch.float64)
        flat['cash']=posted[:,:,:,None]*world['quantities'].double()[:,:,None,:]
        models=[prepare_complete(physical_world(v)) for v in (world,flat)]
        policies,_=batched_control(models)
        out=[outcomes(m,p[0]) for m,p in zip(models,policies)]
        maps.append(np.r_[out[0],out[1]-out[0]])
    f=np.array(maps);ef=w@f;vf=(w[:,:,None]*(f[None]-ef[:,None,:])**2).sum(1);sf=np.sqrt(vf)
    shape=(*g['grid'],f.shape[-1]);array=f.reshape(shape)
    gradients=[np.gradient(array,np.asarray(g['coordinates'][axis]),axis=axis,edge_order=1).reshape(f.shape) for axis in (0,1)]
    jac=np.stack([w@v for v in gradients],-1) # histories,outcomes,parameters
    scales=np.divide(sf[:,:,None],abs(jac),out=np.full_like(jac,np.nan),where=abs(jac)>1e-12)
    row.update(outcome_names=['units_week','trips_year','inventory_units','shortage_week','flat_minus_menu_units_week','flat_minus_menu_trips_year','flat_minus_menu_inventory','flat_minus_menu_shortage'],
        exact_outcome_candidate_map=f.tolist(),exact_outcome_posterior_sd=sf.tolist(),posterior_mean_sensitivity=jac.tolist(),
        parameter_shift_for_one_economic_SD=scales.tolist(),
        economic_SD_normalized_shift_per_parameter_unit=np.divide(abs(jac),sf[:,:,None],out=np.full_like(jac,np.nan),where=sf[:,:,None]>1e-12).tolist())
    return row

def clean(obj):
    if isinstance(obj,float) and not np.isfinite(obj):return None
    if isinstance(obj,list):return [clean(v) for v in obj]
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
    return obj

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worlds',type=int,default=8);ap.add_argument('--economics',action='store_true');ap.add_argument('--dry',action='store_true');a=ap.parse_args()
    torch.set_num_threads(1);start=time.perf_counter();rows=[]
    for i in range(a.worlds):
        for j in (2,3):
            tick=time.perf_counter();r=one(paths_for(j)[i],a.economics);r['seconds']=time.perf_counter()-tick;rows.append(r)
            rt.dump(OUT/f'{"dry" if a.dry else "exact"}_{j}_{i}.json',clean(r));print(json.dumps(dict(products=j,index=i,seconds=r['seconds'])),flush=True)
    rt.dump(OUT/('dry_manifest.json' if a.dry else 'exact_manifest.json'),dict(status='COMPLETE',worlds=len(rows),CPU_only=True,neural_results_read=False,
        economics=a.economics,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),exact_pack_marginalization=True,centered_variances=True,original_posted_price_anchor=True,script_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()))

if __name__=='__main__':main()
