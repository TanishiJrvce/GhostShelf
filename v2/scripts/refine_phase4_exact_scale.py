"""CPU K-grid resolution check on the first predeclared world of each size.

Same histories, all consumption candidates, uniform stock prior. No neural
weights or results. Uniform discrete K prior refined0.5->0.1; endpoint atomic
weights change, so this is resolution sensitivity, not a new recovery pass.
"""
import argparse,json,time
import numpy as np
import torch
import phase4_runtime as rt
from derive_phase4_acceptance import physical_world,outcomes,clean
from phase4_stream_pool import paths_for
from build_phase4_full_history_cache import cache_path
from phase4_history_data import independent_world
from phase4_complete_world import prepare_complete
from phase4_batched_history_targets import batched_control
from phase4_observed_history import compile_observations,score_observations
from run_phase4_sigma_test import peak_memory_mb
OUT=rt.OUT/'acceptance_derivation'

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--step',type=float,default=.1);args=ap.parse_args();prefix='' if args.step==.1 else str(args.step).replace('.','p')+'_'
    torch.set_num_threads(1);start=time.perf_counter();rows=[]
    for j in (2,3):
        path,_=cache_path(paths_for(j)[0]);g=torch.load(path,weights_only=True,map_location='cpu');true=g['coordinates'][0].index(g['truth'][0])*g['grid'][1]+g['coordinates'][1].index(g['truth'][1]);source=g['records'][true]['plan']
        alive=source['alive'];initial=alive.long().argmax(-1);queries=source['lookup'].gather(2,initial[:,:,None]).squeeze(-1).long()-1
        if bool((queries<0).any()):raise RuntimeError('True history has no valid stock path.')
        q=source['query_quantities'][queries].numpy();prices=source['query_price'][queries].numpy()
        costs=np.arange(0,4.0001,args.step);values=[];likelihoods=[];functions=[]
        base=independent_world(g['seed']+j,j);posted=torch.tensor([[list(it.prices) for it in base.items]],dtype=torch.float64)
        for ci,usage in enumerate(g['coordinates'][0]):
            plan=None
            for k in costs:
                world={key:v.clone() for key,v in g['records'][ci*g['grid'][1]]['world'].items()};world['shared']=torch.tensor([k],dtype=torch.float64)
                flat={key:v.clone() for key,v in world.items()};flat['cash']=posted[:,:,:,None]*flat['quantities'].double()[:,:,None]
                models=[prepare_complete(physical_world(v)) for v in (world,flat)];targets,_=batched_control(models)
                m=models[0];w=m['world'];columns=torch.nonzero(m['valid'].any((0,1)),as_tuple=False)[:,0];actions=m['actions'][columns]
                quantity=torch.stack([w['quantities'][0,z,actions[:,z]] for z in range(j)],-1)
                record=dict(world=w,inventory=m['inventory'],physical_quantities=quantity,next_indices=m['next'][:,columns],transition=w['transition'][0].double(),teacher=targets[0][0][:,:,columns],teacher_logs=targets[0][1][:,:,columns])
                if plan is None:plan,_=compile_observations(record,q,prices)
                ids=(plan['query_stock'][:,None]==m['inventory'][None]).all(-1).long().argmax(-1)
                match=(quantity[None]==plan['query_quantities'][:,None]).all(-1)
                logs=torch.logsumexp(record['teacher_logs'][plan['query_price'],ids].masked_fill(~match,-torch.inf),-1)
                likelihoods.append(score_observations(logs,plan)[0].numpy());values.append((usage,float(k)))
                f=[outcomes(model,p[0]) for model,p in zip(models,targets)];functions.append(np.r_[f[0],f[1]-f[0]])
            rt.dump(OUT/'fine_progress.json',dict(products=j,consumption_candidates_done=ci+1,seconds=time.perf_counter()-start))
        loglik=np.array(likelihoods).T;weights=np.exp(loglik-loglik.max(-1,keepdims=True));weights/=weights.sum(-1,keepdims=True);v=np.array(values);f=np.array(functions)
        mean=weights@v;sd=np.sqrt((weights[:,:,None]*(v[None]-mean[:,None])**2).sum(1));
        for h in range(len(weights)):
            for dimension in range(2):
                if len(np.unique(v[weights[h]>0,dimension]))==1:sd[h,dimension]=0.
        ef=weights@f;sf=np.sqrt((weights[:,:,None]*(f[None]-ef[:,None])**2).sum(1))
        row=dict(products=j,seed=g['seed'],K_step=args.step,candidates=len(values),rms_parameter_SD=np.sqrt((sd**2).mean(0)).tolist(),parameter_SD=sd.tolist(),rms_economic_SD=np.sqrt((sf**2).mean(0)).tolist(),economic_SD=sf.tolist())
        rows.append(row);rt.dump(OUT/f'fine_{prefix}{j}.json',clean(row));print(json.dumps(row['rms_parameter_SD']),flush=True)
    rt.dump(OUT/f'fine_{prefix}manifest.json',dict(status='COMPLETE',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),CPU_only=True,worlds=2,scope='K-grid sensitivity only; same coarse consumption grid, other nuisance parameters known.'))

if __name__=='__main__':main()
