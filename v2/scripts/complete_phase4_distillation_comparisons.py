"""CPU diagnostic comparisons with raw normalization residuals exposed.

For TV only, enumerate/normalize the native feasible basket energies. This
defines a proper probability distribution and leaves production probabilities,
normalizer, checkpoints, history inference and training completely unchanged.
Report raw half-L1 alongside TV and its exact correction bound mass_error/2.
"""
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
import diagnose_phase4_distillation_states as diag
from phase4_conditioned_runout import single_conditions
from phase4_projection_distillation_loss import loss


@torch.no_grad()
def run(step):
    actor,sha=diag.load_actor(step);rows=[];tick=time.perf_counter()
    for split in ('training','heldout'):
        for seed in diag.specification()[split]:
            data=torch.load(diag.EVAL/'worlds'/f'{split}_{seed}.pt',weights_only=True,map_location='cpu')
            geometry=diag.geometry(data,seed,split)
            for w in data['worlds'].values():single_conditions(w)
            for r in data['rows']:
                row={k:r[k] for k in ('seed','candidate','price','tied','state','accepted','reason') if k in r}
                row['split']=split
                if r['accepted']:
                    world=data['worlds'][r['candidate']];target=r['target']
                    stock=torch.as_tensor(target['stock'],dtype=torch.float32)[None];price=torch.tensor([r['price']])
                    g,phi=diag.predictions(actor,world,stock,price,target)
                    delta2=(g-np.asarray(target['G']))**2
                    value,detail=loss(actor,world,stock,price,target)
                    pmse=np.mean([np.mean((p-np.asarray(target[f'phi{i}']))**2) for i,p in enumerate(phi)])
                    if abs(float(value)-.5*(delta2.mean()+pmse))>1e-9:raise RuntimeError('Supervised transform mismatch')
                    geom=geometry[f'{r["candidate"]}:{r["price"]}:{r["state"]}']
                    distribution=actor.distribution(world,stock,price)
                    logs=actor.log_prob(distribution,geom['valid_actions'][None])[0]
                    if not bool(torch.isfinite(logs).all()):raise RuntimeError('Nonfinite native basket log probabilities')
                    raw=logs.exp().numpy();normalized=torch.softmax(logs,0).numpy()
                    mass_error=abs(float(raw.sum())-1.)
                    free,exact=np.exp(np.asarray(geom['free_logs'])),np.exp(np.asarray(geom['exact_logs']))
                    native_half_L1=float(abs(raw-free).sum()/2)
                    proper_TV=float(abs(normalized-free).sum()/2)
                    if abs(proper_TV-native_half_L1)>mass_error/2+1e-12:
                        raise RuntimeError('Diagnostic TV normalization correction exceeds its mathematical bound')
                    reachable=np.asarray(geom['reachable'])
                    row.update(detail,G_reachable_SSE=float(delta2[reachable].sum()),
                        G_unreachable_SSE=float(delta2[~reachable].sum()),reachable_entries=int(reachable.sum()),
                        unreachable_entries=int((~reachable).sum()),
                        G_exact_probability_weighted_MSE=float(delta2@np.asarray(geom['exact_m_probability'])),
                        TV_network_free=proper_TV,TV_network_exact=float(abs(normalized-exact).sum()/2),
                        TV_free_exact=float(abs(free-exact).sum()/2),native_probability_mass_error=mass_error,
                        native_half_L1_network_free=native_half_L1,TV_correction_bound=mass_error/2)
                rows.append(row)
    strata=diag.summarize(rows)
    for split in ('training','heldout'):
        for label,flag in (('tied',True),('untied',False)):
            group=[r for r in rows if r['accepted'] and r['split']==split and r['tied']==flag]
            strata[split][label]['max_native_mass_error']=max(r['native_probability_mass_error'] for r in group)
            strata[split][label]['max_TV_correction_bound']=max(r['TV_correction_bound'] for r in group)
    result=dict(step=step,checkpoint_sha256=sha,strata=strata,rows=rows,seconds=time.perf_counter()-tick,
        CPU_only=True,decoder_changed=False,training_changed=False,
        diagnostic_TV_only_normalization='Normalize enumerated native feasible basket energies; preserve and report native mass residual and raw half-L1. No changes to inference probabilities or the production normalizer.')
    rt.dump(diag.OUT/f'comparison_{step:06d}.json',result)
    print(json.dumps(dict(step=step,strata=strata,seconds=result['seconds'])),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    for step in (50,100):run(step)
