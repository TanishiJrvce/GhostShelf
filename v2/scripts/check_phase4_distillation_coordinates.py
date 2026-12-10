"""Inject oracle potentials into the trainer's actual decoding/loss methods."""
import json
import numpy as np
import torch
import phase4_runtime as rt
from phase4_distillation_mechanics import OUT,sample,row_data,geom,InjectedPolicy,load
from phase4_projection_distillation_loss import loss
from phase4_history_batches import log_probabilities


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    spec=sample();network,_=load(0);oracle=InjectedPolicy(network.width)
    oracle.load_state_dict(network.state_dict(),strict=True);rows=[]
    with torch.no_grad():
        for index in spec['coordinate_subset_indices']:
            meta=spec['states'][index];world,target=row_data(meta);geometry=geom(meta)
            oracle.install(target)
            stock=torch.as_tensor(target['stock'],dtype=torch.float32)[None];price=torch.tensor([meta['price']])
            # This is the same policy-batch wrapper used by policy_loss_logged,
            # then the inherited production distribution/log_prob methods.
            batch=dict(world=world,stock=stock,price=price,actions=geometry['valid_actions'])
            logs=log_probabilities(oracle,batch,32)[0]
            free=np.exp(np.asarray(geometry['free_logs']));exact=np.exp(np.asarray(geometry['exact_logs']))
            native=logs.exp().numpy();tv_free=float(abs(native-free).sum()/2)
            value,detail=loss(oracle,world,stock,price,target)
            if tv_free>1e-7 or float(value)>1e-15:
                raise RuntimeError(f'Oracle insertion failed in actual trainer path: TV={tv_free}; loss={float(value)}')
            rows.append(dict(meta,TV_injected_exact=float(abs(native-exact).sum()/2),
                TV_free_exact=float(abs(free-exact).sum()/2),TV_injected_free=tv_free,
                supervised_loss=float(value),**detail,
                raw_mass_error=abs(float(native.sum())-1.),unreachable_internal_queries=oracle.missing_queries,
                max_matched_coordinate_error=oracle.max_matched_coordinate_error,
                K=float(world['shared'][0])))
    result=dict(status='PASS',states=len(rows),mean_TV_injected_exact=float(np.mean([r['TV_injected_exact'] for r in rows])),
        mean_TV_free_exact=float(np.mean([r['TV_free_exact'] for r in rows])),
        max_TV_injected_free=max(r['TV_injected_free'] for r in rows),
        max_supervised_loss=max(r['supervised_loss'] for r in rows),
        max_raw_mass_error=max(r['raw_mass_error'] for r in rows),zero_K_states=sum(r['K']==0 for r in rows),
        code_paths=dict(batch='phase4_history_batches.log_probabilities',
            distribution=oracle.distribution.__func__.__qualname__,log_prob=oracle.log_prob.__func__.__qualname__,
            supervised_loss='phase4_projection_distillation_loss.loss (unmodified)'),
        gauge='phi_j centred over distinct feasible own covers for each minimum; shifts absorbed in G; G(max minimum)=0 on both sides',
        units='Realized sigma-unit energy potentials on both sides; no1/(1-beta)',
        gate='Network applies k/(1+k), k=K/sigma, before loss. Stored oracle targets already realized energies; injected tables are not gated a second time. K0 tables zero.',
        indices='Same physical min(stock_j+quantity_j)/usage_j and same product j; exhaustive feasible-basket coordinate map verified by cached geometry',
        unlabelled_query_policy='Only infeasible witness/own-action or impossible-empty queries may use finite zero placeholder; every feasible basket is checked through the production path.',
        production_changed=False,rows=rows)
    rt.dump(OUT/'coordinate_check.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
