"""CPU-only attribution of native normalization residual; no decoder changes."""
import json
import numpy as np
import torch
from diagnose_phase4_distillation_states import OUT,EVAL,load_actor,geometry,specification
from phase4_conditioned_runout import single_conditions
import phase4_runtime as rt


@torch.no_grad()
def grid_enumeration(actor,d,actions):
    cover=torch.stack([d['cover'][0,i,actions[:,i]] for i in range(3)],-1)
    minimum=cover.min(-1).values
    owner=(cover==minimum[:,None]).long().argmax(-1)
    a=d['cover'].shape[-1]
    events=owner*a+actions[torch.arange(len(actions)),owner]
    energy=sum(d['logw'][0,i,actions[:,i]] for i in range(3))-d['k'][0]*(actions>0).any(-1)
    thresholds=d['cover'].reshape(1,-1)
    for chunk in torch.arange(3*a).split(16):
        selected=torch.flatnonzero((events>=chunk[0])&(events<=chunk[-1])) if hasattr(torch,'flatnonzero') else torch.nonzero((events>=chunk[0])&(events<=chunk[-1])).flatten()
        if not len(selected):continue
        t=thresholds[:,chunk]
        phi=actor.phi_grid(d['features'],d['context'],d['cover'],t,d['gate'])
        g=actor.coupling(d['features'],t,d['gate'])
        within=events[selected]-chunk[0]
        energy[selected]-=g[0,within]
        for i in range(3):energy[selected]-=phi[0,i,within,actions[selected,i]]
    return energy-d['logz'][0]


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    actor,sha=load_actor(50)
    with torch.no_grad():
        for split in ('training','heldout'):
            for seed in specification()[split]:
                data=torch.load(EVAL/'worlds'/f'{split}_{seed}.pt',weights_only=True,map_location='cpu')
                meta=geometry(data,seed,split)
                for r in data['rows']:
                    if not r['accepted']:continue
                    w=data['worlds'][r['candidate']];single_conditions(w)
                    stock=torch.as_tensor(r['target']['stock'],dtype=torch.float32)[None]
                    distribution=actor.distribution(w,stock,torch.tensor([r['price']]))
                    actions=meta[f'{r["candidate"]}:{r["price"]}:{r["state"]}']['valid_actions']
                    native=actor.log_prob(distribution,actions[None])[0]
                    mass_error=abs(float(native.exp().sum())-1.)
                    if mass_error>1e-7:
                        grid=grid_enumeration(actor,distribution,actions)
                        result=dict(step=50,checkpoint_sha256=sha,seed=seed,split=split,
                            candidate=r['candidate'],price=r['price'],stock=stock[0].tolist(),
                            native_mass_error=mass_error,grid_mass_error=abs(float(grid.exp().sum())-1.),
                            max_log_probability_difference=float((grid-native).abs().max()),
                            network_parameter_dtype=str(next(actor.parameters()).dtype),
                            decoder_changed=False,CPU_only=True)
                        empty=(actions==0).all(-1)
                        enum_total=torch.logsumexp(native+distribution['logz'][0]+distribution['k'][0]*(actions>0).any(-1),0)
                        result.update(witness_logtotal_minus_enumeration=float(distribution['logtotal'][0]-enum_total),
                            direct_empty_minus_enumerated_empty=float(distribution['empty'][0]-(native[empty]+distribution['logz'][0])[0]),
                            empty_probability=float(native[empty].exp()[0]))
                        rt.dump(OUT/'normalization_attribution.json',result)
                        print(json.dumps(result),flush=True);return
    raise RuntimeError('Could not reproduce the reported residual')


if __name__=='__main__':main()
