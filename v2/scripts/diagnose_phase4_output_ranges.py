"""Read-only activation/range diagnostics on all fixed accepted training states."""
import json
import numpy as np
import torch
import phase4_runtime as rt
from phase4_distillation_mechanics import OUT,load,world_data
from phase4_distillation_evaluation import specification
from phase4_conditioned_runout import single_conditions
from phase4_menu_economics import local_economics
from phase4_single import normalize_context


def distribution(values):
    a=np.concatenate([x.reshape(-1) for x in values])
    return dict(count=int(len(a)),mean=float(a.mean()),minimum=float(a.min()),
        p01=float(np.quantile(a,.01)),p05=float(np.quantile(a,.05)),median=float(np.median(a)),
        p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),maximum=float(a.max()))


@torch.no_grad()
def run(step):
    actor,_=load(step);arrays={};context=dict(item=0,head_calls=0);handles=[]
    def record(name,value):arrays.setdefault(name,[]).append(value.detach().cpu().numpy().copy())
    for index in (1,3):
        def pre(module,args,index=index):record(f'phi_tanh{index}_pre',args[0][:,context['item']])
        def post(module,args,value,index=index):record(f'phi_tanh{index}_output',value[:,context['item']])
        handles += [actor.phi[index].register_forward_pre_hook(pre),actor.phi[index].register_forward_hook(post)]
    def phi_final(module,args,value):record('phi_final_linear_before_gate',value[:,context['item']])
    handles.append(actor.phi[4].register_forward_hook(phi_final))
    def head_pre(module,args):
        if context['head_calls']==0:record('G_tanh_pre_at_m',args[0])
    def head_post(module,args,value):
        if context['head_calls']==0:record('G_tanh_output_at_m',value)
    def head_final(module,args,value):
        if context['head_calls']==0:record('G_final_linear_at_m',value)
        context['head_calls']+=1
    handles += [actor.head[1].register_forward_pre_hook(head_pre),actor.head[1].register_forward_hook(head_post),actor.head[2].register_forward_hook(head_final)]
    phi_L1=float(actor.phi[4].weight.abs().sum());G_L1=float(actor.head[2].weight.abs().sum())
    bounds=[];phi_targets=[];G_targets=[];seen=0
    try:
        for seed in specification()['training']:
            data=world_data(seed)
            for row in data['rows']:
                if not row['accepted']:continue
                w=data['worlds'][row['candidate']];single_conditions(w);target=row['target']
                stock=torch.as_tensor(target['stock'],dtype=torch.float32)[None];price=torch.tensor([row['price']])
                local=local_economics(w,stock,price);features=actor.features(w,stock,price,local)
                normalized=normalize_context(w['context'].reshape(-1,32)).reshape(1,3,32)
                k=w['shared'].double()/w['sigma'].double();gate=k/(1+k);factor=float(gate[0])
                minima=torch.as_tensor(target['minimums'],dtype=torch.float64)
                context['head_calls']=0
                rawG=actor.coupling(features,minima[None],gate)
                record('G_coupling_after_anchor_and_gate',rawG)
                for item in range(3):
                    context['item']=item
                    values=torch.as_tensor(target[f'phi_values{item}'],dtype=torch.float64)
                    cover=torch.zeros((1,3,len(values)),dtype=torch.float64);cover[0,item]=values[:,1]
                    raw=actor.phi_selected(features,normalized,cover,values[:,0][None],gate)[0,item]
                    record('phi_raw_after_gate',raw)
                    phi_targets.append(np.asarray(target[f'phi{item}']))
                p=np.concatenate([np.asarray(target[f'phi{i}']) for i in range(3)])
                g=np.asarray(target['G']);G_targets.append(g)
                phi_bound=2*factor*phi_L1
                # Same canonical gauge as supervised loss, including phi
                # mean shifts absorbed into G before G(max minimum)=0.
                G_bound=2*factor*(G_L1+3*phi_L1)
                bounds.append(dict(seed=seed,candidate=row['candidate'],state=row['state'],price=row['price'],
                    gate=factor,phi_current_weight_envelope=phi_bound,G_current_weight_envelope=G_bound,
                    phi_targets=len(p),G_targets=len(g),
                    phi_outside_current_weight_envelope=int((abs(p)>phi_bound+1e-12).sum()),
                    G_outside_current_weight_envelope=int((abs(g)>G_bound+1e-12).sum())))
                seen+=1
    finally:
        for h in handles:h.remove()
    summaries={name:distribution(values) for name,values in arrays.items()}
    for name in ('phi_tanh1_output','phi_tanh3_output','G_tanh_output_at_m'):
        values=np.concatenate([v.reshape(-1) for v in arrays[name]])
        summaries[name].update(exact_numeric_bound_fraction=float(np.mean(abs(values)>=1)),
            abs_ge_099_fraction=float(np.mean(abs(values)>=.99)),
            diagnostic_near_bound_definition='|tanh(z)|>=0.99; descriptive threshold, not an acceptance rule')
    result=dict(status='COMPLETE',step=step,accepted_training_states=seen,activation_distributions=summaries,
        phi_target_distribution=distribution(phi_targets),G_target_distribution=distribution(G_targets),
        phi_target_outside_current_weight_envelope_fraction=sum(r['phi_outside_current_weight_envelope'] for r in bounds)/sum(r['phi_targets'] for r in bounds),
        G_target_outside_current_weight_envelope_fraction=sum(r['G_outside_current_weight_envelope'] for r in bounds)/sum(r['G_targets'] for r in bounds),
        phi_final_output_hard_bound=None,G_final_output_hard_bound=None,
        target_outside_architecture_range_fraction=0.,
        formulas=dict(phi='gate * Linear(Tanh(Linear(Tanh(Linear(x)+phi_condition(exact_inputs))))) ; no output activation or clamp',
            G='gate * (Linear(Tanh(Linear(features,cover_features(m)))) - the same head at m=0); no output activation or clamp',
            gate='(K/sigma)/(1+K/sigma)',
            sigma_units='Outputs are additive energy potentials in sigma units; no additional money or1/(1-beta) multiplier',
            canonical_phi_envelope='|phi-centred| <=2*gate*||last_phi_weight||_1',
            canonical_G_envelope='|Gcanonical| <=2*gate*(||last_G_weight||_1+3*||last_phi_weight||_1)',
            envelope_caveat='Conservative current-fixed-weight envelope; weights can learn, so this is NOT a permanent architectural bound. No finite target is outside the architecture-wide unbounded linear output range; K0 targets are exactly zero.'),
        last_phi_weight_L1=phi_L1,last_G_weight_L1=G_L1,per_state_envelopes=bounds,
        aggregation='All queried target categories/hidden units, not loss-weighted. Only the relevant product output is counted; dummy product-cover queries are excluded.',
        production_changed=False)
    rt.dump(OUT/f'output_ranges_{step:06d}.json',result)
    print(json.dumps(dict(step=step,phi_last_weight_L1=phi_L1,G_last_weight_L1=G_L1,
        phi_outside_current_envelope=result['phi_target_outside_current_weight_envelope_fraction'],
        G_outside_current_envelope=result['G_target_outside_current_weight_envelope_fraction'],
        tanh={n:summaries[n] for n in ('phi_tanh1_output','phi_tanh3_output','G_tanh_output_at_m')})),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    for step in (0,100):run(step)
