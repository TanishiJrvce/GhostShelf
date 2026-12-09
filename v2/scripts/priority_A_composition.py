"""Positive-K action discrepancies on the canary's reproduced exact histories."""
import json
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort
from phase4_complete_world import prepare_complete
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_runout_product import RunoutProductPolicy
from phase4_basket import take_world
from calibrate_phase4_downstream import histories

@torch.no_grad()
def one(seed):
    torch.set_num_threads(1)
    g=cohort(seed,3,8,'cpu','selection')
    index=g['coordinates'][0].index(g['truth'][0])*len(g['coordinates'][1])+g['coordinates'][1].index(g['truth'][1])
    r=g['records'][index];w=r['world'];m=prepare_complete(w);v,_=control_target(m);p,logs,_=soft_policy_from_table(m,v)
    columns=torch.nonzero(m['valid'].any((0,1)),as_tuple=False)[:,0]
    actions=m['actions'][columns];physical=torch.stack([w['quantities'][0,j,actions[:,j]] for j in range(3)],-1).numpy()
    p=p[:,:,columns].numpy();reference=dict(inventory=m['inventory'].numpy(),quantities=physical,next_indices=m['next'][:,columns].numpy(),price_transition=(w['transition'][0].double()/w['transition'][0].double().sum(-1,keepdim=True)).numpy())
    quantities,prices,_=histories(reference,p,8,156,seed+100000)
    saved=torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt',weights_only=True,map_location='cpu')
    actor=RunoutProductPolicy(saved['width']);actor.load_state_dict(saved['state_dict'])
    pieces=[]
    for ids in torch.arange(len(m['stocks'])).split(32):
        d=actor.distribution(take_world(w,torch.zeros(len(ids),dtype=torch.long)),m['stocks'][ids],m['prices'][ids])
        pieces.append(actor.log_prob(d,actions[None].expand(len(ids),-1,-1)).exp())
    q=torch.cat(pieces).reshape_as(torch.as_tensor(p)).numpy();states=m['s'];a=len(actions)
    usage=np.array([it['usage'] for it in r['scenario']['items']])
    before=m['inventory'].numpy()/usage
    after=(m['inventory'].numpy()[:,None,:]+physical[None,:,:])/usage
    bmin=before.min(-1);amin=after.min(-1)
    bset=np.isclose(before,bmin[:,None],rtol=1e-12,atol=1e-12)
    aset=np.isclose(after,amin[:,:,None],rtol=1e-12,atol=1e-12)
    changed=(aset!=bset[:,None,:]).any(-1)
    unique=(bset.sum(-1)[:,None]==1)&(aset.sum(-1)==1)&changed
    value_changed=~np.isclose(amin,bmin[:,None],rtol=1e-12,atol=1e-12)
    masks=dict(identity_set_changed=changed,unique_identity_switch=unique,minimum_value_changed=value_changed,same_identity_minimum_changed=(~changed)&value_changed)
    tv_class={k:0. for k in masks};exposure={k:0. for k in masks};signed={k:0. for k in masks};TV=0.
    alpha=np.full((8,states),1/states);exact_action=np.zeros(a);neural_action=np.zeros(a);scores=np.zeros(8)
    for week in range(156):
        for row in range(8):
            regime=prices[row,week]
            difference=q[regime]-p[regime];absolute=abs(difference)/2
            TV+=float(alpha[row]@absolute.sum(-1))
            for kind,mask in masks.items():
                tv_class[kind]+=float(alpha[row]@(absolute*mask).sum(-1))
                exposure[kind]+=float(alpha[row]@(p[regime]*mask).sum(-1))
                signed[kind]+=float(alpha[row]@(difference*mask).sum(-1))
            exact_action+=alpha[row]@p[regime];neural_action+=alpha[row]@q[regime]
            ids=np.flatnonzero((physical==quantities[row,week]).all(-1));flow=alpha[row,:,None]*p[regime][:,ids]
            following=np.bincount(reference['next_indices'][:,ids].ravel(),weights=flow.ravel(),minlength=states);mass=following.sum()
            if mass<=0:raise RuntimeError('Reproduced exact history became impossible.')
            scores[row]+=np.log(mass);alpha[row]=following/mass
    error=float(abs(scores-r['exact'][156][0].numpy()).max())
    if error>1e-5:raise RuntimeError('History replay differs from saved canary: '+str(error))
    exact_action/=8*156;neural_action/=8*156;difference=neural_action-exact_action
    top=np.argsort(abs(difference))[::-1][:10]
    result=dict(scope='Step200 actor at true K=4; average action probabilities under exact filtered pre-action stock beliefs in eight156-week histories; evaluation only',history_replay_error=error,
        action_TV_of_averaged_distribution=float(abs(difference).sum()/2),
        exact_trip_probability=float(exact_action[(physical>0).any(-1)].sum()),neural_trip_probability=float(neural_action[(physical>0).any(-1)].sum()),
        largest_action_differences=[dict(quantities=physical[i].tolist(),exact=float(exact_action[i]),neural=float(neural_action[i]),neural_minus_exact=float(difference[i])) for i in top])
    result.update(seed=seed,TV_mass=TV/(8*156),class_TV_mass={k:v/(8*156) for k,v in tv_class.items()},class_exact_action_mass={k:v/(8*156) for k,v in exposure.items()},class_signed_action_shift={k:v/(8*156) for k,v in signed.items()},class_TV_share={k:v/TV if TV else None for k,v in tv_class.items()})
    return result


def main():
    import time
    start=time.perf_counter();output=rt.OUT.parent/'priority_diagnostics';output.mkdir(exist_ok=True,parents=True)
    selection=__import__('json').loads((rt.OUT/'extended_runout_history/selection/step_000200.json').read_text());rows=[]
    for world in selection['worlds']:
        if world['products']!=3:continue
        row=one(world['seed']);row['signed_K_bias']=world['signed_neural_minus_exact'][1];rows.append(row)
        rt.dump(output/f'A4_world_{world["seed"]}.json',row);print(__import__('json').dumps(dict(worlds_done=len(rows),seconds=time.perf_counter()-start)),flush=True)
    total=sum(r['TV_mass'] for r in rows);categories={}
    for kind in rows[0]['class_TV_mass']:
        share=sum(r['class_TV_mass'][kind] for r in rows)/total
        exposure=np.mean([r['class_exact_action_mass'][kind] for r in rows])
        categories[kind]=dict(TV_share=share,exact_action_mass=float(exposure),enrichment=float(share/exposure) if exposure else None,mean_signed_action_shift=float(np.mean([r['class_signed_action_shift'][kind] for r in rows])))
    rt.dump(output/'A4_composition.json',dict(categories=categories,rows=rows,scope='All16 step200 three-product selection worlds at trueK; exact filtered pre-action beliefs; ties are sets; CPU evaluation only',could_detect='Association/enrichment of action error with runout transitions; cannot prove causality or representation limitation. Zero-K worlds have near-zero TV.',seconds=time.perf_counter()-start))
    print(categories,flush=True)

if __name__=='__main__':main()
