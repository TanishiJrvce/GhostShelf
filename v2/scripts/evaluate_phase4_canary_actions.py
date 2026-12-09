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
def main():
    torch.set_num_threads(1)
    g=cohort(1740946,3,8,'cpu','selection')
    index=g['coordinates'][0].index(g['truth'][0])*len(g['coordinates'][1])+g['coordinates'][1].index(g['truth'][1])
    r=g['records'][index];w=r['world'];m=prepare_complete(w);v,_=control_target(m);p,logs,_=soft_policy_from_table(m,v)
    columns=torch.nonzero(m['valid'].any((0,1)),as_tuple=False)[:,0]
    actions=m['actions'][columns];physical=torch.stack([w['quantities'][0,j,actions[:,j]] for j in range(3)],-1).numpy()
    p=p[:,:,columns].numpy();reference=dict(inventory=m['inventory'].numpy(),quantities=physical,next_indices=m['next'][:,columns].numpy(),price_transition=(w['transition'][0].double()/w['transition'][0].double().sum(-1,keepdim=True)).numpy())
    quantities,prices,_=histories(reference,p,8,156,1840946)
    saved=torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt',weights_only=True,map_location='cpu')
    actor=RunoutProductPolicy(saved['width']);actor.load_state_dict(saved['state_dict'])
    pieces=[]
    for ids in torch.arange(len(m['stocks'])).split(32):
        d=actor.distribution(take_world(w,torch.zeros(len(ids),dtype=torch.long)),m['stocks'][ids],m['prices'][ids])
        pieces.append(actor.log_prob(d,actions[None].expand(len(ids),-1,-1)).exp())
    q=torch.cat(pieces).reshape_as(torch.as_tensor(p)).numpy();states=m['s'];a=len(actions)
    alpha=np.full((8,states),1/states);exact_action=np.zeros(a);neural_action=np.zeros(a);scores=np.zeros(8)
    for week in range(156):
        for row in range(8):
            regime=prices[row,week];exact_action+=alpha[row]@p[regime];neural_action+=alpha[row]@q[regime]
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
    rt.dump(rt.OUT/'runout_history_v2/canary/positive_K_actions.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
