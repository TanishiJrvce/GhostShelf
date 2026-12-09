"""Evaluation-only comparison of canary primitives with complete history caches."""
import json,math
from collections import Counter
import numpy as np
import torch
import phase4_runtime as rt
from phase4_stream_pool import available
from train_phase4_extended_runout import cohort

KINDS=['flat','case','all_units','incremental','pack']
def profile(world,truth):
    c=world['context'][0].double().numpy();sigma=float(world['sigma'][0])
    usage=c[:,4].copy();usage[0]=truth[0]
    return dict(K=float(truth[1]),sigma=sigma,K_sigma=float(truth[1])/sigma,
        capacities=c[:,5].tolist(),usage=usage.tolist(),menu_types=[KINDS[int(x.argmax())] for x in c[:,27:32]],
        transition=world['transition'][0].double().numpy().tolist())

def main():
    torch.set_num_threads(1)
    g=cohort(1740946,3,8,'cpu','selection');target=profile(g['records'][0]['world'],g['truth']);rows=[]
    for path in available():
        group=torch.load(path,weights_only=True,map_location='cpu')
        p=profile(group['records'][0]['world'],group['truth']);p['seed']=group['seed'];p['target_K_sigma_max']=max(group['coordinates'][1])/p['sigma'];rows.append(p)
    transitions=np.array([r['transition'] for r in rows]);canary=np.array(target['transition']);distance=np.linalg.norm(transitions-canary,axis=(1,2))
    pattern=lambda r:sorted(zip(r['capacities'],r['usage'],r['menu_types']))
    result=dict(canary=target,complete_worlds=len(rows),range_sigma=[min(r['sigma'] for r in rows),max(r['sigma'] for r in rows)],
        range_true_K_sigma=[min(r['K_sigma'] for r in rows),max(r['K_sigma'] for r in rows)],range_target_K_sigma=[0,max(r['target_K_sigma_max'] for r in rows)],
        capacities=sorted(set(v for r in rows for v in r['capacities'])),usage=sorted(set(v for r in rows for v in r['usage'])),menu_types=dict(Counter(v for r in rows for v in r['menu_types'])),
        exact_transition_matches=int((distance<1e-8).sum()),nearest_transition_distance=float(distance.min()),nearest_transition=rows[int(distance.argmin())],
        exact_joint_capacity_usage_menu_matches=sum(pattern(r)==pattern(target) for r in rows),
        transition_entrywise_min=transitions.min(0).tolist(),transition_entrywise_max=transitions.max(0).tolist(),
        limitation='Finite pool and marginal ranges only; no proof of joint support or cause. Truth-primitives differ from full target-grid coverage. No training changes.')
    out=rt.OUT/'runout_history_v2/canary';rt.dump(out/'pool_support.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
