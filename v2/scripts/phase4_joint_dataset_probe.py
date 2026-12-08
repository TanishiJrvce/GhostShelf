"""Measure the exact K=0 identity in stored joint-value training worlds."""
import phase4_runtime as runtime
import torch,json
from phase4_joint import prepare
from phase4_joint_value import baseline_at,soft_policy_from_table
from phase4_worlds import scenarios,world

torch.set_num_threads(1);records=[]
for j in (2,3):
    folder=runtime.DATA/'joint_value'/('critic_train_'+str(j));stored=torch.load(folder/'dataset.pt',weights_only=True,map_location='cpu')
    settings=scenarios(len(stored['worlds']),j,107314+j,small=True)
    zero=[];positive=[]
    for index,(w,target) in enumerate(zip(stored['worlds'],stored['targets'])):
        if float(w['shared'][0])!=0:continue
        m=prepare(w);bias,_=baseline_at(m['expanded'],m['stocks'],m['prices'])
        base=(bias*m['expanded']['money']).sum(-1).reshape_as(target)
        rms=float((base-target).square().mean().sqrt());p,_,_=soft_policy_from_table(m,base);q,_,_=soft_policy_from_table(m,target)
        zero.append(dict(index=index,value_rms=rms,normalized_value_mse=float(((base-target)/w['sigma'][0]).square().mean()),policy_tv=float((p-q).abs().sum(-1).mean()/2)))
    worst=sorted(zero,key=lambda r:r['value_rms'],reverse=True)[:4]
    for r in worst:
        w=world([settings[r['index']]],baseline='exact');m=prepare(w);bias,_=baseline_at(m['expanded'],m['stocks'],m['prices'])
        base=(bias*m['expanded']['money']).sum(-1).reshape_as(stored['targets'][r['index']])
        r['exact_independent_value_rms']=float((base-stored['targets'][r['index']]).square().mean().sqrt())
    record=dict(products=j,zero_K_worlds=len(zero),mean_unfit_normalized_mse=sum(r['normalized_value_mse'] for r in zero)/len(zero),worst=worst)
    print(json.dumps(record),flush=True);records.append(record)
runtime.dump(runtime.OUT/'joint_value/zero_K_dataset_probe.json',dict(records=records))
