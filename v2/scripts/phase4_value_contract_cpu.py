"""CPU baseline-value contract and saved joint actor regression checks."""
import phase4_runtime as runtime
import json,torch
from dataclasses import replace
from phase4_joint import prepare
from phase4_worlds import world,scenarios
from phase4_joint_value import JointValue,baseline_at,soft_policy_from_table,upgrade_value_state
from phase4_value_actor import ValueTripPolicy,policy_table
from phase4_value_worlds import ensure_consistent_worlds
from phase4_exact import solve

OUT=runtime.OUT/'joint_value'


def main():
    torch.set_num_threads(1);groups=[];fixtures=[]
    for j in (2,3):
        stored=torch.load(runtime.DATA/'joint_value'/('critic_train_'+str(j))/'dataset.pt',weights_only=True,map_location='cpu')
        ids=[i for i,w in enumerate(stored['worlds']) if float(w['shared'][0])==0]
        updated,details=ensure_consistent_worlds([stored['worlds'][i] for i in ids])
        normalized=[];scores=[]
        for index,w in zip(ids,updated):
            m=prepare(w);bias,_=baseline_at(m['expanded'],m['stocks'],m['prices']);base=(bias*m['expanded']['money']).sum(-1).reshape_as(stored['targets'][index])
            target=stored['targets'][index];normalized.append(float(((base-target)/w['sigma'][0]).square().mean()))
            p,_,_=soft_policy_from_table(m,base);q,_,_=soft_policy_from_table(m,target);scores.append(float((p-q).abs().sum(-1).mean()/2))
        row=dict(products=j,worlds=len(ids),max_normalized_value_mse=max(normalized),max_policy_tv=max(scores),baseline=details)
        groups.append(row);print(json.dumps(row),flush=True)
        if row['max_normalized_value_mse']>1e-4 or row['max_policy_tv']>1e-4:raise RuntimeError('Independent values fail the exact zero-K identity.')
    for index in range(4):
        j=2 if index<2 else 3;s=scenarios(2,j,77531+index,small=True)[1]
        s=replace(s,items=tuple(replace(i,capacity=2,usage=min(i.usage,1),breakpoint=2,order_multiple=min(i.order_multiple,2)) for i in s.items))
        w=ensure_consistent_worlds([world([s],baseline='surrogate')])[0][0];m=prepare(w)
        c=torch.load(OUT/('cpu_control_fixture_'+str(index)+'.pt'),weights_only=True,map_location='cpu');critic=JointValue(c['width']);critic.load_state_dict(upgrade_value_state(critic,c['state_dict']))
        a=torch.load(OUT/('cpu_actor_fixture_'+str(index)+'.pt'),weights_only=True,map_location='cpu');actor=ValueTripPolicy(a['width']);actor.load_state_dict(a['state_dict'])
        reference=solve(s);lookup={tuple(row):i for i,row in enumerate(m['actions'].tolist())};ix=[lookup[tuple(row)] for row in reference['action_indices']]
        with torch.no_grad():p,_=policy_table(actor,critic,m)
        score=float((p[:,:,ix]-torch.tensor(reference['policy'])).abs().sum(-1).mean()/2);fixtures.append(dict(fixture=index,mean_tv=score))
        if score>.03:raise RuntimeError('The consistent baseline regressed the CPU joint actor.')
    runtime.dump(OUT/'baseline_contract_cpu.json',dict(status='PASS',groups=groups,saved_actor_fixtures=fixtures,
        inference_time_joint_DP_updates=0,independent_value_refinement_only=True))


if __name__=='__main__':main()
