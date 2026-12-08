"""Representative CPU actor fit against a frozen learned joint critic."""
import phase4_runtime as runtime
import json,time
from dataclasses import replace
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world as world
from phase4_joint import prepare
from phase4_joint_value import JointValue,table_value,soft_policy_from_table,upgrade_value_state
from phase4_value_actor import ValueTripPolicy,policy_table,delta_table,cache_future
from phase4_exact import solve

OUT=runtime.OUT/'joint_value'


def main():
    torch.set_num_threads(1);torch.manual_seed(86314)
    report=json.loads((OUT/'cpu_control.json').read_text())
    if not all(r['final']['mean_tv']<=.03 for r in report['records']):raise RuntimeError('Joint critic CPU fitting has not passed.')
    start=time.perf_counter();records=[]
    for index in range(4):
        products=2 if index<2 else 3;s=scenarios(2,products,77531+index,small=True)[1]
        s=replace(s,items=tuple(replace(i,capacity=2,usage=min(i.usage,1),breakpoint=2,order_multiple=min(i.order_multiple,2)) for i in s.items))
        m=prepare(world([s],baseline='surrogate'));saved=torch.load(OUT/('cpu_control_fixture_'+str(index)+'.pt'),weights_only=True,map_location='cpu')
        critic=JointValue(saved['width']);critic.load_state_dict(upgrade_value_state(critic,saved['state_dict']));critic.eval()
        for p in critic.parameters():p.requires_grad_(False)
        with torch.no_grad():
            target,_,_=soft_policy_from_table(m,table_value(critic,m));delta=delta_table(critic,m);future=cache_future(critic,m,delta)
        reference=solve(s);lookup={tuple(a):i for i,a in enumerate(m['actions'].tolist())};ix=[lookup[tuple(a)] for a in reference['action_indices']]
        exact=torch.tensor(reference['policy']);actor=ValueTripPolicy(64);optimizer=torch.optim.Adam(actor.parameters(),lr=.001)
        history=[]
        for iteration in range(1600):
            optimizer.zero_grad();p,logs=policy_table(actor,critic,m,delta,future_cache=future)
            clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs));objective=-(target*clean).sum(-1).mean()
            objective.backward()
            if not all(torch.isfinite(v.grad).all() for v in actor.parameters() if v.grad is not None):raise RuntimeError('Nonfinite value-conditioned actor gradient')
            torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step()
            if (iteration+1)%100==0 or iteration==0:
                tv=float((p.detach()[:,:,ix]-exact).abs().sum(-1).mean()/2)
                imitation=float((p.detach()-target).abs().sum(-1).mean()/2)
                row=dict(step=iteration+1,mean_tv=tv,critic_policy_imitation_tv=imitation);history.append(row);print(json.dumps(dict(fixture=index,**row)),flush=True)
                if tv<.02 and imitation<.01:break
        with torch.no_grad():p,_=policy_table(actor,critic,m,delta,future_cache=future)
        score=float((p[:,:,ix]-exact).abs().sum(-1).mean()/2)
        records.append(dict(fixture=index,products=products,mean_tv=score,history=history))
        torch.save(dict(state_dict=actor.state_dict(),width=64,version=actor.version),OUT/('cpu_actor_fixture_'+str(index)+'.pt'))
        runtime.dump(OUT/'cpu_actor_progress.json',dict(records=records,seconds=time.perf_counter()-start))
    result=dict(status='PASS' if all(r['mean_tv']<=.03 for r in records) else 'FAILED',records=records,seconds=time.perf_counter()-start,
        actor_version=ValueTripPolicy.version,
        inference='Learned joint successor value plus four-plan actor; no joint DP refinement.')
    runtime.dump(OUT/'cpu_actor.json',result)
    if result['status']!='PASS':raise RuntimeError('Value-conditioned actor CPU accuracy failed; do not scale actor training.')


if __name__=='__main__':main()
