"""CPU-first joint-value repair, isolated from the preserved frozen decoder."""
import argparse,hashlib,json,sys,time,subprocess,os
from dataclasses import replace
from pathlib import Path
from datetime import datetime,timezone
import phase4_runtime as runtime
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world as world
from phase4_joint import prepare,evaluate,improve
from phase4_joint_value import JointValue,bellman_objective,table_value,soft_policy_from_table,upgrade_value_state
from phase4_basket import take_world
from phase4_exact import solve

OUT=runtime.OUT/'joint_value'


def accuracy(critic,m,scenario):
    reference=solve(scenario)
    with torch.no_grad():
        policy,_,_=soft_policy_from_table(m,table_value(critic,m))
    lookup={tuple(row):i for i,row in enumerate(m['actions'].tolist())}
    ix=[lookup[tuple(row)] for row in reference['action_indices']]
    tv=(policy[:,:,ix].cpu()-torch.tensor(reference['policy'])).abs().sum(-1)/2
    return dict(mean_tv=float(tv.mean()),p95_state_tv=float(torch.quantile(tv,.95)))


def step(critic,m,optimizer):
    optimizer.zero_grad();loss,_,detail=bellman_objective(critic,m)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite joint Bellman loss')
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None):raise RuntimeError('Nonfinite joint-value gradient')
    torch.nn.utils.clip_grad_norm_(critic.parameters(),10);optimizer.step()
    return float(loss.detach()),detail


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('dry','cpu_fit','cpu_policy','cpu_control','cpu_lbfgs'),default='dry');parser.add_argument('--steps',type=int,default=2500)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(77531)
    manifest=dict(status='RUNNING',stage=args.stage,device='CPU',started_utc=datetime.now(timezone.utc).isoformat(),production_decoder_unchanged=True)
    runtime.dump(OUT/'run_manifest.json',manifest)
    try:
        env=os.environ.copy();env['PYTHONPATH']=str(runtime.ROOT/'.deps-phase4')+os.pathsep+str(runtime.ROOT/'scripts')
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(runtime.ROOT/'tests'),'-p','test_phase4_joint_value.py','-v'],env=env,capture_output=True,text=True)
        (OUT/'cpu_tests.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError('Joint-value CPU tests failed; see cpu_tests.txt')
        count=1 if args.stage=='dry' else 4;records=[];start=time.perf_counter()
        for index in range(count):
            products=2 if index<2 else 3
            s=scenarios(2,products,77531+index,small=True)[1]
            if args.stage in ('cpu_policy','cpu_control','cpu_lbfgs'):
                # Minimal CPU fixtures exercise the complete intended path;
                # larger capacities remain part of the subsequent GPU probe.
                s=replace(s,items=tuple(replace(i,capacity=2,usage=min(i.usage,1),breakpoint=2,order_multiple=min(i.order_multiple,2)) for i in s.items))
            baseline_mode='surrogate'
            m=prepare(world([s],baseline=baseline_mode))
            critic=JointValue(64)
            if args.stage=='cpu_lbfgs':
                checkpoint=torch.load(OUT/('cpu_control_fixture_'+str(index)+'.pt'),weights_only=True,map_location='cpu')
                critic.load_state_dict(upgrade_value_state(critic,checkpoint['state_dict']))
            slow=list(critic.phase_item.parameters())+list(critic.phase_pool.parameters());slow_ids={id(p) for p in slow}
            fast=[p for p in critic.parameters() if id(p) not in slow_ids]
            optimizer=torch.optim.Adam([dict(params=fast,lr=.002,base_lr=.002),dict(params=slow,lr=.0001,base_lr=.0001)])
            history=[]
            initial=accuracy(critic,m,s);steps=5 if args.stage=='dry' else args.steps
            if args.stage in ('cpu_control','cpu_lbfgs'):
                # Model-based max-entropy RL in the known simulator. This
                # learns control values before compressing them, allowing rare
                # phase-changing actions to receive credit. No independent
                # reference-solver values are used as training labels.
                with torch.no_grad():
                    policy,logs,_=soft_policy_from_table(m,table_value(critic,m))
                    for planning in range(100):
                        evaluated=evaluate(m,policy,logs);updated,newlogs=improve(m,evaluated)
                        change=float((updated-policy).abs().sum(-1).max()/2);policy,logs=updated,newlogs
                        if change<=1e-7:break
                    else:raise RuntimeError('Simulation control training did not converge')
                    target=evaluate(m,policy,logs);target=target-target[:,0:1]
            if args.stage=='cpu_lbfgs':
                optimizer=torch.optim.LBFGS(critic.parameters(),lr=1,max_iter=20,history_size=20,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
                for round in range(max(1,args.steps//20)):
                    def closure():
                        optimizer.zero_grad();objective=((table_value(critic,m)-target)/s.sigma).square().mean()
                        if not torch.isfinite(objective):raise RuntimeError('Nonfinite full-batch value objective')
                        objective.backward();return objective
                    loss=float(optimizer.step(closure));score=accuracy(critic,m,s)
                    with torch.no_grad():_,_,detail=bellman_objective(critic,m)
                    history.append(dict(step=(round+1)*20,loss=loss,**detail,**score));print(json.dumps(dict(fixture=index,**history[-1])),flush=True)
                    if score['mean_tv']<=.01 and detail['bellman_rms']/s.sigma<=.03:break
                steps=0;iteration=(round+1)*20-1
            for iteration in range(steps):
                if args.stage in ('cpu_policy','cpu_control'):
                    if args.stage=='cpu_policy' and iteration%50==0:
                        with torch.no_grad():
                            policy,logs,_=soft_policy_from_table(m,table_value(critic,m))
                            target=evaluate(m,policy,logs);target=target-target[:,0:1]
                    if args.stage=='cpu_control':
                        for group in optimizer.param_groups:group['lr']=group['base_lr']*(.02+.98*(1-iteration/steps))
                    optimizer.zero_grad();value=table_value(critic,m)
                    objective=((value-target)/s.sigma).square().mean();objective.backward()
                    if not all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None):raise RuntimeError('Nonfinite policy-evaluation critic gradient')
                    torch.nn.utils.clip_grad_norm_(critic.parameters(),10);optimizer.step();loss=float(objective.detach())
                    with torch.no_grad():_,_,detail=bellman_objective(critic,m)
                else:loss,detail=step(critic,m,optimizer)
                if (iteration+1)%100==0 or iteration==0:
                    score=accuracy(critic,m,s);row=dict(step=iteration+1,loss=loss,**detail,**score);history.append(row);print(json.dumps(dict(fixture=index,**row)),flush=True)
                    runtime.dump(OUT/'cpu_fit_progress.json',dict(fixture=index,records=records,history=history))
                    if args.stage!='dry' and score['mean_tv']<=.01 and detail['bellman_rms']/s.sigma<=.03:break
            final=accuracy(critic,m,s);records.append(dict(fixture=index,products=products,baseline=baseline_mode,
                baseline_value_range=[float(m['world']['base_values'].min()),float(m['world']['base_values'].max())],
                shared_cost=s.shared_order_cost,sigma=s.sigma,initial=initial,final=final,steps=iteration+1,history=history))
            torch.save(dict(state_dict=critic.state_dict(),width=critic.width,fixture=index,stage=args.stage),OUT/(args.stage+'_fixture_'+str(index)+'.pt'))
        runtime.dump(OUT/('cpu_probe.json' if args.stage=='dry' else args.stage+'.json'),dict(seconds=time.perf_counter()-start,records=records))
        manifest.update(status='CPU_DRY_PASS' if args.stage=='dry' else 'CPU_FIT_PASS' if all(r['final']['mean_tv']<=.03 for r in records) else 'CPU_FIT_FAILED',seconds=time.perf_counter()-start)
        runtime.dump(OUT/'run_manifest.json',manifest);print(manifest['status'],flush=True)
        if manifest['status']=='CPU_FIT_FAILED':raise RuntimeError('Joint-value CPU fit failed; do not scale')
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error));runtime.dump(OUT/'run_manifest.json',manifest);raise


if __name__=='__main__':main()
