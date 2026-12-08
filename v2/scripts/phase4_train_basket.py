"""Model-based maximum-entropy RL in synthetic joint inventory environments.

Policy evaluation uses the simulator's transitions, not oracle optimal labels.
The economic entropy scale is sigma. Policy improvement fits the shared-trip
actor to its own soft Bellman improvement, retaining exact joint action entropy.
"""
import json,time,copy
import numpy as np
import torch
import phase4_runtime as runtime
from phase4_worlds import scenarios,world
from phase4_basket import TripPolicy
from phase4_joint import prepare,actor_policy,evaluate,improve,refine,converge,as_numpy_policy
from phase4_exact import solve

GATE=dict(mean_tv=.03,percentile95_tv=.10,
    meaning='Equal-setting average action TV <=.03 and setting p95 <=.10, separately for 2 and 3 products.')


def update(actor,m,optimizer):
    optimizer.zero_grad();policy,logs=actor_policy(actor,m)
    with torch.no_grad():
        value=evaluate(m,policy.detach(),logs.detach());target,targetlogs=improve(m,value)
    clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
    loss=-(target*clean).sum(-1).mean()
    loss.backward()
    for p in actor.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():raise RuntimeError('Nonfinite whole-trip RL gradient.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step()
    return float(loss.detach()),float((policy.detach()-target).abs().sum(-1).mean()/2)


def cpu_dry_run():
    torch.set_num_threads(1);torch.manual_seed(8031);actor=TripPolicy(width=64);optimizer=torch.optim.Adam(actor.parameters(),lr=.001)
    s=scenarios(2,2,8031,small=True);start=time.perf_counter()
    for scenario in s:
        m=prepare(world([scenario]));update(actor,m,optimizer)
        with torch.no_grad():p,_=refine(actor,m,3)
        ref=solve(scenario);actual,_=as_numpy_policy(m,p,scenario)
        if not np.allclose(actual.sum(-1),1,atol=1e-9):raise RuntimeError('Joint CPU policy does not normalize.')
    runtime.dump(runtime.OUT/'basket_cpu_dry_run.json',dict(status='PASS',seconds=time.perf_counter()-start,
        gradients='finite including full storage and K=0',real_purchase_rows_used=0))
    return actor


def assess(actor,settings,depths,device):
    records=[]
    for index,s in enumerate(settings):
        m=prepare(world([s],device,baseline='surrogate'));exact=solve(s)
        with torch.no_grad():
            policy,logs=actor_policy(actor,m)
            for depth in range(max(depths)+1):
                if depth in depths:
                    p,_=as_numpy_policy(m,policy,s)
                    tv=float(np.mean(np.abs(p-exact['policy']).sum(-1)/2))
                    records.append(dict(setting=index,products=len(s.items),depth=depth,tv=tv,
                        schedules=[i.schedule for i in s.items]))
                if depth<max(depths):policy,logs=improve(m,evaluate(m,policy,logs))
            if -1 in depths:
                policy,logs,iterations=converge(actor,m);p,_=as_numpy_policy(m,policy,s)
                records.append(dict(setting=index,products=len(s.items),depth=-1,tv=float(np.mean(np.abs(p-exact['policy']).sum(-1)/2)),
                    iterations=iterations,schedules=[i.schedule for i in s.items]))
        if (index+1)%8==0:print(f'Basket V1 {index+1}/{len(settings)}',flush=True)
    summary={}
    for depth in depths:
        groups={}
        for products in (2,3):
            values=[r['tv'] for r in records if r['depth']==depth and r['products']==products]
            groups[str(products)]=dict(settings=len(values),mean_tv=float(np.mean(values)),percentile95_tv=float(np.quantile(values,.95)),worst_tv=float(max(values)))
        passed=all(v['mean_tv']<=GATE['mean_tv'] and v['percentile95_tv']<=GATE['percentile95_tv'] for v in groups.values())
        summary[str(depth)]=dict(passed=passed,by_products=groups)
    return summary,records


def train(steps=6000,resume=False,planned=False):
    actor=cpu_dry_run();device='cuda' if torch.cuda.is_available() else 'cpu';actor=actor.to(device)
    # Probe the intended update before scaling. Small joint workspaces are
    # discarded after each step; no collection of dense transition matrices.
    probe=prepare(world(scenarios(1,3,8131,small=True),device,baseline='surrogate'))
    optimizer=torch.optim.Adam(actor.parameters(),lr=.001);start=time.perf_counter()
    for _ in range(3):update(actor,probe,optimizer)
    if device=='cuda':torch.cuda.synchronize()
    runtime.dump(runtime.OUT/'basket_gpu_probe.json',dict(seconds=time.perf_counter()-start,
        device=device,peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else 0,
        estimated_workspace_mb=probe['estimated_workspace_mb']))
    del probe
    count=256 if planned else 64
    training=scenarios(count,2,8231,small=True)+scenarios(count,3,9231,small=True)
    # Cache only small economic worlds, not their dense joint kernels.
    worlds=[world([s],device,baseline='surrogate') for s in training]
    checkpoint=runtime.OUT/'basket_training.pt';start_step=0
    if resume and checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=True,map_location=device);actor.load_state_dict(saved['state_dict']);start_step=saved['step']
    targets=[]
    if planned:
        # Dyna-style model-based RL: each simulated world supplies its own soft
        # policy-iteration improvements. These are generated by our actor's
        # simulator, not by the independent NumPy validation oracle.
        for index,w in enumerate(worlds):
            m=prepare(w)
            with torch.no_grad():target,_,_=converge(actor,m)
            targets.append(target.float())
            if (index+1)%64==0:print(f'Max-entropy planning replay {index+1}/{len(worlds)}',flush=True)
        start_step=0
    rng=np.random.default_rng(8031);history=[];start=time.perf_counter()
    for step in range(start_step,steps):
        index=int(rng.integers(len(worlds)));m=prepare(worlds[index])
        if planned:
            optimizer.zero_grad();policy,logs=actor_policy(actor,m)
            target=targets[index].double();clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
            objective=-(target*clean).sum(-1).mean();objective.backward()
            if not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite planning replay gradient.')
            torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step()
            loss=float(objective.detach());tv=float((policy.detach()-target).abs().sum(-1).mean()/2)
        else:loss,tv=update(actor,m,optimizer)
        if (step+1)%100==0 or step==0:
            row=dict(step=step+1,loss=loss,bellman_policy_tv=tv,seconds=time.perf_counter()-start);history.append(row);print(json.dumps(row),flush=True)
            runtime.dump(runtime.OUT/'basket_training_history.json',history)
            torch.save(dict(state_dict=actor.state_dict(),width=64,plans=4,step=step+1),checkpoint)
    torch.save(dict(state_dict=actor.state_dict(),width=64,plans=4,step=steps),checkpoint)
    validation=scenarios(16,2,58231 if planned else 18231,small=True)+scenarios(16,3,59231 if planned else 19231,small=True)
    depths=(0,1,2,3,4,6,8,-1)
    score,records=assess(actor,validation,depths,device)
    # Numerical stopping is controlled by the model's own Bellman policy
    # convergence, not a test-calibrated fixed number of iterations.
    chosen=-1 if score['-1']['passed'] else None
    runtime.dump(runtime.OUT/'basket_calibration.json',dict(gate=GATE,selected_refinement_steps=chosen,
        protocol='Stop joint planning at maximum per-state policy TV change <=1e-7, maximum100 iterations; then independent test settings. Fixed-depth results are diagnostics.',summary=score,records=records))
    if chosen is None:raise RuntimeError('No whole-trip decoder depth passes validation; do not freeze.')
    test_seeds=[68231,69231] if planned else [28231,29231]
    testing=scenarios(32,2,test_seeds[0],small=True)+scenarios(32,3,test_seeds[1],small=True)
    score,records=assess(actor,testing,(0,chosen) if chosen else (0,),device)
    result=dict(status='PASS' if score[str(chosen)]['passed'] else 'FAILED',gate=GATE,selected_refinement_steps=chosen,
        refined=score[str(chosen)],raw_actor=score['0'],records=records,training_worlds=len(training),test_worlds=len(testing),
        architecture='Shared-trip mixture actor trained by model-based maximum-entropy policy iteration; joint differentiable policy refinement on small baskets.',
        baseline='Frozen single-product surrogate, zero shared trip cost; all current and future joint improvements charge K once.',
        real_purchase_rows_used=0,validated_products=[2,3],validated_capacity=[2,4],test_seeds=test_seeds,
        larger_baskets='Scalable actor exists, but accuracy outside the exact-tested domain is not established.',
        peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else 0)
    runtime.dump(runtime.OUT/'basket_v1.json',result)
    if result['status']!='PASS':raise RuntimeError('Whole-trip decoder failed untouched V1 settings; do not freeze.')
    torch.save(dict(state_dict=actor.state_dict(),width=64,plans=4,step=steps,refinement_steps=chosen,v1_passed=True),runtime.OUT/'basket_decoder.pt')
    return result
