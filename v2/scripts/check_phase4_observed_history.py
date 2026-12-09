"""CPU exact-score/belief/gradient check of sparse observed-basket histories."""
import time
import numpy as np
import torch
import phase4_runtime as rt
from fit_phase4_history_fixture import fixture
from phase4_observed_history import compile_observations,score_observations,query_logs,PREFIXES
from phase4_history_paths import stock_paths,path_log_history
from phase4_history_training import actor_log_table
from phase4_runout_product import RunoutProductPolicy
from phase4_sequential_actor import SequentialTripPolicy
from calibrate_phase4_downstream import histories
from run_phase4_sigma_test import peak_memory_mb


def main():
    torch.set_num_threads(1);torch.manual_seed(310127);start=time.perf_counter();rows=[]
    for j in (2,3):
        f=fixture(j);original=f['records'][1];m=original['model'];reference=original['reference']
        record={k:m[k] for k in ('world','stocks','prices','inventory')}
        record.update(actions=m['actions'][original['columns']],physical_quantities=torch.as_tensor(reference['quantities']),transition=torch.as_tensor(reference['price_transition']),
            next_indices=torch.as_tensor(reference['next_indices']),teacher_logs=torch.as_tensor(reference['logpolicy']))
        data,prices,_=histories(reference,reference['policy'],3,156,320127+j)
        plan,exact=compile_observations(record,data,prices)
        ordinary=stock_paths(reference,data,prices)
        es,eb=score_observations(exact,plan);rs,rb=path_log_history(record['teacher_logs'],ordinary)
        if float(abs(es-rs).max())>1e-9:raise RuntimeError('Compiled teacher likelihood differs.')
        for name,cls in (('runout',RunoutProductPolicy),('sequential',SequentialTripPolicy)):
            saved=torch.load(rt.OUT/'history_training/warm_start'/(name+'.pt'),weights_only=True,map_location='cpu')
            actor=cls(saved['width']);missing=actor.load_state_dict(saved['state_dict'],strict=False)
            if missing.unexpected_keys or any(not k.startswith('phi.') for k in missing.missing_keys):raise RuntimeError('Unexpected checkpoint mismatch.')
            if name=='runout':
                with torch.no_grad():actor.phi[-1].weight.normal_(0,.01)
            full=actor_log_table(actor,record,'cpu').reshape_as(record['teacher_logs'])
            fs,fb=path_log_history(full,ordinary,PREFIXES)
            fs.mean().backward();direct={k:p.grad.detach().clone() for k,p in actor.named_parameters() if p.grad is not None};actor.zero_grad()
            observed=query_logs(actor,record['world'],plan,'cpu');qs,qb=score_observations(observed,plan)
            qs.mean().backward()
            errors=[float(abs(qs.detach()-fs.detach()).max())]+[float(abs(qb[t][1].detach()-fb[t][1].detach()).max()) for t in qb]
            gradient=max(float(abs(p.grad-direct[k]).max()) for k,p in actor.named_parameters() if k in direct)
            scale=max(1.,max(float(v.abs().max()) for v in direct.values()))
            if max(errors)>1e-8 or gradient/scale>2e-5:raise RuntimeError('Observed-query scorer or parameter gradient differs from full table.')
            rows.append(dict(products=j,actor=name,max_score_belief_error=max(errors),relative_gradient_error=gradient/scale,
                unique_queries=plan['query_count'],all_initial_paths=plan['all_initial_paths'],full_policy_entries=int(full.numel())))
    result=dict(status='PASS',checks=rows,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
        scope='Exact scoring/gradient optimization only, not trained accuracy or recovery.')
    rt.dump(rt.OUT/'history_training/observed_query_cpu.json',result);print(result,flush=True)


if __name__=='__main__':main()
