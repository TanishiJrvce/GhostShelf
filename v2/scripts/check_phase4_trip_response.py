"""Verify the economically justified K-response statistic before constraining it.

For fixed primitives and initial distribution, optimal discounted trips are
non-increasing in K by the two optimality inequalities. No corresponding
claim is imposed on every state's immediate trip probability or a finite year.
"""
import hashlib,itertools,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_history_data import reference_from_record
from phase4_history_training import actor_log_table
from phase4_sequential_actor import SequentialTripPolicy
from phase4_history_runout_base import RunoutPolicy
from run_phase4_sigma_test import peak_memory_mb


def discounted_rate(record,policy):
    m=reference_from_record(record);r,s,a=policy.shape
    error=float(abs(policy.sum(-1)-1).max())
    if error>1e-8:raise RuntimeError('Invalid probabilities for the trip-response calculation.')
    # Explicit, recorded floating-point normalization; not a weight change.
    p=policy/policy.sum(-1,keepdims=True);local=np.zeros((r,s,s))
    for price in range(r):
        for state in range(s):local[price,state]=np.bincount(m['next_indices'][state],weights=p[price,state],minlength=s)
    kernel=(local[:,:,None,:]*m['price_transition'][:,None,:,None]).reshape(r*s,r*s)
    trip=(m['quantities']>0).any(-1);flow=(p*trip).sum(-1).ravel();beta=record['scenario']['beta']
    lhs=np.eye(r*s)-beta*kernel;value=np.linalg.solve(lhs,flow)
    residual=float(abs(lhs@value-flow).max());epsilon=np.finfo(float).eps
    gamma=(r*s)*epsilon/(1-(r*s)*epsilon)
    # Resolvent norm <=1/(1-beta); multiplication by (1-beta)
    # converts counts to rates and cancels that amplification in this bound.
    bound=residual+gamma*(2*abs(value).max()+1)
    return float((1-beta)*value[:s].mean()),dict(row_mass_error=error,linear_residual=residual,rate_error_bound=float(bound))


@torch.no_grad()
def main():
    torch.set_num_threads(1);start=time.perf_counter();out=rt.OUT/'history_training'
    preflight=json.loads((out/'stream_cpu_32.json').read_text());cache=rt.ROOT/preflight['cache']
    data=torch.load(cache,weights_only=True,map_location='cpu');rows=[]
    actors={}
    for name,cls in (('runout',RunoutPolicy),('sequential',SequentialTripPolicy)):
        path=out/'warm_start'/(name+'.pt');saved=torch.load(path,weights_only=True,map_location='cpu')
        actor=cls(saved['width']);actor.load_state_dict(saved['state_dict']);actors[name]=actor
    for group in data['groups']:
        nu,nk=group['grid'];costs=group['coordinates'][1]
        curves={name:[] for name in ('exact',*actors)};bounds={name:[] for name in curves}
        for record in group['records']:
            rate,detail=discounted_rate(record,record['teacher'].numpy());curves['exact'].append(rate);bounds['exact'].append(detail)
            for name,actor in actors.items():
                logs=actor_log_table(actor,record,'cpu').reshape_as(record['teacher_logs'])
                rate,detail=discounted_rate(record,logs.exp().numpy());curves[name].append(rate);bounds[name].append(detail)
        for name,values in curves.items():
            values=np.asarray(values).reshape(nu,nk);errors=np.array([b['rate_error_bound'] for b in bounds[name]]).reshape(nu,nk)
            difference=np.diff(values,axis=1);tolerance=errors[:,:-1]+errors[:,1:]
            violations=int((difference>tolerance).sum())
            if name=='exact' and violations:raise RuntimeError('Exact planner violates discounted-trip monotonicity beyond numerical error.')
            rows.append(dict(actor=name,products=group['products'],seed=group['seed'],K_grid=costs,
                consumption_grid=group['coordinates'][0],discounted_trip_rates=values.tolist(),increasing_adjacent_pairs=violations,
                largest_increase=float(difference.max()),numerical_checks=bounds[name]))
    rt.dump(out/'trip_response_cpu.json',dict(status='COMPLETE',exact_monotonicity_checked=True,records=rows,
        initial_distribution='Price regime 0, uniform initial stock; identical across K.',
        rate_definition='(1-beta) times expected discounted total trips; a diagnostic, no learned horizon multiplier.',
        no_immediate_or_finite_year_monotonicity_constraint=True,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb()))
    print(json.dumps([{k:r[k] for k in ('actor','products','increasing_adjacent_pairs','largest_increase')} for r in rows]),flush=True)


if __name__=='__main__':main()
