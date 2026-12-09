"""Compare optimized histories with independent full-action forward filtering.

Checks joint parameter curves, posterior means, interval endpoints/widths,
peaks, and complete-history training gradients. Fixtures use two breaks,
three pack listings, K=0, two/three products and low decision noise. No
selection/final worlds enter these mechanical precision checks.
"""
import argparse,hashlib,json,time
from dataclasses import asdict,replace
import numpy as np
import torch
import phase4_runtime as rt
from phase4_exact import Item,Scenario
from phase4_complete_reference import solve_reference
from phase4_complete_world import complete_world,prepare_complete
from phase4_history_data import primitive_cache,reference_from_record
from phase4_history_paths import stock_paths,path_log_history
from phase4_history_training import actor_log_table,history_objective
from phase4_observed_history import compile_observations,compact_group,score_observations,query_logs,PREFIXES
from phase4_runout_supervision import history_loss
from phase4_runout_product import RunoutProductPolicy
from phase4_sequential_actor import SequentialTripPolicy
from phase4_io import save_torch
from calibrate_phase4_downstream import histories,likelihood,posterior
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'precision_verification'


def sources():
    names=('verify_phase4_speed_precision.py','phase4_observed_history.py','phase4_runout_product.py',
           'phase4_runout_supervision.py','phase4_history_paths.py','phase4_history_objective.py',
           'phase4_history_training.py','phase4_sequential_actor.py','phase4_history_runout_base.py','phase4_logbeliefs.py')
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}


def log_forward(m,logs,quantities,prices):
    """Independent normalized log-space FULL-action forward reference.

    This does not use initial-stock paths, pruning, query coalescing or the
    actor's physical-basket factorization. Every compatible pack composition
    contributes separately through the original state transition table.
    """
    n,t,_=quantities.shape;s=len(m['inventory']);result=np.zeros(n)
    alpha=np.full((n,s),-np.log(s));mapping={}
    for q in np.unique(quantities.reshape(-1,quantities.shape[-1]),axis=0):
        mapping[tuple(q)]=np.flatnonzero((m['quantities']==q).all(-1))
    for week in range(t):
        for row in range(n):
            actions=mapping[tuple(quantities[row,week])];following=np.full(s,-np.inf)
            if len(actions):
                flow=alpha[row,:,None]+logs[prices[row,week]][:,actions]
                np.logaddexp.at(following,m['next_indices'][:,actions].ravel(),flow.ravel())
            z=np.logaddexp.reduce(following)
            if np.isfinite(z):result[row]+=z;alpha[row]=following-z
            else:result[row]=-np.inf;alpha[row]=following
    return result


def fixtures():
    cache=OUT/'fixtures.pt'
    if cache.exists():return torch.load(cache,weights_only=True,map_location='cpu')
    groups=[]
    for j in (2,3):
        items=(Item(2,.5,(1.,.9,1.1),line_cost=.1,holding_rate=.1,schedule='pack',packs=((1.,1.),(2.,1.7))),
               Item(2,.5,(.9,.85,1.),line_cost=.2,holding_rate=.07,schedule='incremental',breakpoint=1.,discount_fraction=.15))
        if j==3:items=items+(replace(items[1],usage=1.,schedule='all_units'),)
        base=Scenario(items,.5,.2 if j==2 else .05,price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)))
        menus=[]
        for item in items:
            product=[]
            for p in item.prices:
                if item.schedule=='pack':product.append(dict(model='pack',packs=[dict(quantity=.5,cost=.51*p),dict(quantity=1.,cost=p),dict(quantity=2.,cost=1.7*p)]))
                else:product.append(dict(model=item.schedule,base_price=p,breaks=[.5,1.5],discounts=[.05*p,.1*p]))
            menus.append(product)
        records=[]
        for c in (.5,1.):
            for k in (0.,.5,1.):
                scenario=replace(base,items=(replace(items[0],usage=c),)+items[1:],shared_order_cost=k)
                ref=solve_reference(scenario,menus);world,_=complete_world(scenario,menus);m=prepare_complete(world)
                lookup={tuple(a):i for i,a in enumerate(m['actions'].tolist())};columns=[lookup[tuple(a)] for a in ref['action_indices']]
                error=float(abs(m['cost'][:,:,columns].numpy()-ref['cost'])[ref['valid']].max())
                if error>1e-5:raise RuntimeError('Independent menu physics differ.')
                records.append(dict(world=world,stocks=m['stocks'],prices=m['prices'],inventory=m['inventory'],
                    actions=m['actions'][columns],physical_quantities=torch.as_tensor(ref['quantities']),next_indices=torch.as_tensor(ref['next_indices']),
                    transition=torch.as_tensor(ref['price_transition']),teacher_logs=torch.as_tensor(ref['logpolicy']),teacher=torch.as_tensor(ref['policy']),
                    scenario=asdict(scenario),menus=menus))
        truth=records[1];m=reference_from_record(truth);q,prices,_=histories(m,truth['teacher'].numpy(),8,156,510127+j)
        plans=[];exact=[]
        for r in records:
            p=stock_paths(reference_from_record(r),q,prices);plans.append(asdict(p));exact.append(path_log_history(r['teacher_logs'],p,PREFIXES)[1])
        groups.append(dict(records=records,plans=plans,exact=exact,grid=(2,3),coordinates=([.5,1.],[0.,.5,1.]),
            truth=[.5,.5],quantities=torch.as_tensor(q),prices=torch.as_tensor(prices),seed=510127+j,products=j,histories=8))
    save_torch(cache,primitive_cache(groups));return torch.load(cache,weights_only=True,map_location='cpu')


def loaded(name,cls,device):
    torch.manual_seed(520127)
    saved=torch.load(rt.OUT/'history_training/warm_start'/(name+'.pt'),weights_only=True,map_location='cpu')
    actor=cls(saved['width']);missing=actor.load_state_dict(saved['state_dict'],strict=False)
    if missing.unexpected_keys or any(not k.startswith('phi.') for k in missing.missing_keys):raise RuntimeError('Checkpoint schema mismatch.')
    if name=='runout':
        with torch.no_grad():actor.phi[-1].weight.normal_(0,.01)
    return actor.to(device)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--chunk',type=int,default=32);args=ap.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');OUT.mkdir(parents=True,exist_ok=True)
    source=sources();start=time.perf_counter()
    if args.device=='cuda':
        check=json.loads((OUT/'cpu.json').read_text())
        if check['status']!='PASS' or check['source']!=source or check['chunk']!=args.chunk:raise RuntimeError('Pass the identical CPU verification first.')
        torch.cuda.reset_peak_memory_stats()
    comparator=rt.OUT/'history_training/warm_start/sequential.pt';comparator_hash=hashlib.sha256(comparator.read_bytes()).hexdigest()
    rows=[];gradient=None
    for group in fixtures():
        compact=compact_group(group);candidates=[(c,k) for c in group['coordinates'][0] for k in group['coordinates'][1]]
        for name,cls in (('runout',RunoutProductPolicy),('sequential',SequentialTripPolicy)):
            actor=loaded(name,cls,args.device);reference=[];optimized=[];old_probability=[];belief_error=0.
            with torch.no_grad():
                for record,small,rawplan in zip(group['records'],compact['records'],group['plans']):
                    full=actor_log_table(actor,record,args.device,chunk=32).reshape_as(record['teacher_logs']).cpu().numpy()
                    m=reference_from_record(record);reference.append(log_forward(m,full,group['quantities'].numpy(),group['prices'].numpy()))
                    old_probability.append(likelihood(m,np.exp(full),group['quantities'].numpy(),group['prices'].numpy()))
                    score,belief=score_observations(query_logs(actor,record['world'],small['plan'],args.device,args.chunk),small['plan'])
                    optimized.append(score.cpu().numpy())
                    from phase4_history_paths import StockPaths
                    p=StockPaths(**{k:v.to(args.device) if isinstance(v,torch.Tensor) else v for k,v in rawplan.items()})
                    _,original_belief=path_log_history(torch.as_tensor(full,device=args.device),p,PREFIXES)
                    for t in PREFIXES:belief_error=max(belief_error,float(abs(belief[t][1]-original_belief[t][1]).max()))
            ref=np.stack(reference,1);fast=np.stack(optimized,1);old=np.stack(old_probability,1)
            finite=np.isfinite(ref)
            if not np.array_equal(finite,np.isfinite(fast)):raise RuntimeError('Optimized scorer changed likelihood support.')
            score_error=float(abs(ref[finite]-fast[finite]).max())
            # Relative curves compare parameter evidence, not an irrelevant
            # history-specific constant. Center at the reference's max.
            index=ref.argmax(1);rr=ref-ref[np.arange(len(ref)),index,None];ff=fast-fast[np.arange(len(fast)),index,None]
            relative_error=float(abs(rr[finite]-ff[finite]).max())
            rp=posterior(ref,candidates,np.array(group['truth']));fp=posterior(fast,candidates,np.array(group['truth']))
            mean_error=float(abs(rp['mean']-fp['mean']).max())
            interval_equal=bool(np.array_equal(rp['low'],fp['low']) and np.array_equal(rp['high'],fp['high']))
            peak_equal=bool(np.array_equal(ref.argmax(1),fast.argmax(1)))
            oldp=posterior(old,candidates,np.array(group['truth']))
            old_mean_error=float(abs(oldp['mean']-rp['mean']).max())
            old_interval_equal=bool(np.array_equal(oldp['low'],rp['low']) and np.array_equal(oldp['high'],rp['high']))
            # Mechanical FP32-kernel tolerances, NOT the scientific recovery
            # gate. CPU/GPU actual discrepancies and all discrete decisions
            # are retained; primary accuracy tolerances remain unchanged.
            tolerance=1e-8 if args.device=='cpu' else 1e-4
            if max(score_error,relative_error)>tolerance or mean_error>1e-5 or belief_error>1e-5 or not interval_equal or not peak_equal:
                raise RuntimeError('Precision comparison failed: '+str((score_error,relative_error,mean_error,belief_error,interval_equal,peak_equal)))
            if old_mean_error>1e-8 or not old_interval_equal:raise RuntimeError('Independent log/probability reference changed downstream inference.')
            row=dict(actor=name,products=group['products'],sigma=group['records'][0]['scenario']['sigma'],histories=8,weeks=156,
                parameter_candidates=len(candidates),max_loglikelihood_error=score_error,max_relative_curve_error=relative_error,
                max_parameter_mean_error=mean_error,max_belief_error=belief_error,intervals_identical=interval_equal,peaks_identical=peak_equal,
                original_probability_filter_mean_error=old_mean_error,original_probability_intervals_identical=old_interval_equal,
                probability_space_underflow_candidates=int((~np.isfinite(old)&finite).sum()))
            rows.append(row);print(row,flush=True)
        if args.device=='cpu' and group['products']==2:
            actor=loaded('runout',RunoutProductPolicy,'cpu');actor.zero_grad();old_loss,_,_=history_objective(actor,group,'cpu',True)
            old_grad={k:p.grad.detach().clone() for k,p in actor.named_parameters() if p.grad is not None};actor.zero_grad()
            new_loss,_,_=history_loss(actor,compact,'cpu',True,args.chunk)
            error=max(float(abs(p.grad-old_grad[k]).max()) for k,p in actor.named_parameters() if k in old_grad)
            scale=max(1.,max(float(v.abs().max()) for v in old_grad.values()))
            if error/scale>2e-5:raise RuntimeError('Complete history-objective gradient differs.')
            gradient=dict(original_loss=old_loss['history_loss'],optimized_loss=new_loss['history_loss'],relative_gradient_error=error/scale)
    if hashlib.sha256(comparator.read_bytes()).hexdigest()!=comparator_hash:raise RuntimeError('Saved comparator changed during verification.')
    result=dict(status='PASS',device=args.device,chunk=args.chunk,source=source,checks=rows,whole_objective_gradient=gradient,
        sequential_comparator_sha256=comparator_hash,float32_matmul_precision=torch.get_float32_matmul_precision(),
        history_precision='float64',neural_weights='float32; no AMP or reduced matmul precision',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
    if args.device=='cuda':result.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
    rt.dump(OUT/(args.device+'.json'),result);print({k:v for k,v in result.items() if k not in ('source','checks')},flush=True)


if __name__=='__main__':main()
