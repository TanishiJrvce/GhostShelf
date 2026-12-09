"""CPU-only failure localization. Saved decoder code and weights are unchanged.

Exact policies may be fitted by disposable models here solely to separate a
representation limit from optimization error. They never enter training artifacts.
"""
import argparse,copy,hashlib,json,time
from dataclasses import replace
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_worlds import scenarios,world
from phase4_basket import TripPolicy,take_world,safe_logsumexp
from phase4_joint import prepare,actor_policy,converge

OUT=runtime.OUT/'diagnostics'


def tv(p,q):return (p-q).abs().sum(-1)/2


def compare(actor,s,index,group):
    w=world([s],baseline='surrogate');m=prepare(w)
    with torch.no_grad():
        p,logs=actor_policy(actor,m);target,_,iterations=converge(actor,m)
        q=p.reshape(-1,m['a']);t=target.reshape_as(q)
        trip=1-q[:,0];true_trip=1-t[:,0]
        conditional=q.clone();conditional[:,0]=0;conditional=conditional/trip[:,None].clamp(min=1e-30)
        corrected=conditional*true_trip[:,None];corrected[:,0]=t[:,0]
        exact_w=world([s],baseline='exact');exact_m=prepare(exact_w)
        exact_base,_=actor_policy(actor,exact_m)
        # Inspect responsibilities under target actions and plan prior weights.
        distribution=actor.distribution(m['expanded'],m['stocks'],m['prices'])
        local=distribution['logits'];localz=torch.logsumexp(local,-1)
        prior=torch.softmax(distribution['logweights']+localz.sum(-1),-1)
        post=[]
        for item in range(len(s.items)):
            post.append(torch.gather(local[:,:,item,:],2,m['actions'][:,item][None,None,:].expand(len(local),actor.plans,-1)))
        logmass=distribution['logweights'][:,:,None]+sum(post)
        safe=torch.isfinite(logmass).any(1)
        logmass=torch.where(safe[:,None,:],logmass,torch.zeros_like(logmass))
        posterior=torch.softmax(logmass,dim=1)
        responsibility=(posterior*t[:,None,:]).sum(-1)
        mean_responsibility=responsibility.mean(0)
        perstate=tv(q,t);positive=s.shared_order_cost>0
        # States that can occur after a week under delivery capacity.
        attainable=(m['stocks']<=torch.tensor([i.capacity-i.usage for i in s.items])[None,:]+1e-8).all(-1)
        record=dict(group=group,index=index,products=len(s.items),K=s.shared_order_cost,sigma=s.sigma,
            K_over_sigma=s.shared_order_cost/s.sigma,schedules=[i.schedule for i in s.items],
            mean_tv=float(perstate.mean()),attainable_state_tv=float(perstate[attainable].mean()),
            trip_probability_absolute_error=float((trip-true_trip).abs().mean()),
            tv_after_oracle_trip_gate=float(tv(corrected,t).mean()),
            tv_with_exact_independent_baseline=float(tv(exact_base,target).mean()),
            mean_plan_prior=prior.mean(0).tolist(),target_weighted_plan_use=mean_responsibility.tolist(),
            effective_used_plans=float(torch.exp(-(mean_responsibility*mean_responsibility.clamp(min=1e-30).log()).sum())),
            planning_iterations=iterations,stock_states=m['s'],joint_actions=m['a'])
    return record,m,target,p


def free_mixture_fit(actor,m,target,state_ids,plans,steps,seed):
    """Best-case local capacity test, not an amortized neural-policy test."""
    torch.manual_seed(seed);ids=torch.tensor(state_ids,dtype=torch.long);b=len(ids);j=m['actions'].shape[-1]
    a=m['world']['quantities'].shape[-1];actions=m['actions'];valid=m['valid'].reshape(-1,m['a'])[ids]
    target=target.reshape(-1,m['a'])[ids].double();target_trip=1-target[:,0]
    conditional=target.clone();conditional[:,0]=0;conditional=conditional/target_trip[:,None].clamp(min=1e-30)
    w=take_world(m['expanded'],ids)
    with torch.no_grad():d=actor.distribution(w,m['stocks'][ids],m['prices'][ids])
    localvalid=d['local']['feasible']
    initial=d['logits'][:,:plans].clone() if plans<=actor.plans else torch.zeros((b,plans,j,a),dtype=torch.float64)
    initial=torch.where(torch.isfinite(initial),initial,torch.zeros_like(initial))
    local=torch.nn.Parameter(initial+torch.randn_like(initial)*.02)
    mix=torch.nn.Parameter(torch.zeros((b,plans),dtype=torch.float64))
    optimizer=torch.optim.Adam((local,mix),lr=.08);best=torch.full((b,),torch.inf)
    for step in range(steps):
        optimizer.zero_grad()
        logp=torch.log_softmax(local.masked_fill(~localvalid[:,None,:,:],-torch.inf),-1)
        columns=[torch.gather(logp[:,:,item,:],2,actions[:,item][None,None,:].expand(b,plans,-1)) for item in range(j)]
        joint=safe_logsumexp(torch.log_softmax(mix,-1)[:,:,None]+sum(columns),1)
        positive=joint.clone();positive[:,0]=-torch.inf
        norm=safe_logsumexp(positive,-1)
        safe_norm=torch.where(torch.isfinite(norm),norm,torch.zeros_like(norm))
        logs=positive-safe_norm[:,None]
        clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
        loss=-(conditional*clean).sum(-1).mean();loss.backward();optimizer.step()
        if not all(torch.isfinite(x.grad).all() for x in (local,mix)):raise RuntimeError('Nonfinite capacity diagnostic gradient')
        with torch.no_grad():
            p=logs.exp()*target_trip[:,None];p[:,0]=target[:,0]
            best=torch.minimum(best,tv(p,target))
    return dict(plans=plans,steps=steps,state_ids=state_ids,best_state_tv=best.tolist(),mean_best_state_tv=float(best.mean()))


def fit_one_world(actor,m,target,steps):
    fitted=copy.deepcopy(actor);optimizer=torch.optim.Adam(fitted.parameters(),lr=.001)
    history=[]
    for step in range(steps):
        optimizer.zero_grad();p,logs=actor_policy(fitted,m)
        clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs));loss=-(target*clean).sum(-1).mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(fitted.parameters(),10);optimizer.step()
        if step%25==0 or step==steps-1:history.append(dict(step=step+1,mean_tv=float(tv(p.detach(),target).mean())))
    with torch.no_grad():p,_=actor_policy(fitted,m)
    return dict(steps=steps,final_tv=float(tv(p,target).mean()),history=history)


def grouped(records,key):
    result={}
    for name in sorted(set(str(r[key]) for r in records)):
        selected=[r['mean_tv'] for r in records if str(r[key])==name]
        result[name]=dict(n=len(selected),mean_tv=float(np.mean(selected)))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(42731);OUT.mkdir(parents=True,exist_ok=True)
    weight_path=runtime.OUT/'basket_decoder.pt';before=hashlib.sha256(weight_path.read_bytes()).hexdigest()
    saved=torch.load(weight_path,weights_only=True,map_location='cpu');actor=TripPolicy(saved['width'],saved['plans']);actor.load_state_dict(saved['state_dict']);actor.eval()
    start=time.perf_counter();records=[];capacity=[];overfits=[]
    gate=json.loads((runtime.OUT/'basket_v1.json').read_text())
    settings={j:scenarios(32,j,seed,small=True) for j,seed in zip((2,3),gate['test_seeds'])}
    for j in ((2,) if args.dry_run else (2,3)):
        # Gate records number the concatenated 2-product/3-product collection.
        # The regenerated group-specific list has local indices 0..31.
        rows=[{**r,'setting':r['setting']%len(settings[j])} for r in gate['records'] if r['products']==j and r['depth']==0]
        worst=sorted(rows,key=lambda r:r['tv'],reverse=True)
        selection=[worst[0]['setting']] if args.dry_run else list(dict.fromkeys([0,10,1,2,worst[0]['setting'],worst[1]['setting'],worst[2]['setting']]))
        for index in selection:
            r,m,target,p=compare(actor,settings[j][index],index,'heldout');records.append(r)
            print(json.dumps(r),flush=True)
            if index==worst[0]['setting']:
                error=tv(p,target).reshape(-1)
                ids=torch.argsort(error,descending=True)[:4].tolist()
                for plans in (1,4):
                    result=free_mixture_fit(actor,m,target,ids,plans,20 if args.dry_run else 500,42731)
                    result.update(products=j,index=index);capacity.append(result)
                result=fit_one_world(actor,m,target,10 if args.dry_run else 200);result.update(products=j,index=index);overfits.append(result)
        if not args.dry_run:
            train=scenarios(256,j,8231 if j==2 else 9231,small=True)
            for index in (0,1,2,17,53,91,137,201):
                r,_,_,_=compare(actor,train[index],index,'training');records.append(r)
                print(f'Training diagnostic {j} products, world {index}: TV {r["mean_tv"]:.4f}',flush=True)
    assert hashlib.sha256(weight_path.read_bytes()).hexdigest()==before
    result=dict(status='PASS',purpose='Root-cause diagnosis only; no production parameters or code changed.',
        device='CPU',seconds=time.perf_counter()-start,decoder_sha256=before,records=records,
        statewise_mixture_capacity=capacity,disposable_one_world_fits=overfits,
        by_group=grouped(records,'group'),by_products=grouped(records,'products'))
    runtime.dump(OUT/('cpu_probe.json' if args.dry_run else 'root_cause.json'),result)
    print('DIAGNOSTIC_COMPLETE',time.perf_counter()-start,flush=True)


if __name__=='__main__':main()
