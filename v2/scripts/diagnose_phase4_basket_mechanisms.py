"""Focused CPU counterfactuals for basket-policy failure; no decoder updates."""
import argparse,hashlib,json,time
from dataclasses import replace
import phase4_runtime as runtime
import numpy as np
import torch
from diagnose_phase4_basket import compare,free_mixture_fit,tv,OUT
from phase4_worlds import scenarios
from phase4_basket import TripPolicy
from phase4_joint import evaluate,improve


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only-invariants',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7651);start=time.perf_counter()
    path=runtime.OUT/'basket_decoder.pt';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    saved=torch.load(path,weights_only=True,map_location='cpu');actor=TripPolicy(saved['width'],saved['plans']);actor.load_state_dict(saved['state_dict'])
    results=[]
    for j,index,seed in ((2,8,68231),(3,23,69231)):
        s=scenarios(32,j,seed,small=True)[index];record,m,target,p=compare(actor,s,index,'heldout')
        flat_target=target.reshape(-1,m['a']);flat_p=p.reshape_as(flat_target)
        entropy=-(flat_target*flat_target.clamp(min=1e-30).log()).sum(-1)
        eligible=entropy>.2
        error=tv(flat_target,flat_p);ids=torch.argsort(error.masked_fill(~eligible,-1),descending=True)[:6].tolist()
        if args.only_invariants:
            previous=json.loads((OUT/'mechanisms.json').read_text());capacity=next(r['capacity_tests'] for r in previous['records'] if r['products']==j)
        else:capacity=[free_mixture_fit(actor,m,target,ids,plans,600,7251+plans) for plans in (1,4,8)]
        with torch.no_grad():
            # Only immediate shared K is added to independent future values.
            zero_world={**m['expanded'],'shared':torch.zeros_like(m['expanded']['shared'])}
            d0=actor.distribution(zero_world,m['stocks'],m['prices'])
            logits=actor.log_prob(d0,m['actions'][None].expand(len(m['stocks']),-1,-1))
            logits=logits-s.shared_order_cost/s.sigma*(m['actions']>0).any(-1)[None]
            myopic_logs=logits-torch.logsumexp(logits,-1,keepdim=True);myopic=myopic_logs.exp().reshape_as(target)
            current,logs=myopic,myopic_logs.reshape_as(target)
            for iteration in range(1,101):
                new,newlogs=improve(m,evaluate(m,current,logs));change=float(tv(new,current).max());current,logs=new,newlogs
                if change<=1e-7:break
            else:raise RuntimeError('Unlearned planning initialization did not converge')
            # Equal physical baskets have equal successor stocks and trip/line
            # costs. Their log odds must be exactly their cash-cost difference.
            _,targetlogs=improve(m,evaluate(m,target,target.clamp(min=1e-300).log()))
            actorlogs=actor.log_prob(actor.distribution(m['expanded'],m['stocks'],m['prices']),m['actions'][None].expand(len(m['stocks']),-1,-1))
            quantities=torch.stack([m['world']['quantities'][0,item,m['actions'][:,item]] for item in range(j)],-1)
            labels={};pairs=[]
            for action,row in enumerate(quantities.tolist()):
                key=tuple(row)
                if key in labels:pairs.append((labels[key],action))
                else:labels[key]=action
            cash_errors=[];reference_errors=[];weights=[]
            for a,b in pairs:
                valid=m['valid'].reshape(-1,m['a'])[:,a]&m['valid'].reshape(-1,m['a'])[:,b]
                delta=m['cost'].reshape(-1,m['a'])[valid,a]-m['cost'].reshape(-1,m['a'])[valid,b]
                cash_errors.extend((s.sigma*(actorlogs[valid,a]-actorlogs[valid,b])+delta).abs().tolist())
                reference_errors.extend((s.sigma*(targetlogs.reshape_as(actorlogs)[valid,a]-targetlogs.reshape_as(actorlogs)[valid,b])+delta).abs().tolist())
                weights.extend((flat_target[valid,a]+flat_target[valid,b]).tolist())
            projected=flat_p.clone();quantity_groups={}
            for a,row in enumerate(quantities.tolist()):quantity_groups.setdefault(tuple(row),[]).append(a)
            for indices in quantity_groups.values():
                if len(indices)<2:continue
                # Project onto a known economic identity, preserving each
                # physical basket's total probability mass.
                cash=m['cost'].reshape_as(flat_p)[:,indices]
                feasible=m['valid'].reshape_as(flat_p)[:,indices]
                scores=(-cash/s.sigma).masked_fill(~feasible,-torch.inf)
                scores=torch.where(feasible.any(-1,keepdim=True),scores,torch.zeros_like(scores))
                share=torch.softmax(scores,-1)*feasible
                projected[:,indices]=flat_p[:,indices].sum(-1,keepdim=True)*share
            if not torch.allclose(projected.sum(-1),torch.ones(len(projected),dtype=projected.dtype),atol=1e-8):raise RuntimeError('Pack projection lost probability mass')
            if float(tv(projected,flat_target).mean())>float(error.mean())+1e-6:raise RuntimeError('Pack projection contradicts equal-quantity cost identity')
            weights=np.array(weights);cash=np.array(cash_errors)
            attained=(m['stocks']<=torch.tensor([i.capacity-i.usage for i in s.items])[None,:]+1e-8).all(-1)
            worst=int(error.masked_fill(~attained,-1).argmax())
            choices=[]
            for a in torch.argsort(flat_target[worst],descending=True)[:5].tolist():
                choices.append(dict(quantities=quantities[a].tolist(),action_indices=m['actions'][a].tolist(),exact_probability=float(flat_target[worst,a]),actor_probability=float(flat_p[worst,a])))
        zero_k,_,_,_=compare(actor,replace(s,shared_order_cost=0),index,'controlled_zero_K')
        results.append(dict(products=j,setting=index,mean_tv=float(error.mean()),
            same_world_K_zero_tv=zero_k['mean_tv'],tv_after_equivalent_quantity_cost_projection=float(tv(projected,flat_target).mean()),
            usage=[i.usage for i in s.items],price_transition=s.price_transition,prices=[i.prices for i in s.items],
            immediate_K_only_tv=float(tv(myopic,target).mean()),
            unlearned_initialization_converged_tv=float(tv(current,target).mean()),unlearned_planning_iterations=iteration,
            ambiguous_state_ids=ids,ambiguous_state_entropies=entropy[ids].tolist(),capacity_tests=capacity,
            equivalent_quantity_logodds_cash_error=dict(pairs=len(pairs),mean=float(cash.mean()),p95=float(np.quantile(cash,.95)),
                target_pair_mass_weighted_mean=float((cash*weights).sum()/weights.sum()),exact_max=float(max(reference_errors))),
            worst_attainable_state=dict(stock=m['stocks'][worst].tolist(),price_regime=int(m['prices'][worst]),tv=float(error[worst]),choices=choices)))
        print(json.dumps(results[-1]),flush=True)
    rng=np.random.default_rng(8031);draws=np.bincount(rng.integers(512,size=6000),minlength=512)
    result=dict(status='PASS',seconds=time.perf_counter()-start,device='CPU',production_weights_unchanged=True,
        decoder_sha256=digest,
        training_world_draws_per_6000_step_pass=dict(mean=float(draws.mean()),min=int(draws.min()),max=int(draws.max()),
            diagnostic_worlds={str(i):int(draws[i]) for i in (0,1,2,17,53,91,137,201,256,257,258,273,309,347,393,457)}),records=results)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    runtime.dump(OUT/'mechanisms.json',result)


if __name__=='__main__':main()
