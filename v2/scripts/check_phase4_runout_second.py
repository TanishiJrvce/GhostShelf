"""Brute-force finite-menu checks of the product/runout normalizer on CPU."""
import time
import torch
import phase4_runtime as rt
from fit_phase4_history_fixture import fixture
from phase4_history_runout_base import RunoutPolicy
from phase4_runout_second import RunoutSecondPolicy as RunoutProductPolicy
from phase4_runout_product import RunoutProductPolicy as FirstPolicy
from phase4_basket import take_world
from phase4_menu_inputs import scenario_menus
from phase4_complete_world import complete_world,prepare_complete
from run_phase4_sigma_test import peak_memory_mb


def main():
    torch.set_num_threads(1);torch.manual_seed(760631);start=time.perf_counter();rows=[]
    saved=torch.load(rt.OUT/'history_training/warm_start/runout.pt',weights_only=True,map_location='cpu')
    for j in (2,3):
        f=fixture(j);scenario=f['records'][1]['reference']['scenario'];menus=scenario_menus(scenario)
        for item,product in zip(scenario.items,menus):
            for price,menu in zip(item.prices,product):
                if menu['model']=='pack':menu['packs'].append(dict(quantity=.5,cost=.51*price))
                elif menu['model'] in ('all_units','incremental'):
                    menu['breaks']=[.5,1.5];menu['discounts']=[.05*price,.1*price]
        complete,_=complete_world(scenario,menus);m=prepare_complete(complete);ids=torch.tensor([0,3,len(m['stocks'])-2])
        world=take_world(m['expanded'],ids);stock=m['stocks'][ids];price=m['prices'][ids]
        base=RunoutPolicy(saved['width']);base.load_state_dict(saved['state_dict'])
        actor=RunoutProductPolicy(saved['width']);missing=actor.load_state_dict(saved['state_dict'],strict=False)
        if missing.unexpected_keys or any(not k.startswith(('phi.','second.')) for k in missing.missing_keys):raise RuntimeError('Unexpected warm-start mismatch.')
        actions=m['actions'][None].expand(len(ids),-1,-1)
        with torch.no_grad():
            old=base.log_prob(base.distribution(world,stock,price),actions)
            warm=actor.log_prob(actor.distribution(world,stock,price),actions)
            finite=torch.isfinite(old);warm_error=float(abs(old[finite]-warm[finite]).max())
            if warm_error>1e-8:raise RuntimeError('Zero phi/second residual changed the saved runout function.')
            actor.phi[-1].weight.normal_(0,.03);actor.phi[-1].bias.fill_(.02)
            actor.second[-1].weight.normal_(0,.03)
        # Actual trained phi warm start, beyond the zero-phi base fixture.
        state=torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt',weights_only=True,map_location='cpu')
        old_actor=FirstPolicy(state['width']);old_actor.load_state_dict(state['state_dict'])
        extended=RunoutProductPolicy(state['width']);incompatible=extended.load_state_dict(state['state_dict'],strict=False)
        if incompatible.unexpected_keys or any(not k.startswith('second.') for k in incompatible.missing_keys):raise RuntimeError('Trained phi warm-start incompatibility.')
        with torch.no_grad():
            reference=old_actor.log_prob(old_actor.distribution(world,stock,price),actions)
            migrated=extended.log_prob(extended.distribution(world,stock,price),actions)
            mask=torch.isfinite(reference);trained_warm_error=float((reference[mask]-migrated[mask]).abs().max())
            if trained_warm_error>1e-8:raise RuntimeError('Second-runout residual changed trained phi warm start.')
        d=actor.distribution(world,stock,price);logs=actor.log_prob(d,actions)
        mass_error=float(abs(logs.exp().sum(-1)-1).max().detach())
        if mass_error>1e-9:raise RuntimeError('Structured normalizer disagrees with brute-force baskets.')
        zero_world={**world,'shared':torch.zeros_like(world['shared'])}
        zd=actor.distribution(zero_world,stock,price);zl=actor.log_prob(zd,actions)
        independent=sum(torch.gather(zd['logw'][:,i],1,actions[:,:,i]) for i in range(j))
        finite=torch.isfinite(independent);zero_error=float(abs(zl[finite]-independent[finite]).max().detach())
        if zero_error>1e-9:raise RuntimeError('K=0 does not reproduce exact independence.')
        # Equivalent quantities retain odds of the exact independent baseline;
        # that baseline includes only their known cash difference at equal q.
        quantities=torch.stack([world['quantities'][:,i,actions[0,:,i]] for i in range(j)],-1)
        baseline=sum(torch.gather(d['logw'][:,i],1,actions[:,:,i]) for i in range(j))
        odds_error=0.;pairs=0
        for first in range(m['a']):
            same=(quantities==quantities[:,first:first+1]).all(-1)
            for second in torch.nonzero(same[0],as_tuple=False)[:,0].tolist():
                valid=torch.isfinite(logs[:,first])&torch.isfinite(logs[:,second])
                if second<=first or not bool(valid.any()):continue
                delta=(logs[:,first]-logs[:,second])-(baseline[:,first]-baseline[:,second])
                odds_error=max(odds_error,float(abs(delta[valid]).max().detach()));pairs+=1
        if odds_error>1e-9 or not pairs:raise RuntimeError('Equivalent pack-composition odds failed.')
        loss=-torch.logsumexp(logs[:,:1],-1).mean();loss.backward()
        if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite phi gradient.')
        samples=actor.sample(d,samples=16)
        if samples.shape!=(len(ids),16,j):raise RuntimeError('Invalid product/runout sample shape.')
        if not bool(torch.isfinite(actor.log_prob(d,samples)).all()):raise RuntimeError('Sampler produced unsupported basket.')
        physical_error=0.;rebatch_error=0.;action_batch_error=0.
        for row in range(len(ids)):
            unique=torch.unique(quantities[row],dim=0)
            wd=take_world(world,torch.tensor([row]));dd=actor.distribution(wd,stock[row:row+1],price[row:row+1])
            row_logs=actor.log_prob(dd,actions[row:row+1])[0]
            finite=torch.isfinite(row_logs)
            rebatch_error=max(rebatch_error,float((row_logs[finite]-logs[row,finite]).abs().max().detach()))
            # Phi is FP32, so changing number of action rows changes GEMM
            # reduction roundoff. Check exact physical aggregation with the
            # SAME single-action evaluation shape; report batching separately.
            single=torch.cat([actor.log_prob(dd,actions[row:row+1,column:column+1])[0] for column in range(m['a'])])
            action_batch_error=max(action_batch_error,float((single[finite]-row_logs[finite]).abs().max().detach()))
            for quantity in unique:
                mask=(quantities[row]==quantity).all(-1)
                expected=torch.logsumexp(single[mask],-1)
                observed=actor.log_physical_prob(dd,quantity[None])[0]
                if bool(torch.isfinite(expected)):
                    physical_error=max(physical_error,float((expected-observed).abs().detach()))
                elif bool(torch.isfinite(observed)):raise RuntimeError('Physical scorer creates unsupported quantity.')
        if physical_error>1e-8:raise RuntimeError(f'Physical pack marginalization error={physical_error}, rebatch={rebatch_error}, products={j}.')
        rows.append(dict(products=j,max_zero_residual_warm_start_error=warm_error,max_bruteforce_mass_error=mass_error,
                         max_K0_error=zero_error,pack_odds_error=odds_error,equivalent_pack_pairs=pairs,
                         trained_phi_warm_error=trained_warm_error,physical_marginal_error=physical_error,rebatch_log_prob_error=rebatch_error,
                         action_batch_log_prob_error=action_batch_error,
                         menus='Two-break schedules and three pack listings'))
    result=dict(status='PASS',checks=rows,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
        scope='Separate untrained second-runout candidate: brute-force normalizer, warm start, K0, pack odds, finite gradients, sample shape; no trained recovery pass.',
        complexity='Linear in products per runout PAIR after local-menu sums; pair count grows quadratically in unique support. No Cartesian baskets in actor.')
    rt.dump(rt.OUT/'second_runout/cpu_checks.json',result);print(result,flush=True)


if __name__=='__main__':main()
