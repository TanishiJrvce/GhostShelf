import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase4_runtime
import numpy as np
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world as world
from phase4_joint import prepare
from phase4_joint_value import JointValue,bellman_objective,soft_policy_from_table,score_baskets
from phase4_exact import solve


class JointContinuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.scenario=scenarios(2,2,77531,small=True)[1]
        cls.world=world([cls.scenario]);cls.m=prepare(cls.world)

    def test_price_regime_offsets_cannot_change_choice_probabilities(self):
        m=self.m;v=torch.randn((3,m['s']),dtype=torch.float64)
        p,_,_=soft_policy_from_table(m,v)
        shifted,_,_=soft_policy_from_table(m,v+torch.tensor([[-500.],[1000.],[75.]]))
        torch.testing.assert_close(p,shifted,atol=1e-11,rtol=1e-10)

    def test_known_joint_optimum_has_zero_centered_bellman_residual(self):
        exact=solve(self.scenario);value=torch.tensor(exact['value'])
        # No padded listings in this fixture; compare action mapping explicitly.
        p,_,q=soft_policy_from_table(self.m,value)
        backup=-self.scenario.sigma*torch.logsumexp((-q/self.scenario.sigma).masked_fill(~self.m['valid'],-torch.inf),-1)
        residual=backup-value
        self.assertLess(float((residual-residual.mean(-1,keepdim=True)).abs().max()),2e-5)

    def test_zero_shared_cost_removes_all_learned_joint_corrections(self):
        w={**self.world,'shared':torch.zeros_like(self.world['shared'])}
        critic=JointValue(32);m=prepare(w);before=critic(m['expanded'],m['stocks'],m['prices'])
        with torch.no_grad():
            for parameter in critic.parameters():parameter.add_(torch.randn_like(parameter))
        after=critic(m['expanded'],m['stocks'],m['prices'])
        torch.testing.assert_close(before,after)

    def test_joint_continuation_has_finite_gradients(self):
        critic=JointValue(32);loss,_,_=bellman_objective(critic,self.m);loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None))
        self.assertTrue(any(float(p.grad.abs().sum())>0 for p in critic.parameters() if p.grad is not None))

    def test_direct_successor_scoring_matches_table_policy(self):
        critic=JointValue(32);m=self.m
        with torch.no_grad():
            value=critic(m['expanded'],m['stocks'],m['prices']).reshape(3,m['s'])
            p,_,_=soft_policy_from_table(m,value)
            q,valid=score_baskets(critic,self.world,m['stocks'][:1],m['prices'][:1],m['actions'])
            actual=torch.softmax((-q/self.scenario.sigma).masked_fill(~valid,-torch.inf),-1)
        torch.testing.assert_close(actual[0],p[0,0],atol=1e-7,rtol=2e-5)

    def test_value_actor_preserves_equal_quantity_pack_cash_odds(self):
        from phase4_value_actor import ValueTripPolicy,delta_table,policy_table
        s=scenarios(4,2,87413,small=True)[3];m=prepare(world([s]));critic=JointValue(32);actor=ValueTripPolicy(32)
        with torch.no_grad():
            actor.action[-1].weight.normal_(std=.1)
            p,logs=policy_table(actor,critic,m)
        quantities=torch.stack([m['world']['quantities'][0,j,m['actions'][:,j]] for j in range(2)],-1)
        keys={};checked=0
        for a,key in enumerate(map(tuple,quantities.tolist())):
            if key not in keys:keys[key]=a;continue
            b=keys[key];valid=m['valid'][:,:,a]&m['valid'][:,:,b]
            cost=m['cost'][:,:,a]-m['cost'][:,:,b]
            error=s.sigma*(logs[:,:,a]-logs[:,:,b])+cost
            if valid.any():self.assertLess(float(error[valid].abs().max()),2e-5);checked+=1
        self.assertGreater(checked,0)

    def test_common_money_rescaling_cannot_change_joint_choice_odds(self):
        from phase4_value_actor import ValueTripPolicy,policy_table
        critic=JointValue(32);actor=ValueTripPolicy(32)
        scaled={**self.world,'money':self.world['money']*2,'shared':self.world['shared']*2,'sigma':self.world['sigma']*2}
        with torch.no_grad():
            p,_=policy_table(actor,critic,self.m);q,_=policy_table(actor,critic,prepare(scaled))
        torch.testing.assert_close(p,q,atol=1e-10,rtol=1e-9)

    def test_independent_value_contract_repairs_a_bad_phase_warm_start(self):
        from phase4_value_worlds import ensure_consistent_worlds
        original=self.world['base_values'].double()
        stock=torch.arange(original.shape[-1]).double()*.5
        disturbed={**self.world,'base_values':original+20*(stock%1)[None,None,None,:]}
        repaired,_=ensure_consistent_worlds([disturbed]);actual=repaired[0]['base_values']
        expected=original-original[:,:,:,0:1]
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=2e-5)

    def test_compact_physics_preserves_policy_and_value_gradients(self):
        from phase4_train_joint_value import PhysicsCache
        target=torch.tensor(solve(self.scenario)['value'])
        compact=PhysicsCache({2:dict(worlds=[self.world],targets=[target])},device='cpu').get(2,0)
        a=torch.randn_like(target,requires_grad=True);b=a.detach().clone().requires_grad_(True)
        p,_,_=soft_policy_from_table(self.m,a);q,_,_=soft_policy_from_table(compact,b)
        p.square().sum().backward();q.square().sum().backward()
        torch.testing.assert_close(p,q,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(a.grad,b.grad,atol=1e-9,rtol=1e-9)


if __name__=='__main__':unittest.main()
