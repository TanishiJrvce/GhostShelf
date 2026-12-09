import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase4_runtime
import unittest
import numpy as np
import torch
from phase4_worlds import scenarios,world
from phase4_basket import TripPolicy,BasketValue,joint_actions,joint_transition
from phase4_exact import solve


class BasketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.manual_seed(78)
        cls.s=scenarios(2,2,817,small=True);cls.w=world(cls.s)

    def test_partition_and_gradients_at_full_storage(self):
        actor=TripPolicy();stock=self.w['context'][:,:,5].clone();price=torch.zeros(2,dtype=torch.long)
        d=actor.distribution(self.w,stock,price);actions=joint_actions(self.w)[None].expand(2,-1,-1)
        logs=actor.log_prob(d,actions);p=logs.exp()
        self.assertTrue(torch.allclose(p.sum(1),torch.ones(2,dtype=torch.float64),atol=1e-10))
        loss=logs[:,0].sum();loss.backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in actor.parameters() if x.grad is not None))
        sample,_=actor.sample(d);self.assertEqual(int(sample.sum()),0)

    def test_partition_sample_and_cost(self):
        actor=TripPolicy();stock=torch.zeros((2,2));price=torch.zeros(2,dtype=torch.long)
        d=actor.distribution(self.w,stock,price);actions=joint_actions(self.w)[None].expand(2,-1,-1)
        logs=actor.log_prob(d,actions);p=logs.exp()
        self.assertTrue(torch.allclose(p.sum(1),torch.ones(2,dtype=torch.float64),atol=1e-9))
        cost,after,valid=joint_transition(self.w,stock,price,actions)
        for bi,s in enumerate(self.s):
            exact=solve(s);actual=actions[bi].numpy();lookup={tuple(x):i for i,x in enumerate(actual)}
            ix=[lookup[tuple(x)] for x in exact['action_indices']]
            np.testing.assert_allclose(cost[bi,ix],exact['cost'][0,0],rtol=1e-6)
            np.testing.assert_array_equal(valid[bi,ix],exact['feasible'][0])
        loss=-(p*torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))).sum();loss.backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in actor.parameters() if x.grad is not None))

    def test_zero_shared_cost_factorizes(self):
        actor=TripPolicy();stock=torch.zeros((2,2));price=torch.zeros(2,dtype=torch.long)
        d=actor.distribution(self.w,stock,price);actions=joint_actions(self.w)[None].expand(2,-1,-1)
        p=actor.log_prob(d,actions)[0].exp();a=self.w['quantities'].shape[-1]
        joint=p.reshape(a,a)
        torch.testing.assert_close(joint,joint.sum(1)[:,None]*joint.sum(0)[None,:],atol=1e-9,rtol=1e-9)

    def test_plan_score_offsets_do_not_change_economic_probabilities(self):
        actor=TripPolicy();stock=torch.zeros((2,2));price=torch.zeros(2,dtype=torch.long)
        actions=joint_actions(self.w)[None].expand(2,-1,-1)
        before=actor.log_prob(actor.distribution(self.w,stock,price),actions).exp()
        with torch.no_grad():actor.action[-1].bias.add_(torch.tensor([1.,-2.,3.,-4.]))
        after=actor.log_prob(actor.distribution(self.w,stock,price),actions).exp()
        # Parameters are float32; normalization/likelihoods use float64.
        torch.testing.assert_close(before,after,atol=1e-6,rtol=1e-5)

    def test_sequence_controls_on_cpu(self):
        from phase4_sequences import comparison
        exact=solve(self.s[1]);identity=comparison(exact,exact['policy'],777)
        self.assertEqual(max(identity.values()),0.)
        wrong=np.zeros_like(exact['policy']);wrong[:,:,0]=1
        self.assertGreater(comparison(exact,wrong,777)['pattern_tv'],.1)

    def test_joint_tensor_fixed_point_matches_independent_numpy(self):
        from phase4_joint import prepare,evaluate,improve,as_numpy_policy
        from phase4_basket import take_world
        m=prepare(take_world(self.w,torch.tensor([1])))
        exact=solve(self.s[1]);lookup={tuple(x):i for i,x in enumerate(m['actions'].tolist())}
        policy=torch.zeros_like(m['cost']);ids=[lookup[tuple(x)] for x in exact['action_indices']]
        policy[:,:,ids]=torch.from_numpy(exact['policy']);logs=policy.log()
        with torch.no_grad():p,_=improve(m,evaluate(m,policy,logs))
        actual,_=as_numpy_policy(m,p,self.s[1])
        np.testing.assert_allclose(actual,exact['policy'],atol=3e-6,rtol=3e-5)

    def test_joint_interpolation_has_finite_consumption_gradients(self):
        from phase4_joint import prepare,evaluate,improve,actor_policy
        from phase4_basket import take_world
        w=take_world(self.w,torch.tensor([1]));w['context']=w['context'].clone().requires_grad_(True)
        m=prepare(w);actor=TripPolicy();p,logs=actor_policy(actor,m)
        v=evaluate(m,p,logs);p,_=improve(m,v)
        (p.square().sum()).backward()
        self.assertTrue(torch.isfinite(w['context'].grad).all())
        self.assertGreater(float(w['context'].grad[:,:,4].abs().sum()),0)


if __name__=='__main__':unittest.main()
