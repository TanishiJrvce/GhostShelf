import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase4_runtime
import numpy as np
import torch
from phase4_exact import solve
from phase4_scenarios import sample_single,pad_single
from phase4_single import tensors,economics,policy_from_value,evaluate_policy,SingleValue,surrogate_policy


class TensorInventoryCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);rng=np.random.default_rng(44)
        cls.solutions=[solve(sample_single(rng,kind)) for kind in ('flat','case','all_units','incremental','pack')]
        cls.arrays=pad_single(cls.solutions);cls.batch=tensors(cls.arrays)

    def test_cash_costs_and_stock_transitions_match_the_exact_reference(self):
        model=economics(self.batch)
        for i,s in enumerate(self.solutions):
            ss=len(s['inventory']);aa=len(s['quantities'])
            self.assertTrue(np.allclose(model['cost'][i,:,:ss,:aa].numpy(),s['cost'],atol=1e-5))
            self.assertTrue(np.array_equal(model['valid'][i,:ss,:aa].numpy(),s['feasible']))

    def test_exact_values_reproduce_exact_action_probabilities(self):
        model=economics(self.batch);v=self.batch['target_value'].double()
        policy,_=policy_from_value(v,model)
        mask=self.batch['state_valid'][:,None,:,None].expand_as(policy)
        self.assertLess(float(torch.max(torch.abs(policy-self.batch['target_policy'])[mask])),2e-4)

    def test_differentiable_policy_evaluation_preserves_an_exact_fixed_point(self):
        model=economics(self.batch);policy,logs=policy_from_value(self.batch['target_value'].double(),model)
        value=evaluate_policy(policy,logs,model);updated,_=policy_from_value(value,model)
        self.assertLess(float(torch.max(torch.abs(updated-policy))),2e-4)

    def test_neural_policy_has_finite_input_gradients_on_cpu(self):
        network=SingleValue(32);batch={k:v.clone() for k,v in self.batch.items()}
        batch['context'].requires_grad_(True)
        policy,logs,_=surrogate_policy(network,batch,refinements=1)
        loss=(policy*torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))).sum();loss.backward()
        self.assertTrue(torch.isfinite(batch['context'].grad).all())
        self.assertTrue(torch.isfinite(policy).all())


if __name__=='__main__':unittest.main()
