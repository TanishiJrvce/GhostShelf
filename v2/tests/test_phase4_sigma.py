import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import phase4_runtime
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare
from phase4_joint_value import soft_policy_from_table
from phase4_sigma_critic import SigmaCritic, cache_table, value_table


class SigmaCriticContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.w = value_world([scenarios(2, 2, 107316, small=True)[1]])
        cls.m = prepare(cls.w)

    def test_cached_and_direct_values_and_gradients_agree(self):
        a = SigmaCritic(32); b = SigmaCritic(32)
        with torch.no_grad():
            a.pool[-1].weight.normal_(std=.1); a.phase_pool[-1].weight.normal_(std=.1)
        b.load_state_dict(a.state_dict())
        direct = a(self.m['expanded'], self.m['stocks'], self.m['prices']).reshape(3, self.m['s'])
        cached = value_table(b, cache_table(self.m))
        torch.testing.assert_close(direct, cached, atol=1e-7, rtol=1e-7)
        direct.square().mean().backward(); cached.square().mean().backward()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)

    def test_zero_k_cancels_and_money_scaling_preserves_odds(self):
        critic = SigmaCritic(32)
        with torch.no_grad():
            for p in critic.parameters(): p.normal_(std=.1)
        zero = {**self.w, 'shared': torch.zeros_like(self.w['shared'])}; zm = prepare(zero)
        zv = value_table(critic, cache_table(zm)); baseline = cache_table(zm)['base']
        torch.testing.assert_close(zv, baseline, atol=0, rtol=0)
        scale = {**self.w, 'money': self.w['money']*2, 'sigma': self.w['sigma']*2, 'shared': self.w['shared']*2}
        sm = prepare(scale)
        p, _, _ = soft_policy_from_table(self.m, value_table(critic, cache_table(self.m)))
        q, _, _ = soft_policy_from_table(sm, value_table(critic, cache_table(sm)))
        torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-9)

    def test_unit_head_output_is_not_amplified_by_discount_horizon(self):
        critic = SigmaCritic(32)
        with torch.no_grad():
            critic.phase_pool[-1].bias.fill_(1)
        raw = critic.raw(cache_table(self.m)['current'])
        torch.testing.assert_close(raw, torch.ones_like(raw), atol=0, rtol=0)

    def test_legacy_k_scaled_evaluator_is_rejected(self):
        from phase4_joint_value import table_value
        with self.assertRaisesRegex(RuntimeError, 'sigma units'):
            table_value(SigmaCritic(32), self.m)


if __name__ == '__main__':
    unittest.main()
