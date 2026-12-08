import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import phase4_runtime
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare
from phase4_sigma_critic import SigmaCritic
from phase4_sigma_actor import SigmaTripPolicy, policy_table, cache_future, delta_table, direct_future
from phase4_value_actor import continuation_features
from phase4_basket import local_economics


class SigmaActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.w = value_world([scenarios(4, 2, 87413, small=True)[3]])
        cls.m = prepare(cls.w); cls.critic = SigmaCritic(32)

    def test_direct_and_grid_counterfactuals_agree(self):
        m = self.m; w = self.w; stock = m['stocks'][:1]; price = m['prices'][:1]
        with torch.no_grad():
            self.critic.pool[-1].weight.normal_(std=.1)
            local = local_economics(w, stock, price)
            a = direct_future(self.critic, w, stock, price, local)
            b = continuation_features(self.critic, w, stock, price, local, delta_table(self.critic, m))
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_pack_cash_odds_are_exact_for_equal_physical_baskets(self):
        actor = SigmaTripPolicy(32)
        with torch.no_grad():
            actor.action[-1].weight.normal_(std=.1)
            _, logs = policy_table(actor, self.critic, self.m)
        m = self.m
        quantities = torch.stack([m['world']['quantities'][0, j, m['actions'][:, j]] for j in range(2)], -1)
        seen = {}; checked = 0
        for a, key in enumerate(map(tuple, quantities.tolist())):
            if key not in seen: seen[key] = a; continue
            b = seen[key]; valid = m['valid'][:, :, a]&m['valid'][:, :, b]
            error = self.w['sigma'][0]*(logs[:, :, a]-logs[:, :, b])+m['cost'][:, :, a]-m['cost'][:, :, b]
            if valid.any(): self.assertLess(float(error[valid].abs().max()), 2e-5); checked += 1
        self.assertGreater(checked, 0)

    def test_zero_k_is_invariant_to_learned_parameters(self):
        w = {**self.w, 'shared': torch.zeros_like(self.w['shared'])}; m = prepare(w)
        actor = SigmaTripPolicy(32)
        with torch.no_grad():
            before, _ = policy_table(actor, self.critic, m)
            for p in actor.parameters(): p.normal_(std=.1)
            after, _ = policy_table(actor, self.critic, m)
        torch.testing.assert_close(before, after, atol=1e-10, rtol=1e-9)


if __name__ == '__main__': unittest.main()
