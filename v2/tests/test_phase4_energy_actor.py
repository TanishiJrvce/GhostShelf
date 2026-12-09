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
from phase4_sigma_actor import SigmaTripPolicy, cache_future
from phase4_sigma_replay import record, collate, predict
from phase4_sigma_batch import WorkspaceCache
from phase4_train_joint_value import control_target
from phase4_energy_actor import EnergyTripPolicy, upgrade_state


class EnergyActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.w = value_world([scenarios(4, 2, 87413, small=True)[3]])
        m = prepare(cls.w); target, _ = control_target(m)
        cache = WorkspaceCache({2: dict(worlds=[cls.w], targets=[target])}, 'cpu', 256*1024**2)
        cls.m = cache.get(2, 0); cls.critic = SigmaCritic(32)
        with torch.no_grad(): cls.critic.pool[-1].weight.normal_(std=.1)
        cls.r = record(cls.critic, cls.m)

    def test_zero_column_upgrade_preserves_learned_policy(self):
        old = SigmaTripPolicy(32)
        with torch.no_grad(): old.action[-1].weight.normal_(std=.1)
        actor = EnergyTripPolicy(32); actor.load_state_dict(upgrade_state(actor, old.state_dict()))
        batch = collate([self.r], [torch.arange(8)], 'cpu')
        with torch.no_grad():
            p, _ = predict(old, batch); q, _ = predict(actor, batch)
        torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)

    def test_full_storage_has_finite_input_and_parameter_gradients(self):
        actor = EnergyTripPolicy(32)
        w = {**self.w, 'context': self.w['context'].clone().requires_grad_(True)}
        stock = w['context'][:, :, 5].clone().requires_grad_(True)
        a = w['quantities'].shape[-1]
        future = torch.zeros((1, 4, 2, a), dtype=torch.float64)
        d = actor.distribution(w, stock, torch.zeros(1, dtype=torch.long), future=future)
        logp = actor.log_prob(d, torch.zeros((1, 2), dtype=torch.long)).sum()
        logp.backward()
        self.assertTrue(torch.isfinite(w['context'].grad).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))

    def test_same_physical_basket_retains_exact_pack_cash_odds(self):
        actor = EnergyTripPolicy(32); m = self.m
        with torch.no_grad():
            actor.action[-1].weight.normal_(std=.1)
            future = cache_future(self.critic, m)
            batches = [collate([self.r], [torch.arange(len(self.r['stocks']))], 'cpu')]
            _, logs = predict(actor, batches[0]); logs = logs.reshape(3, m['s'], m['a'])
        quantities = torch.stack([m['world']['quantities'][0, j, m['actions'][:, j]] for j in range(2)], -1)
        seen = {}; checked = 0
        for a, key in enumerate(map(tuple, quantities.tolist())):
            if key not in seen: seen[key] = a; continue
            b = seen[key]; valid = m['valid'][:, :, a]&m['valid'][:, :, b]
            error = m['world']['sigma'][0]*(logs[:, :, a]-logs[:, :, b])+m['cost'][:, :, a]-m['cost'][:, :, b]
            if valid.any(): self.assertLess(float(error[valid].abs().max()), 2e-5); checked += 1
        self.assertGreater(checked, 0)


if __name__ == '__main__': unittest.main()
