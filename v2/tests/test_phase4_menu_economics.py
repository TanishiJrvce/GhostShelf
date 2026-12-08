import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import phase4_runtime
import torch
from phase4_menu_economics import compile_menu, independent_values
from phase4_exact import Item, Scenario
from phase4_scenarios import context
from phase4_value_worlds import value_world


class CompleteMenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_multiple_tiers_keep_both_economic_incidences(self):
        for kind, expected in (('all_units', 2.8), ('incremental', 3.5)):
            menu = dict(model=kind, base_price=1., breaks=[1., 3.], discounts=[.1, .2])
            compiled = compile_menu([menu]*3, 4)
            self.assertAlmostEqual(float(compiled['cash'][0, -1]), expected)
            self.assertEqual(compiled['source_breaks'], [[1., 3.]]*3)

    def test_three_pack_compositions_keep_distinct_costs(self):
        menu = dict(model='pack', packs=[dict(quantity=1, cost=1), dict(quantity=2, cost=1.7), dict(quantity=3, cost=2.1)])
        compiled = compile_menu([menu]*3, 4)
        four = compiled['quantities'] == 4
        costs = compiled['cash'][0, four].tolist()
        self.assertTrue(any(abs(value-3.1) < 1e-9 for value in costs))
        self.assertTrue(any(abs(value-3.4) < 1e-9 for value in costs))
        self.assertTrue(any(abs(value-4) < 1e-9 for value in costs))
        self.assertEqual(len(compiled['labels'][0]), 3)

    def test_complete_menu_single_dp_matches_the_legacy_exact_case(self):
        item = Item(4, 1, (1., 1.1, .9), line_cost=.2, schedule='incremental', breakpoint=2, discount_fraction=.2)
        s = Scenario((item,), 0., .15, price_transition=((.8, .1, .1), (.1, .8, .1), (.1, .1, .8)))
        expected = value_world([s], baseline='exact')['base_values'][0, 0]
        menus = [dict(model='incremental', base_price=p, breaks=[2], discounts=[p*.2]) for p in item.prices]
        compiled = compile_menu(menus, item.capacity)
        c = torch.tensor(context(s), dtype=torch.float32)[None].requires_grad_(True)
        q = compiled['quantities'][None]; stocks = torch.arange(9)[None].float()*.5
        cash = compiled['cash'][None].clone().requires_grad_(True)
        value, counts, iterations = independent_values(c, q, cash,
            compiled['action_valid_by_regime'][None], stocks, torch.ones_like(stocks, dtype=torch.bool))
        torch.testing.assert_close(value[0], expected, atol=2e-5, rtol=1e-5)
        value.square().mean().backward()
        self.assertTrue(torch.isfinite(c.grad).all())
        self.assertTrue(torch.isfinite(cash.grad).all())
        self.assertGreater(float(cash.grad.abs().sum()), 0)
        self.assertTrue(bool(torch.all((counts >= 0)&(counts <= 1/(1-s.beta)+.1))))


if __name__ == '__main__': unittest.main()
