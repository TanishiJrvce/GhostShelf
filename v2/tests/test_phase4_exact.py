import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase4_exact import Item,Scenario,build_mdp,solve,simulate


class ExactInventoryReference(unittest.TestCase):
    def test_policy_probabilities_and_physical_stock_conservation(self):
        solution=solve(Scenario((Item(6,1,(1.,),quantum=1),),sigma=.2))
        self.assertTrue(np.allclose(solution['policy'].sum(axis=-1),1))
        self.assertTrue(np.all(solution['policy'][:,~solution['feasible']]==0))
        history=simulate(solution,weeks=128,seed=1)
        self.assertTrue(np.all(history['stock']>=0));self.assertTrue(np.all(history['stock']<=6))

    def test_shared_order_cost_is_paid_once_for_the_whole_trip(self):
        item=Item(2,1,(1.,),quantum=1,holding_rate=0,shortage_cost=0)
        mdp=build_mdp(Scenario((item,item),shared_order_cost=3))
        both=np.flatnonzero(np.all(mdp['quantities']==1,axis=1))[0]
        self.assertEqual(mdp['cost'][0,0,both],5)

    def test_all_unit_and_incremental_incidence_have_different_cash_costs(self):
        from phase4_exact import item_actions
        a=Item(6,1,(10.,),schedule='all_units',breakpoint=3,discount_fraction=.2,quantum=1)
        b=Item(6,1,(10.,),schedule='incremental',breakpoint=3,discount_fraction=.2,quantum=1)
        self.assertAlmostEqual(item_actions(a)[1][0,6],48)
        self.assertAlmostEqual(item_actions(b)[1][0,6],54)

    def test_pack_compositions_remain_distinct_actions(self):
        from phase4_exact import item_actions
        item=Item(4,1,(1.,),schedule='pack',packs=((1,1),(4,3)),quantum=1)
        q,cost,labels=item_actions(item)
        self.assertEqual(np.sum(q==4),2)
        self.assertEqual(set(cost[0,q==4]),{3.,4.})

    def test_future_price_expectations_change_the_policy(self):
        item=Item(4,1,(1.,2.),quantum=1,holding_rate=.02)
        rising=solve(Scenario((item,),sigma=.1,price_transition=((0.,1.),(0.,1.))))
        flat=solve(Scenario((item,),sigma=.1,price_transition=((1.,0.),(0.,1.))))
        self.assertGreater(np.max(np.abs(rising['policy'][0]-flat['policy'][0])),.01)

    def test_three_product_exact_reference_normalizes(self):
        item=Item(2,1,(1.,),quantum=1)
        solved=solve(Scenario((item,item,item),sigma=.3))
        self.assertTrue(np.allclose(solved['policy'].sum(axis=-1),1))
        self.assertLess(solved['bellman_residual'],1e-5)

    def test_low_noise_long_horizon_keeps_stochastic_rows_at_machine_precision(self):
        item=Item(32,.5,(1.,),line_cost=1,holding_rate=.1,shortage_cost=100,quantum=.5)
        solved=solve(Scenario((item,),shared_order_cost=1,sigma=.01))
        self.assertLess(np.max(np.abs(solved['policy'].sum(axis=-1)-1)),1e-14)


if __name__=='__main__':unittest.main()
