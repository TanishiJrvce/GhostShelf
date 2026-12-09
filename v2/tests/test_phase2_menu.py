"""Known flat, all-unit, incremental and pack menus; runs in bundled NumPy Python."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase2_menu import fit_menu,total_cost
from phase2_runtime import peak_mb


def cells(kind):
    result=[]
    for q in (1,2,3,4,6,8,10,12,15,18,24,30,36,48,60):
        p=10 if kind=='flat' else 10-(2 if q>=12 else 0) if kind=='all_units' else (10*q-2*max(q-12,0))/q
        result.append(dict(market='online_retail_ii',q=q,unit_price=p,price_resolution=.005,n=100))
    return result


class MenuFixture(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        print('Menu CPU fixture peak working set MB:',peak_mb(),flush=True)

    def test_flat_with_outliers(self):
        sample=cells('flat')+[dict(market='iowa',q=96,unit_price=2,n=2,price_resolution=.005)]
        menu=fit_menu(sample)
        self.assertEqual(menu['model'],'flat');self.assertGreater(menu['explained_fraction'],.99)

    def test_all_unit_break_and_cost(self):
        menu=fit_menu(cells('all_units'))
        self.assertEqual(menu['model'],'all_units');self.assertAlmostEqual(total_cost(menu,24),192,delta=.1)
        self.assertGreater(menu['explained_fraction'],.99)

    def test_incremental_incidence(self):
        menu=fit_menu(cells('incremental'))
        self.assertEqual(menu['model'],'incremental');self.assertAlmostEqual(total_cost(menu,24),216,delta=.1)
        self.assertAlmostEqual(total_cost(menu,12),120,delta=.1)

    def test_pack_choices_are_physical_items(self):
        sample=[dict(market='amazon',q=4,unit_price=8,n=20,price_resolution=.001),
                dict(market='amazon',q=1,unit_price=10,n=20,price_resolution=.005)]
        menu=fit_menu(sample)
        self.assertEqual(total_cost(menu,4),32)
        with self.assertRaises(ValueError):total_cost(menu,3)

    def test_multiple_steps_and_cost_bounds(self):
        sample=cells('all_units')
        for r in sample:
            if r['q']>=30:r['unit_price']-=1
        menu=fit_menu(sample)
        self.assertGreaterEqual(len(menu['breaks']),2)
        self.assertGreater(menu['explained_fraction'],.99)
        self.assertGreater(total_cost(menu,10000),0)
        with self.assertRaises(ValueError):total_cost(menu,-1)

    def test_repricing_dates_do_not_identify_a_quantity_tier(self):
        sample=cells('all_units')
        for r in sample:
            r['first_date']=r['last_date']='2025-01-01' if r['q']<12 else '2025-01-15'
        menu=fit_menu(sample)
        self.assertEqual(menu['model'],'unresolved')
        self.assertEqual(menu['status'],'TEMPORAL_QUANTITY_CONFOUNDING')
        self.assertEqual(menu['explained_fraction'],0)
        with self.assertRaises(ValueError):total_cost(menu,24)


if __name__=='__main__':unittest.main()
