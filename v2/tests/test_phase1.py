"""CPU dry run: known economic examples, with no production-data scan."""
import importlib
import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase1_core as core
from phase1_fixture import fixture

MODULES=['phase1_price_exhibits','phase1_order_exhibits','phase1_threshold_exhibits','phase1_consumer_exhibits']


class Phase1DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=core.ROOT/'results')
        cls.folder=Path(cls.tmp.name)
        cls.modules=[importlib.import_module(name) for name in MODULES]
        cls.patches=[patch.object(m,'OUT',cls.folder) for m in [core]+cls.modules]
        for p in cls.patches:p.start()
        cls.db=core.connect();fixture(cls.db);core.prepare(cls.db)
        cls.findings=[]
        for i in range(1,13):
            fn=next(getattr(m,'x'+str(i)) for m in cls.modules if hasattr(m,'x'+str(i)))
            cls.findings.append(fn(cls.db))

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        for p in reversed(cls.patches):p.stop()
        cls.tmp.cleanup()

    def test_all_twelve_exhibits_build(self):
        self.assertEqual([r['exhibit'] for r in self.findings],['X'+str(i) for i in range(1,13)])
        for r in self.findings:
            self.assertIn(r['claim_level'],['ESTABLISHED','CONSISTENT-WITH','PROMISING','NOT ESTABLISHED'])
            self.assertTrue(r['finding']);self.assertTrue(r['boring_explanation_check'])
            self.assertTrue((self.folder/(r['exhibit']+'_plot.json')).exists())
            for f in r['evidence'].split(';'):self.assertTrue((self.folder/f).exists(),f)

    def test_mix_decomposition_is_exact(self):
        error=self.db.execute('SELECT max(abs(paid_log_change-fixed_mix_log_change-mix_log_component)) FROM mix_decomposition').fetchone()[0]
        self.assertIsNotNone(error);self.assertLess(error,1e-12)

    def test_pack_prices_use_contents_not_listing_quantity(self):
        low,high=self.db.execute('SELECT min(large_to_small_unit_price),max(large_to_small_unit_price) FROM pack_pairs').fetchone()
        self.assertAlmostEqual(low,.8);self.assertAlmostEqual(high,.8)

    def test_event_window_and_true_posted_price(self):
        self.assertGreater(self.db.execute('SELECT count(*) FROM temporary_cuts').fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM clean_pm WHERE month>=DATE '2025-11-01' OR posted_price IS NULL").fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM event_effects WHERE h=-1 AND abs(adjusted_change)>1e-12").fetchone()[0],0)

    def test_cycle_waits_are_real_purchase_opportunities(self):
        self.assertEqual(self.db.execute('SELECT count(*) FROM cycles WHERE next_cycles<=0').fetchone()[0],0)
        self.assertGreater(self.db.execute('SELECT count(*) FROM cycles WHERE next_cycles IS NULL').fetchone()[0],0)

    def test_top_coding_and_unidentified_slopes_are_explicit(self):
        with (self.folder/'X11_income_and_household_size.csv').open(encoding='utf-8') as f: cells=list(csv.DictReader(f))
        self.assertIn('4+',{r['household_size'] for r in cells})
        with (self.folder/'X4_within_product_slopes.csv').open(encoding='utf-8') as f: slopes=list(csv.DictReader(f))
        no_variation=[r for r in slopes if r['status'].startswith('NOT_ESTIMABLE')]
        self.assertTrue(no_variation)
        self.assertTrue(all(r['slope']=='' for r in no_variation))

    def test_followup_candidate_requires_matching_buyer_vendor(self):
        count=self.db.execute("SELECT count(*) FROM threshold_margins WHERE order_id='PO12342' AND threshold=5000 AND split_candidate").fetchone()[0]
        self.assertEqual(count,1)

    def test_known_march_purchase_shock(self):
        values=dict(self.db.execute("SELECT month(date),avg((quantity>1)::INTEGER) FROM amazon_features WHERE year(date)=2020 AND month(date) IN (2,3) GROUP BY 1").fetchall())
        self.assertEqual(values,{2:0.0,3:1.0})


if __name__=='__main__':unittest.main(verbosity=2)
