import json
import sys
import tempfile
import unittest
import os
import subprocess
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase2_data import ROOT,connect
from phase3_retail import prepare,compile_contrasts,NUMERIC_ZERO


class IndependentRetailDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=ROOT/'results');cls.folder=Path(cls.tmp.name);cls.db=connect()
        cls.db.execute('CREATE TABLE online_retail_ii(buyer VARCHAR,product VARCHAR,date DATE,quantity DOUBLE,price_paid DOUBLE,channel VARCHAR,title VARCHAR)')
        cls.db.execute('CREATE TABLE buyer_codes(market VARCHAR,buyer_key VARCHAR,b BIGINT)')
        for b in range(24):
            buyer='r'+str(b)
            cls.db.execute("INSERT INTO buyer_codes VALUES ('online_retail_ii',?,?)",['online_retail_ii:buyer:'+buyer,b])
            for month in range(1,7):
                for quantity in (3,6,9,12,18,24):
                    cls.db.execute("INSERT INTO online_retail_ii VALUES (?,'R',cast(? AS DATE),?,?,'identified_customer','Box item')",
                        [buyer,f'2011-{month:02d}-08',quantity,8 if month==5 and quantity>=12 else 10])
        # Anonymous observations must never be turned into longitudinal buyers.
        cls.db.execute("INSERT INTO online_retail_ii VALUES (NULL,'R',DATE '2011-05-01',12,8,'unidentified_customer','Box item')")
        prepare(cls.db,cls.folder)
        interpreter='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        process=subprocess.run([interpreter,str(ROOT/'scripts/phase3_retail_train.py'),str(cls.folder)],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',env=env)
        if process.returncode:raise RuntimeError(process.stdout)
        # Kept legacy diagnostic inputs, deliberately containing an unchanged shuffle.
        cls.db.execute("CREATE TABLE schedules AS SELECT 'online_retail_ii' AS market,'online_retail_ii:product:R' AS product,'identified_customer' AS menu_list,DATE '2011-05-01' AS month,'all_units' AS model,[12.0] AS breaks")
        cls.db.execute('CREATE TABLE menu_shuffle AS SELECT * FROM schedules')
        cls.db.execute('CREATE TABLE retail_lines AS SELECT product,month::VARCHAR AS month,menu_list,quantity FROM retail_v2_lines')
        compile_contrasts(cls.db,cls.folder)

    @classmethod
    def tearDownClass(cls):cls.db.close();cls.tmp.cleanup()

    def test_folds_are_stable_by_buyer(self):
        self.assertEqual(self.db.execute('SELECT count(*) FROM (SELECT b FROM retail_v2_lines GROUP BY b HAVING count(DISTINCT buyer_fold)<>1)').fetchone()[0],0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM retail_v2_lines').fetchone()[0],24*6*6)

    def test_constant_menus_supply_no_informative_change_or_placebo(self):
        self.db.execute('BEGIN TRANSACTION')
        try:
            self.db.execute("UPDATE retail_v2_menus SET model='all_units',breaks=[12.0],discounts=[2.0]")
            with tempfile.TemporaryDirectory(dir=ROOT/'results') as destination,patch('phase3_retail.load_menus'):
                compile_contrasts(self.db,Path(destination))
                self.assertEqual(self.db.execute('SELECT count(*) FROM retail_v2_pairs').fetchone()[0],0)
                self.assertEqual(self.db.execute('SELECT count(*) FROM retail_v2_placebo_pairs').fetchone()[0],0)
        finally:self.db.execute('ROLLBACK')

    def test_actual_pairs_contain_a_genuine_break_change(self):
        self.assertGreater(self.db.execute('SELECT count(*) FROM retail_v2_pairs').fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM retail_v2_pairs WHERE active_month<>DATE '2011-05-01'").fetchone()[0],0)

    def test_shifted_menu_placebo_precedes_activation_and_has_no_real_break(self):
        self.assertGreater(self.db.execute('SELECT count(*) FROM retail_v2_placebo_pairs').fetchone()[0],0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM retail_v2_placebo_pairs WHERE active_month>=donor_month OR inactive_month>=donor_month').fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM retail_v2_placebo_pairs WHERE active_month=DATE '2011-05-01' OR inactive_month=DATE '2011-05-01'").fetchone()[0],0)

    def test_static_pack_preferences_cancel_and_heldout_prices_are_measured(self):
        self.assertEqual(self.db.execute('SELECT max(abs(difference)) FROM retail_v2_contrasts').fetchone()[0],0)
        self.assertTrue((self.folder/'price_validation_by_buyer.csv').exists())
        self.assertTrue((self.folder/'cohort_counts.csv').exists())

    def test_an_ignored_bulk_price_gradient_cannot_be_an_inactive_control(self):
        self.db.execute('BEGIN TRANSACTION')
        try:
            self.db.execute("UPDATE retail_v2_lines SET price_paid=8 WHERE month=DATE '2011-04-01' AND quantity>=12")
            with tempfile.TemporaryDirectory(dir=ROOT/'results') as destination,patch('phase3_retail.load_menus'):
                compile_contrasts(self.db,Path(destination))
                self.assertEqual(self.db.execute("SELECT count(*) FROM retail_v2_pairs WHERE transition='entry'").fetchone()[0],0)
                self.assertGreater(self.db.execute("SELECT count(*) FROM retail_v2_candidates WHERE eligibility='UNMODELED_LOCAL_PRICE_GRADIENT'").fetchone()[0],0)
        finally:self.db.execute('ROLLBACK')


if __name__=='__main__':unittest.main()
