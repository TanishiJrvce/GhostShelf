"""Representative CPU paths: missing identity, packs, ties, sparse quantities and censoring."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase2_data as p2
from phase2_detector import scan_amounts
from phase2_runtime import peak_mb


class EntityCycleFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=p2.connect()
        cls.db.execute('''CREATE TABLE source_lines(market VARCHAR,line_id VARCHAR,order_id VARCHAR,
            order_kind VARCHAR,date DATE,buyer VARCHAR,product VARCHAR,quantity DOUBLE,price_paid DOUBLE,
            amount DOUBLE,posted_price DOUBLE,pack_size DOUBLE,vendor VARCHAR,title VARCHAR,quantity_unit VARCHAR,
            product_group VARCHAR,currency VARCHAR,channel VARCHAR)''')
        rows=[('iowa','i1','s:2024-01-01','store_day_proxy','2024-01-01','s','A',12,10,120,10,12,'v','A','bottle','spirits','USD','state'),
              ('iowa','i2','s:2025-01-01','store_day_proxy','2025-01-01','s','A',24,10,240,10,12,'v','A','bottle','spirits','USD','state'),
              ('iowa','i3','s:2025-01-08','store_day_proxy','2025-01-08','s','B',12,10,120,10,12,'v','B','bottle','spirits','USD','state'),
              ('iowa','i4','s:2025-01-15','store_day_proxy','2025-01-15','s','A',12,10,120,10,12,'v','A','bottle','spirits','USD','state'),
              ('online_retail_ii','r1','G1','recorded_invoice','2010-01-01',None,'R',1,2,2,None,None,None,'R','item',None,'GBP','unidentified_customer'),
              ('online_retail_ii','r2','G2','recorded_invoice','2010-01-08',None,'R',1,2,2,None,None,None,'R','item',None,'GBP','unidentified_customer'),
              ('online_retail_ii','r3','K1','recorded_invoice','2010-01-01','known','R',1,2,2,None,None,None,'R','item',None,'GBP','identified_customer'),
              ('online_retail_ii','r4','K2','recorded_invoice','2010-01-01','known','R',2,2,4,None,None,None,'R','item',None,'GBP','identified_customer'),
              ('amazon','a1',None,None,'2020-01-01','hh','AS4',2,32,64,None,None,None,'soap4','listing_unit','soap','USD','amazon'),
              ('austin','u1','PO1','recorded_order','2025-01-01',None,'commodity',None,None,3000,None,None,'v','widget','EA','goods','USD','PO')]
        cls.db.executemany('INSERT INTO source_lines VALUES ('+','.join('?' for _ in rows[0])+')',rows)
        cls.db.execute("CREATE TABLE families AS SELECT 'AS4' AS product,'F1' AS family_id,4.0 AS pack_units")
        p2.build_entities(cls.db);p2.build_menu_cells(cls.db);p2.build_cycles(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        print('Entity/cycle CPU fixture peak working set MB:',peak_mb(),flush=True)

    def test_every_line_maps_once(self):
        checks=p2.validate_entities(self.db)
        self.assertEqual(sum(x['lines'] for x in checks),10)
        self.assertTrue(all(x['unmapped']==0 for x in checks))

    def test_unknown_people_are_not_invented(self):
        self.assertEqual(self.db.execute("SELECT count(DISTINCT buyer_key) FROM mapped WHERE market='online_retail_ii' AND NOT buyer_observed").fetchone()[0],2)

    def test_real_occasion_gap_and_prior_usage(self):
        row=self.db.execute("SELECT gap_to_next_days,gap_to_next_occasions,prior_calendar_year_units,left_censored,right_censored FROM cycles WHERE market='iowa' AND model_product='iowa:product:A' AND date=DATE '2025-01-01'").fetchone()
        self.assertEqual(row,(14,2,12.0,False,False))
        self.assertGreater(self.db.execute('SELECT count(*) FROM cycles WHERE right_censored AND gap_to_next_days IS NULL').fetchone()[0],0)

    def test_pack_contents_and_same_day_ties(self):
        self.assertEqual(self.db.execute("SELECT quantity,unit FROM cycles WHERE market='amazon'").fetchone(),(8.0,'audited_physical_items'))
        self.assertEqual(self.db.execute("SELECT quantity,source_orders FROM cycles WHERE market='online_retail_ii' AND buyer_observed").fetchone(),(3.0,2))

    def test_amount_only_units_stay_missing(self):
        self.assertEqual(self.db.execute("SELECT quantity,quantity_incomplete FROM cycles WHERE market='austin'").fetchone(),(None,True))

    def test_blind_detector_finds_generated_edge(self):
        # Synthetic edge deliberately unrelated to any legal threshold.
        import random
        random.seed(22)
        amounts=[random.uniform(100,7310) for _ in range(12000)]
        found=scan_amounts(amounts)
        self.assertTrue(any(r['kind']=='downward_edge' and abs(r['amount']/7310-1)<.1 for r in found))


if __name__=='__main__':unittest.main()
