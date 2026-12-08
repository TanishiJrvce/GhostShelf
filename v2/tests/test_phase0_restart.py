"""Independent invariants and adversarial title cases for the fresh audit.

Uses unittest (stdlib), so no test-framework download is required.
"""
import csv
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase0_restart import ROOT, OUT, LINES, INTERIM, MARKETS, connect, lit, q, read_csv
from phase0_packs import parse_pack, parse_pack_strict
import phase0_restart as audit
import phase0_evidence as evidence


class PackTests(unittest.TestCase):
    def test_capacity_inner_count_and_assortment_are_not_guessed(self):
        for title in ['2 Boxes BCW 500 Count Corrugated Cardboard Storage Box',
                      'Swanson Lutein Esters 6 mg 100 Sgels 3 Pack',
                      "Nature's Bounty Zinc 50 mg Caplets 100 ea (Pack of 2)",
                      'Organic India Tulsi Tea 18 Infusion Bags, 6 Pack',
                      'Corn Nuts Variety Pack 1 Oz Bags 36 Count',
                      'Gerber Unisex Baby 4-Pack Short Sleeve Onesies Bodysuits']:
            with self.subTest(title=title): self.assertIsNone(parse_pack_strict(title)[0])
        self.assertEqual(parse_pack_strict('Acme vanilla coffee 12 oz Pack of 6')[0],6)
    def test_title_traps(self):
        cases=[
            ('Acme coffee beans 12 oz bags',None),
            ('Acme organic coffee beans Pack of 6',6),
            ('Acme organic coffee beans 12-Pack',12),
            ('Acme organic coffee pods 24 Count',24),
            ('Acme organic coffee pods 24 ct',24),
            ('Acme organic coffee pods 12 Count (Pack of 2)',24),
            ('Acme organic coffee pods Pack of 2 12 Count',None),
            ('Acme organic coffee pods 12 Count 12 Count',None),
            ('Acme soap bottle 500 ml',None),
            ('Acme vitamin capsules 1000 mg',None),
            ('Acme batteries model CR2032',None),
            ('Acme drinking water 12 fl oz 6-Pack',6),
            ('Acme organic rice 2 lb Pack of 2',2),
            ('Acme wood planks 12 inches',None),
            ('Acme socks size 6-12',None),
            ('Acme light bulbs 60 watt 4-Pack',4),
            ('Acme disposable cups Pack of 0',None),
            ('Acme disposable cups Pack of 99999',None),
            ('Acme chewing gum sugar free 50 count (Pack of 3)',150),
            ('Acme coffee beans 12 oz (Pack of 6)',6),
        ]
        for title,expected in cases:
            with self.subTest(title=title): self.assertEqual(parse_pack(title)[0],expected)

    def test_size_and_flavor_preserved(self):
        self.assertNotEqual(parse_pack('Acme vanilla coffee 12 oz Pack of 6')[1],
                            parse_pack('Acme vanilla coffee 16 oz Pack of 6')[1])
        self.assertNotEqual(parse_pack('Acme vanilla coffee 12 oz Pack of 6')[1],
                            parse_pack('Acme hazelnut coffee 12 oz Pack of 6')[1])


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.db=connect()
    @classmethod
    def tearDownClass(cls): cls.db.close()

    def test_inventory_reconciles_to_parquet_and_manifest(self):
        rows=read_csv(OUT/'raw_inventory.csv')
        self.assertEqual(len({r['file'] for r in rows}),10)
        for r in rows:
            with self.subTest(source=r['file']+'::'+r['member']):
                self.assertEqual(r['sha256'],r['expected_sha256'])
                self.assertEqual(r['checksum_ok'],'MATCH')
                path=ROOT/r['interim']
                n=self.db.execute('SELECT count(*),count(DISTINCT _p0_row),min(_p0_row),max(_p0_row) FROM read_parquet('+lit(path)+')').fetchone()
                self.assertEqual(n,(int(r['rows']),int(r['rows']),1,int(r['rows'])))

    def test_csv_lexemes_survive_roundtrip(self):
        for name,delimiter in [('amazon/fields.csv',','),('amazon/survey.csv','\t'),('austin/austin_po_2021plus_raw.csv',',')]:
            with (ROOT/'data/raw'/name).open(encoding='utf-8-sig',newline='') as f:
                raw=list(csv.reader(f,delimiter=delimiter))
            p=INTERIM/name.replace('.csv','.parquet')
            copied=self.db.execute('SELECT * EXCLUDE(_p0_source,_p0_row) FROM read_parquet('+lit(p)+') ORDER BY _p0_row').fetchall()
            self.assertEqual([tuple(r) for r in raw[1:]],copied,name)

    def test_partition_ids_values_and_order_integrity(self):
        inventory=read_csv(OUT/'raw_inventory.csv')
        for market in MARKETS:
            with self.subTest(market=market):
                d=LINES/market
                self.db.execute('CREATE OR REPLACE VIEW v AS SELECT * FROM read_parquet('+lit(d/'verified.parquet')+')')
                self.db.execute('CREATE OR REPLACE VIEW s AS SELECT * FROM read_parquet('+lit(d/'set_aside.parquet')+')')
                raw=sum(int(r['rows']) for r in inventory if r['market']==market and (market!='amazon' or r['file'].endswith('amazon-purchases.csv')))
                n=self.db.execute('SELECT count(*),count(DISTINCT line_id) FROM (SELECT line_id FROM v UNION ALL SELECT line_id FROM s)').fetchone()
                self.assertEqual(n,(raw,raw))
                self.assertEqual(self.db.execute("SELECT count(*) FROM v WHERE disposition<>'purchase' OR date IS NULL OR amount<=0 OR NOT isfinite(amount)").fetchone()[0],0)
                self.assertEqual(self.db.execute("SELECT count(*) FROM v WHERE source_repeat_count<1 OR (source_repeat_count>1)<>contains(flags,'within_source_repeat_candidate')").fetchone()[0],0)
                if market!='austin':
                    self.assertEqual(self.db.execute('SELECT count(*) FROM v WHERE quantity IS NULL OR quantity<=0 OR price_paid IS NULL OR price_paid<=0 OR NOT isfinite(quantity) OR NOT isfinite(price_paid)').fetchone()[0],0)
                else:
                    self.assertEqual(self.db.execute('SELECT count(*) FROM v WHERE (quantity IS NOT NULL AND quantity<=0) OR (price_paid IS NOT NULL AND price_paid<=0)').fetchone()[0],0)
                conflicts=self.db.execute('SELECT count(*) FROM (SELECT order_id FROM v WHERE order_id IS NOT NULL GROUP BY 1 HAVING count(DISTINCT buyer)>1 OR count(DISTINCT date)>1)').fetchone()[0]
                self.assertEqual(conflicts,0)
                if market=='amazon': self.assertEqual(self.db.execute('SELECT count(order_id) FROM v').fetchone()[0],0)

    def test_every_field_profiled(self):
        schemas=read_csv(OUT/'raw_columns.csv')
        for market in MARKETS:
            expected={r['column'] for r in schemas if r['market']==market}
            files=list(OUT.glob(market+'*_fields.csv'))
            observed={r['column'] for p in files for r in read_csv(p)}
            self.assertEqual(expected,observed)

    def test_monthly_profiles_reconcile_to_whole_file_profiles(self):
        for path in OUT.glob('*_fields.csv'):
            if path.name=='unconfirmed_fields.csv': continue
            monthly=read_csv(path.with_name(path.name.replace('_fields.csv','_monthly.csv')))
            for field in read_csv(path):
                slices=[r for r in monthly if r['column']==field['column']]
                with self.subTest(table=path.name,column=field['column']):
                    for statistic in ('rows','missing','parse_failures','zeros','negatives'):
                        if field[statistic]!='':
                            self.assertEqual(sum(int(r[statistic]) for r in slices),int(field[statistic]))
                    self.assertAlmostEqual(float(field['missing_share']),int(field['missing'])/int(field['rows']),places=12)


class PipelineFixtureTests(unittest.TestCase):
    def test_market_semantics_and_downstream_reports_on_small_histories(self):
        """Exercise the entire normalization/facts path before another full-data run.

        This fixture distinguishes legitimate repeated lines, export copies,
        returns, unobserved guests/orders, zero placeholders and order conflicts.
        """
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as temp:
            base=Path(temp)
            with patch.multiple(audit,ROOT=base,OUT=base/'results',INTERIM=base/'interim',LINES=base/'lines'):
                db=audit.connect()
                def save(market,name,columns,rows):
                    additions=({'iowa':['bottle_volume_ml','state_bottle_cost','sales_liters','sales_gallons'],
                                'austin':['master_agreement']}).get(market,[])
                    rows=[row[:-2]+['']*len(additions)+row[-2:] for row in rows]
                    columns=columns+additions
                    path=base/'interim'/market/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True)
                    db.execute('CREATE OR REPLACE TEMP TABLE fixture('+','.join(q(c)+' VARCHAR' for c in columns)+',_p0_source VARCHAR,_p0_row BIGINT)')
                    db.executemany('INSERT INTO fixture VALUES ('+','.join('?' for _ in range(len(columns)+2))+')',rows)
                    audit.export(db,'SELECT * FROM fixture',path)
                c=['invoice_id','ordered_on','store_no','item_no','sales_bottles','sales_dollars','state_bottle_retail','pack','category_code','vendor_number','im_desc']
                rows=[]
                for year in range(2021,2026):
                    purchase=['INV1',f'{year}-01-04','store1','sku1','12','120','','12','g','v','item']
                    src=f'iowa/iowa{year}.zip::part1.csv'
                    rows += [purchase+[src,1],purchase+[src,2],purchase+[src.replace('part1','part2'),1]]
                    rows.append(['RINV1',f'{year}-01-05','store1','sku1','-1','-10','','12','g','v','item',src,3])
                save('iowa','fixture',c,rows)
                c=['award_date','purchase_order','commodity','quantity','unit_price','itm_tot_am','vendor_code','extended_description']
                save('austin','fixture',c,[
                    ['2021-01-04','PO1234a','group','0','0','100','vendor','amount only','austin/file.csv',1],
                    ['2021-01-04','CT1234b','group','1','100','100','vendor','conflict','austin/file.csv',2],
                    ['2021-01-05','CT1234b','group','1','100','100','vendor','conflict','austin/file.csv',3]])
                c=['Invoice','InvoiceDate','StockCode','Quantity','Price','Customer ID','Description','Country','Sheet']
                r=['489434','2010-12-01','12345','2','10','','product','UK']
                save('online_retail_ii','fixture',c,[r+['A','retail/file.parquet',1],r+['A','retail/file.parquet',2],r+['B','retail/file.parquet',3],
                    ['C489435','2010-12-01','12345','-2','10','buyer','product','UK','A','retail/file.parquet',4]])
                c=['Order Date','Survey ResponseID','ASIN/ISBN (Product Code)','Quantity','Purchase Price Per Unit','Category','Title']
                save('amazon','amazon-purchases',c,[['2021-01-04','hh1','asin1','1','10','food','Acme coffee pods 12 Count','amazon/file.csv',1],
                    ['2021-01-04','hh1','asin1','1','10','food','Acme coffee pods 12 Count','amazon/file.csv',2]])
                save('amazon','survey',['Survey ResponseID'],[['hh1','amazon/survey.csv',1]])
                db.close()
                audit.lines()
                db=audit.connect()
                def count(market): return db.execute('SELECT count(*) FROM read_parquet('+lit(base/'lines'/market/'verified.parquet')+')').fetchone()[0]
                self.assertEqual(count('iowa'),10)
                self.assertEqual(count('online_retail_ii'),2)
                self.assertEqual(count('amazon'),2)
                self.assertEqual(count('austin'),1)
                row=db.execute('SELECT quantity,price_paid,quantity_recorded,price_recorded,amount FROM read_parquet('+lit(base/'lines/austin/verified.parquet')+')').fetchone()
                self.assertEqual(row,(None,None,0,0,100))
                for market,expected in [('iowa',10),('online_retail_ii',2),('amazon',2),('austin',0)]:
                    n=db.execute("SELECT count(*) FROM read_parquet("+lit(base/'lines'/market/'verified.parquet')+") WHERE source_repeat_count=2 AND contains(flags,'within_source_repeat_candidate')").fetchone()[0]
                    self.assertEqual(n,expected,market)
                db.close()
                audit.facts()
                self.assertTrue((base/'results/plan_facts.csv').exists())
                with patch.object(evidence,'OUT',base/'results'):
                    evidence.main()
                self.assertTrue((base/'results/evidence_checks.csv').exists())


if __name__=='__main__': unittest.main(verbosity=2)
