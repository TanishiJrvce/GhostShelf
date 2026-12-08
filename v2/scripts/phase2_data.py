"""Fresh Phase 2 entity and sequence build from the completed Phase 0 ledger."""
import csv
import json
import sys
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
import duckdb

MARKETS = ('iowa', 'online_retail_ii', 'amazon', 'austin')
DATA = ROOT / 'data/processed/phase2'
OUT = ROOT / 'results/p2'


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def records(db, sql):
    result = db.execute(sql)
    return [dict(zip([c[0] for c in result.description], row)) for row in result.fetchall()]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def export(db, path, query, parquet=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    options = 'FORMAT PARQUET, COMPRESSION ZSTD' if parquet else 'FORMAT CSV, HEADER true'
    db.execute('COPY (' + query + ') TO ' + literal(pending) + ' (' + options + ')')
    pending.replace(path)


def connect(path=':memory:', spill=None):
    db = duckdb.connect(str(path))
    db.execute("SET memory_limit='2GB'")
    db.execute('SET threads=1')
    db.execute('SET preserve_insertion_order=false')
    if spill:
        Path(spill).mkdir(parents=True, exist_ok=True)
        db.execute('SET temp_directory=' + literal(spill))
    return db


def inputs(db):
    for phase, path in ((0, ROOT/'results/p0/restart/run_manifest.json'), (1, ROOT/'results/p1/run_manifest.json')):
        if not json.loads(path.read_text())['status'].startswith('PASS'):
            raise RuntimeError(f'Phase {phase} is not complete.')
    for market in MARKETS:
        db.execute('CREATE OR REPLACE VIEW '+market+' AS SELECT * FROM read_parquet('+
                   literal(ROOT/'data/lines/restart'/market/'verified.parquet')+')')
    db.execute('CREATE OR REPLACE VIEW source_lines AS '+
               ' UNION ALL BY NAME '.join('SELECT * FROM '+m for m in MARKETS))
    db.execute('CREATE OR REPLACE VIEW families AS SELECT family_id,product,try_cast(units_per_listing AS DOUBLE) AS pack_units '
               'FROM read_csv('+literal(ROOT/'results/p0/restart/amazon_pack_families_audited.csv')+',header=true,all_varchar=true)')


def build_entities(db):
    # Missing identities are represented per recorded order, never pooled as a person.
    db.execute("""CREATE OR REPLACE TABLE mapped AS
        SELECT s.*, buyer IS NOT NULL AS buyer_observed,
        market||':'||CASE WHEN buyer IS NOT NULL THEN 'buyer:'||buyer
            ELSE 'unidentified_order:'||coalesce(order_id,line_id) END AS buyer_key,
        market||':order:'||coalesce(order_id,buyer||':'||cast(date AS VARCHAR)) AS order_key,
        CASE WHEN market='amazon' THEN 'observed_purchase_day_proxy' ELSE order_kind END AS entity_order_kind,
        market||':product:'||s.product AS product_key,
        CASE WHEN market='austin' THEN market||':item:'||md5(concat_ws('|',s.product,coalesce(vendor,''),
             coalesce(title,''),coalesce(quantity_unit,''))) ELSE market||':product:'||s.product END AS product_line_key,
        CASE WHEN market='amazon' AND f.family_id IS NOT NULL THEN 'amazon:family:'||f.family_id
             WHEN market='austin' THEN market||':item:'||md5(concat_ws('|',s.product,coalesce(vendor,''),
             coalesce(title,''),coalesce(quantity_unit,''))) ELSE market||':product:'||s.product END AS model_product,
        f.family_id,f.pack_units,
        CASE WHEN market='amazon' AND f.family_id IS NOT NULL THEN quantity*f.pack_units ELSE quantity END AS model_quantity,
        CASE WHEN market='amazon' AND f.family_id IS NOT NULL THEN 'audited_physical_items'
             ELSE quantity_unit END AS model_unit,
        CASE WHEN market='iowa' THEN 'state_wholesale'
             WHEN market='online_retail_ii' THEN coalesce(channel,'unobserved_customer_group')
             WHEN market='amazon' THEN 'observed_panel_listings' ELSE coalesce(channel,'unknown') END AS menu_list,
        date_trunc('month',date)::DATE AS menu_month
        FROM source_lines s LEFT JOIN families f ON s.product=f.product AND s.market='amazon'""")
    db.execute("""CREATE OR REPLACE TABLE line_entities AS SELECT market,line_id,buyer_key,order_key,product_key,
        product_line_key,model_product,buyer_observed,entity_order_kind FROM mapped""")
    db.execute("""CREATE OR REPLACE TABLE orders AS SELECT market,order_key,min(order_id) AS source_order_id,
        min(buyer_key) AS buyer_key,min(date) AS date,mode(entity_order_kind) AS order_kind,
        bool_and(buyer_observed) AS buyer_observed,sum(amount) AS amount,count(*) AS lines,
        count(DISTINCT product_key) AS products,mode(currency) AS currency,mode(channel) AS channel,
        count(DISTINCT buyer_key) AS buyer_keys,count(DISTINCT date) AS dates FROM mapped GROUP BY 1,2""")
    db.execute("""CREATE OR REPLACE TABLE buyers AS SELECT market,buyer_key,min(buyer) AS source_buyer,
        bool_and(buyer_observed) AS buyer_observed,min(date) AS first_purchase,max(date) AS last_purchase,
        count(*) AS lines,count(DISTINCT order_key) AS orders,count(DISTINCT date) AS purchase_days,
        sum(amount) AS recorded_purchase_value,mode(currency) AS currency,
        CASE WHEN market='austin' THEN min(buyer) END AS qualified_department_code
        FROM mapped GROUP BY 1,2""")
    db.execute("""CREATE OR REPLACE TABLE buyer_years AS SELECT market,buyer_key,year(date) AS year,
        sum(amount) AS recorded_purchase_value,sum(model_quantity) AS recorded_units,
        count(DISTINCT order_key) AS orders,count(DISTINCT date) AS purchase_days
        FROM mapped GROUP BY 1,2,3""")
    db.execute("""CREATE OR REPLACE TABLE products AS SELECT market,product_key,min(product) AS source_product,
        mode(title) AS representative_title,count(DISTINCT title) AS observed_titles,mode(product_group) AS product_group,
        mode(quantity_unit) AS source_unit,mode(pack_size) AS case_size,count(DISTINCT pack_size) AS case_sizes,
        min(date) AS first_purchase,max(date) AS last_purchase,count(*) AS lines,
        min(family_id) AS audited_family,min(pack_units) AS audited_pack_units FROM mapped GROUP BY 1,2""")
    db.execute("""CREATE OR REPLACE TABLE product_lines AS SELECT market,product_line_key,min(product_key) AS product_key,
        min(model_product) AS model_product,mode(title) AS representative_title,mode(quantity_unit) AS source_unit,
        mode(vendor) AS vendor,count(*) AS lines FROM mapped GROUP BY 1,2""")
    db.execute("""CREATE OR REPLACE TABLE model_products AS SELECT market,model_product,mode(model_unit) AS unit,
        count(DISTINCT product_key) AS source_products,count(*) AS lines,
        CASE WHEN market='amazon' AND count(family_id)>0 THEN 'audited_pack_family'
             WHEN market='austin' THEN 'vendor_description_unit_commodity' ELSE 'source_product' END AS definition
        FROM mapped GROUP BY 1,2""")


def add_attributes(db):
    # Source attributes are separate dated records, avoiding a fictitious constant store location.
    glob = ROOT/'data/interim/restart/iowa/*.parquet'
    schema = db.execute('DESCRIBE SELECT * FROM read_parquet('+literal(glob)+',union_by_name=true)').fetchall()
    cols = {r[0] for r in schema}
    # Phase 0 retains the export's different column names; JSON lets absent names stay absent.
    def source(*names):
        available = ['nullif(trim(cast("'+n+'" AS VARCHAR)),\'\')' for n in names if n in cols]
        return 'coalesce('+','.join(available)+')' if len(available)>1 else available[0] if available else 'NULL::VARCHAR'
    buyer = source('store_no','Store Number')
    date = source('ordered_on','Date')
    fields = dict(store_name=source('store_name','Store Name'),address=source('store_address','Address'),
                  city=source('store_city','City'),zip_code=source('store_zip_code','Zip Code'),
                  county=source('county_name','County'))
    db.execute('CREATE OR REPLACE TABLE iowa_locations AS SELECT \'iowa:buyer:\'||'+buyer+' AS buyer_key,'+
        ','.join(expr+' AS '+name for name,expr in fields.items())+',min(coalesce(try_cast('+date+
        ' AS DATE),cast(try_strptime('+date+",'%m/%d/%Y') AS DATE))) AS first_recorded_date,max(coalesce(try_cast("+
        date+' AS DATE),cast(try_strptime('+date+",'%m/%d/%Y') AS DATE))) AS last_recorded_date FROM read_parquet("+
        literal(glob)+',union_by_name=true) GROUP BY ALL')
    db.execute('CREATE OR REPLACE TABLE amazon_attributes AS SELECT \'amazon:buyer:\'||"Survey ResponseID" AS buyer_key,'
        '"Q-demos-income" AS recorded_income,"Q-amazon-use-hh-size" AS recorded_household_size,'
        '"Q-demos-state" AS recorded_state,"Q-small-biz-use" AS small_business_use '
        'FROM read_parquet('+literal(ROOT/'data/interim/restart/amazon/survey.parquet')+')')


def build_menu_cells(db):
    # Duplicate price/quantity observations are sufficient statistics, not deleted purchases.
    db.execute("""CREATE OR REPLACE TABLE menu_cells AS SELECT market,model_product AS product,menu_month AS month,
        menu_list,mode(product_group) AS product_group,
        CASE WHEN market='amazon' THEN pack_units ELSE quantity END AS q,
        CASE WHEN market='amazon' THEN price_paid/pack_units ELSE price_paid END AS unit_price,
        CASE WHEN market='iowa' AND date>=DATE '2025-11-01' THEN 0.5/quantity
             WHEN market='iowa' THEN 0.005/quantity ELSE 0.005 END AS price_resolution,
        count(*) AS n,count(DISTINCT buyer_key) AS buyers,min(date) AS first_date,max(date) AS last_date
        FROM mapped WHERE market IN ('iowa','online_retail_ii') OR (market='amazon' AND family_id IS NOT NULL)
        GROUP BY 1,2,3,4,6,7,8""")
    db.execute("""CREATE OR REPLACE TABLE menu_coverage AS SELECT market,count(*) AS purchase_lines,
        count(*) FILTER(WHERE market IN ('iowa','online_retail_ii') OR (market='amazon' AND family_id IS NOT NULL)) AS menu_eligible_lines,
        count(*) FILTER(WHERE family_id IS NOT NULL) AS audited_family_lines,
        CASE WHEN market='austin' THEN 'Compliance costs are not recorded unit prices; separate detector.'
             WHEN market='amazon' THEN 'Only reviewed eligible pack families; all other listings remain in entities and cycles.'
             ELSE 'All positive-price verified purchase lines.' END AS scope FROM mapped GROUP BY 1""")


def build_cycles(db):
    # A day is the identifiable shared basket opportunity. Multiple invoices on that day stay counted.
    db.execute("""CREATE OR REPLACE TABLE occasions AS SELECT market,buyer_key,date,
        row_number() OVER(PARTITION BY market,buyer_key ORDER BY date) AS occasion,
        count(DISTINCT order_key) AS source_orders FROM mapped GROUP BY 1,2,3""")
    n=db.execute('SELECT count(*) FROM mapped').fetchone()[0]
    width=db.execute('SELECT avg(length(buyer_key)+length(model_product)+length(order_key)+length(menu_list)) '
        'FROM (SELECT * FROM mapped LIMIT 4096)').fetchone()[0] or 0
    # Buyer histories are independent. Three concurrent row representations plus
    # fixed values/hash state estimate the workspace; each partition targets a
    # quarter of the database budget, rather than trusting its unmanaged windows.
    target=512*1024**2
    partitions=max(1,math.ceil(n*3*(width+192)/target))
    base=ROOT/'data/interim/phase2'/('buyer_sequences_'+str(time.time_ns()))
    if partitions>1:
        base.mkdir(parents=True,exist_ok=False)
        db.execute("COPY (SELECT market,buyer_key,model_product,date,menu_month,menu_list,model_quantity,amount,model_unit,"
            'order_key,buyer_observed,hash(buyer_key)%'+str(partitions)+' AS buyer_partition FROM mapped) TO '+literal(base)+
            ' (FORMAT PARQUET,COMPRESSION ZSTD,PARTITION_BY(buyer_partition),ROW_GROUP_SIZE 16384)')
    for part in range(partitions):
        source='mapped' if partitions==1 else 'read_parquet('+literal(base/('buyer_partition='+str(part))/'*.parquet')+')'
        db.execute("""CREATE OR REPLACE TEMP VIEW sequence_input AS SELECT * FROM """+source)
        # min() chooses a reproducible representative when list/unit multiplicity is flagged;
        # it does not allocate a frequency map for millions of almost-singleton groups.
        db.execute("""CREATE OR REPLACE TABLE cycle_days AS SELECT market,buyer_key,model_product,date,
        min(menu_month) AS month,min(menu_list) AS menu_list,count(DISTINCT menu_list) AS observed_lists,
        sum(model_quantity) AS quantity,sum(amount) AS amount,min(model_unit) AS unit,count(*) AS lines,
        count(DISTINCT order_key) AS source_orders,bool_and(buyer_observed) AS buyer_observed,
        count(*) FILTER(WHERE model_quantity IS NULL) AS missing_quantity_lines FROM sequence_input GROUP BY 1,2,3,4""")
        db.execute("""CREATE OR REPLACE TABLE cycle_years AS SELECT market,buyer_key,model_product,year(date) AS year,
        sum(quantity) AS units,count(*) AS purchase_days,sum(missing_quantity_lines) AS missing_quantity_lines
        FROM cycle_days GROUP BY 1,2,3,4""")
        query="""WITH sequenced AS (
        SELECT d.*,o.occasion,o.source_orders AS buyer_orders_on_day,
        lag(d.date) OVER w AS previous_date,lead(d.date) OVER w AS next_date,
        lead(o.occasion) OVER w-o.occasion AS gap_to_next_occasions,
        row_number() OVER w=1 AS left_censored,lead(d.date) OVER w IS NULL AS right_censored
        FROM cycle_days d JOIN occasions o USING(market,buyer_key,date)
        WINDOW w AS (PARTITION BY market,buyer_key,model_product ORDER BY date))
        SELECT s.*,next_date-date AS gap_to_next_days,
        y.units AS prior_calendar_year_units,y.purchase_days AS prior_calendar_year_purchase_days,
        y.units/(CASE WHEN (year(date)-1)%4=0 AND ((year(date)-1)%100<>0 OR (year(date)-1)%400=0) THEN 366.0 ELSE 365.0 END/7)
            AS prior_calendar_year_units_per_week,
        y.missing_quantity_lines AS prior_missing_quantity_lines,
        CASE WHEN s.market='online_retail_ii' AND year(s.date)=2010 THEN 'PARTIAL_2009_OBSERVATION_WINDOW'
             WHEN y.units IS NULL THEN 'NO_PRIOR_YEAR_PRODUCT_PURCHASE_OBSERVED' ELSE 'OBSERVED_PRIOR_CALENDAR_YEAR' END AS prior_usage_status,
        s.quantity IS NULL OR s.missing_quantity_lines>0 AS quantity_incomplete,
        'buyer_purchase_day_proxy' AS occasion_definition,
        md5(concat_ws('|',s.market,s.model_product,cast(s.month AS VARCHAR),s.menu_list)) AS schedule_key
        FROM sequenced s LEFT JOIN cycle_years y ON s.market=y.market AND s.buyer_key=y.buyer_key
            AND s.model_product=y.model_product AND year(s.date)=y.year+1"""
        db.execute(('CREATE OR REPLACE TABLE cycles AS ' if part==0 else 'INSERT INTO cycles ')+query)
        print(json.dumps(dict(sequence_partition=part+1,partitions=partitions)),flush=True)
    return dict(partitions=partitions,target_partition_workspace_mb=512,estimated_bytes_per_row=3*(width+192),
        partition_source=str(base) if partitions>1 else 'small in-memory fixture')


def validate_entities(db):
    checks = records(db,"""SELECT m.market,count(*) AS lines,
        count(*) FILTER(WHERE o.order_key IS NULL OR b.buyer_key IS NULL OR p.product_key IS NULL OR pl.product_line_key IS NULL) AS unmapped,
        count(*) FILTER(WHERE o.buyer_keys<>1 OR o.dates<>1) AS conflicting_order_lines,
        count(*) FILTER(WHERE NOT m.buyer_observed) AS unidentified_buyer_lines
        FROM mapped m LEFT JOIN orders o ON m.market=o.market AND m.order_key=o.order_key
        LEFT JOIN buyers b ON m.market=b.market AND m.buyer_key=b.buyer_key
        LEFT JOIN products p ON m.market=p.market AND m.product_key=p.product_key
        LEFT JOIN product_lines pl ON m.market=pl.market AND m.product_line_key=pl.product_line_key GROUP BY m.market""")
    if any(r['unmapped'] or r['conflicting_order_lines'] for r in checks):
        raise RuntimeError('Entity mapping failed: '+str(checks))
    if db.execute('SELECT count(*)-count(DISTINCT line_id) FROM line_entities').fetchone()[0]:
        raise RuntimeError('Entity link multiplicity changed line counts.')
    return checks


def export_data(db, folder=DATA):
    for table in ('line_entities','orders','buyers','buyer_years','products','product_lines','model_products',
                  'iowa_locations','amazon_attributes','occasions','cycles'):
        export(db,Path(folder)/(table+'.parquet'),'SELECT * FROM '+table)
