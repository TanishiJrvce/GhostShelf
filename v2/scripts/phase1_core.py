"""Shared, CPU-only data build for X1-X12. Reads the completed Phase 0 tables."""
import csv
import json
import math
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps'))
import duckdb
OUT=ROOT/'results/p1'
P0=ROOT/'data/lines/restart'


def lit(value): return "'"+str(value).replace("'","''")+"'"


def connect(path=':memory:'):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'spill').mkdir(exist_ok=True)
    db=duckdb.connect(str(path))
    db.execute("SET memory_limit='2GB'")
    db.execute('SET threads=1')
    db.execute('SET preserve_insertion_order=false')
    db.execute('SET temp_directory='+lit(OUT/'spill'))
    return db


def rows(db,sql):
    result=db.execute(sql)
    keys=[c[0] for c in result.description]
    return [dict(zip(keys,r)) for r in result.fetchall()]


def save(db,filename,sql):
    path=OUT/filename
    temporary=path.with_suffix(path.suffix+'.pending')
    db.execute('COPY ('+sql+') TO '+lit(temporary)+' (FORMAT CSV, HEADER true)')
    temporary.replace(path)
    return filename


def write_csv(path,data,fields=None):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields or list(data[0]))
        writer.writeheader();writer.writerows(data)


def number(value,precision=3):
    return 'unavailable' if value is None or not math.isfinite(float(value)) else f'{value:.{precision}f}'


def finding(exhibit,title,text,claim,check,files):
    return dict(exhibit=exhibit,title=title,finding=text,claim_level=claim,boring_explanation_check=check,evidence=';'.join(files))


def plot(exhibit,title,xlabel,ylabel,series,reference_x=None):
    """Chart specification consumed by the bundled ReportLab plotting runtime."""
    cleaned=[]
    for label,points in series:
        points=[(float(x),float(y)) for x,y in points if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))]
        if points: cleaned.append(dict(label=str(label),points=sorted(points)))
    payload=dict(title=title,xlabel=xlabel,ylabel=ylabel,series=cleaned,reference_x=reference_x or [])
    (OUT/(exhibit+'_plot.json')).write_text(json.dumps(payload,indent=2),encoding='utf-8')


def load_inputs(db):
    manifest=json.loads((ROOT/'results/p0/restart/run_manifest.json').read_text(encoding='utf-8'))
    if not manifest['status'].startswith('PASS'): raise RuntimeError('A completed Phase 0 input is required.')
    for market in ('iowa','online_retail_ii','austin','amazon'):
        db.execute('CREATE OR REPLACE VIEW '+market+' AS SELECT * FROM read_parquet('+lit(P0/market/'verified.parquet')+')')
    db.execute('CREATE OR REPLACE VIEW raw_austin AS SELECT * FROM read_parquet('+lit(ROOT/'data/interim/restart/austin/austin_po_2021plus_raw.parquet')+')')
    db.execute('CREATE OR REPLACE VIEW families AS SELECT family_id,product,try_cast(units_per_listing AS DOUBLE) AS units,title,category '
        'FROM read_csv('+lit(ROOT/'results/p0/restart/amazon_pack_families_audited.csv')+',header=true,all_varchar=true)')
    db.execute('CREATE OR REPLACE VIEW survey AS SELECT "Survey ResponseID" AS buyer,"Q-demos-income" AS income,'
        'try_cast(regexp_extract("Q-amazon-use-hh-size",\'[0-9]+\',0) AS INTEGER) AS hh_size '
        'FROM read_parquet('+lit(ROOT/'data/interim/restart/amazon/survey.parquet')+')')


def prepare(db):
    # Thin sufficient statistics are shared by exhibits; avoid repeated full-history scans.
    db.execute("CREATE OR REPLACE TABLE daily AS SELECT market,buyer,product,date,sum(quantity) AS q,sum(amount) AS amount,"
        'mode(pack_size) AS pack,count(*) AS lines FROM (SELECT market,buyer,product,date,quantity,amount,pack_size FROM iowa UNION ALL '
        'SELECT market,buyer,product,date,quantity,amount,pack_size FROM online_retail_ii) WHERE buyer IS NOT NULL GROUP BY 1,2,3,4')
    db.execute('CREATE OR REPLACE TABLE buyer_days AS SELECT market,buyer,date,row_number() OVER(PARTITION BY market,buyer ORDER BY date) AS cycle '
        'FROM (SELECT DISTINCT market,buyer,date FROM daily)')
    db.execute('CREATE OR REPLACE TABLE cycles AS SELECT d.market,d.buyer,d.product,d.date,d.q,b.cycle,'
        'lead(b.cycle) OVER(PARTITION BY d.market,d.buyer,d.product ORDER BY d.date)-b.cycle AS next_cycles,'
        'lead(d.date) OVER(PARTITION BY d.market,d.buyer,d.product ORDER BY d.date)-d.date AS next_days '
        'FROM daily d JOIN buyer_days b USING(market,buyer,date)')
    db.execute("CREATE OR REPLACE TABLE annual AS SELECT market,buyer,product,CASE WHEN market='iowa' THEN year(date) "
        "WHEN date<DATE '2011-12-01' THEN year(date+INTERVAL '1 month') END AS period,sum(q) AS usage,sum(q)/count(*) AS mean_order,"
        'count(*) AS order_days FROM daily GROUP BY 1,2,3,4')
    db.execute("CREATE OR REPLACE TABLE item_month AS SELECT market,product,mode(product_group) AS category,date_trunc('month',date)::DATE AS month,"
        'sum(quantity) AS units,count(*) AS lines,sum(quantity)/count(*) AS units_per_line,sum(amount)/sum(quantity) AS paid_price,'
        'CASE WHEN count(posted_price)>0 AND max(posted_price)-min(posted_price)<0.005 THEN min(posted_price) END AS posted_price,'
        'count(DISTINCT buyer) AS buyers FROM (SELECT * FROM iowa UNION ALL BY NAME SELECT * FROM online_retail_ii) GROUP BY 1,2,4')
    db.execute('CREATE OR REPLACE TABLE orders AS SELECT order_id,min(date) AS date,mode(buyer) AS buyer,mode(vendor) AS vendor,'
        'mode(channel) AS channel,sum(amount) AS amount,count(*) AS lines,list(DISTINCT product) AS products,'
        "CASE WHEN count(*)=1 THEN min(quantity) END AS quantity,CASE WHEN count(*)=1 THEN min(title) END AS title,"
        'CASE WHEN count(*)=1 THEN min(quantity_unit) END AS unit FROM austin GROUP BY 1')
    db.execute('CREATE OR REPLACE VIEW family_meta AS SELECT family_id,min(units) AS min_pack,max(units) AS max_pack FROM families GROUP BY 1')
    db.execute('CREATE OR REPLACE TABLE amazon_features AS SELECT a.buyer,a.product,a.date,a.quantity,a.price_paid,a.product_group,'
        'f.family_id,f.units AS pack_units,a.price_paid/nullif(f.units,0) AS item_price,m.min_pack,m.max_pack,s.income,s.hh_size,'
        "CASE WHEN s.income IS NULL OR try_cast(regexp_extract(replace(s.income,',',''),'[0-9]+',0) AS DOUBLE) IS NULL THEN 'Unknown' "
        "WHEN try_cast(regexp_extract(replace(s.income,',',''),'[0-9]+',0) AS DOUBLE)<50000 THEN 'Under $50k' "
        "WHEN try_cast(regexp_extract(replace(s.income,',',''),'[0-9]+',0) AS DOUBLE)<100000 THEN '$50k-$99k' ELSE '$100k+' END AS income_group "
        'FROM amazon a LEFT JOIN families f USING(product) LEFT JOIN family_meta m USING(family_id) LEFT JOIN survey s USING(buyer)')
    # Observed posted prices only. Exclude the known rounded-money months for event construction.
    db.execute("CREATE OR REPLACE TABLE clean_pm AS SELECT * FROM item_month WHERE market='iowa' AND posted_price>0 "
        "AND month BETWEEN DATE '2025-07-01' AND DATE '2025-10-01'")
    db.execute("CREATE OR REPLACE TABLE events AS SELECT c.product,c.category,c.month AS event_month,c.posted_price/p.posted_price-1 AS price_change,"
        "CASE WHEN c.posted_price>p.posted_price THEN 'rise' ELSE 'cut' END AS direction "
        "FROM clean_pm c JOIN clean_pm p ON c.product=p.product AND c.month=p.month+INTERVAL '1 month' "
        "JOIN clean_pm n ON c.product=n.product AND n.month=c.month+INTERVAL '1 month' WHERE abs(c.posted_price-p.posted_price)>0.005")


def bootstrap_note():
    return 'Phase 1 is descriptive; buyer bootstrap, causal identification and formal placebos belong to the planned Phase 3 estimates.'
