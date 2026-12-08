"""Phase 3 sufficient statistics. Frozen menus are inputs, never refitted to outcomes."""
import json
from pathlib import Path
from phase2_data import ROOT,connect,literal,records,export,dump
from phase2_schedule import FrozenMenus

OUT=ROOT/'results/p3'
WORK=ROOT/'data/processed/phase3'
P2=ROOT/'data/processed/phase2'


def save(db,name,sql):
    export(db,OUT/name,sql,False)


def inputs(db):
    if json.loads((ROOT/'results/p2/run_manifest.json').read_text())['status']!='PASS':
        raise RuntimeError('Phase 2 is not PASS.')
    FrozenMenus(db,ROOT/'results/p2/frozen_menu.json')
    db.execute('CREATE OR REPLACE VIEW schedules AS SELECT * FROM frozen_schedules')
    for name in ('orders','buyers','cycles','occasions'):
        db.execute('CREATE OR REPLACE VIEW '+name+' AS SELECT * FROM read_parquet('+literal(P2/(name+'.parquet'))+')')
    for market in ('iowa','online_retail_ii','austin','amazon'):
        db.execute('CREATE OR REPLACE VIEW '+market+' AS SELECT * FROM read_parquet('+
            literal(ROOT/'data/lines/restart'/market/'verified.parquet')+')')
    db.execute('CREATE OR REPLACE TABLE buyer_codes AS SELECT market,buyer_key,buyer_observed,'
        'row_number() OVER(PARTITION BY market ORDER BY buyer_key)-1 AS b FROM buyers')
    save(db,'buyer_clusters.csv','SELECT market,count(*) AS clusters,count(*) FILTER(WHERE NOT buyer_observed) AS order_scoped_unknown_clusters FROM buyer_codes GROUP BY 1')


def bunching(db):
    designs=[]
    def add(**kwargs):
        kwargs['d']=len(designs);designs.append(kwargs);return kwargs['d']
    # Relative bins use a half-threshold window; window sensitivities are fitted too.
    for window in (.3,.5,.7):
        for kind in ('all_units','incremental'):
            for placebo in (False,True):
                add(market='online_retail_ii',name='retail_'+kind+('_shuffled' if placebo else ''),
                    kind='tier',channel=kind,period='all',threshold=1.,window=window,bins=21,placebo=placebo,
                    primary=window==.5,width=window/10)
    packs=records(db,'SELECT DISTINCT pack_size FROM iowa WHERE pack_size>0 AND pack_size=floor(pack_size) ORDER BY 1')
    for row in packs:
        pack=row['pack_size'];half=int(pack//2)
        add(market='iowa',name='case_'+str(int(pack)),kind='packaging',channel='state',period='all',threshold=pack,
            window=.5,bins=2*half+1,placebo=False,primary=True,width=1/pack)
    for window in (.3,.5,.7):
        for channel in ('PO','CT','DO'):
            for period in ('all','before_2025_09_01','from_2025_09_01'):
                for threshold in (3000,5000,50000,78000,100000,4000,10000):
                    add(market='austin',name=f'{channel}_{period}_{threshold}',kind='notch',channel=channel,period=period,
                        threshold=threshold,window=window,bins=20,placebo=threshold in (4000,10000),primary=window==.5,width=window/10)
    dump(OUT/'bunching_designs.json',designs)
    db.execute('CREATE OR REPLACE TABLE histograms(d INTEGER,b BIGINT,bin INTEGER,n DOUBLE)')
    # Same product/list, permuted month assignments. Flat and tiered months both enter.
    db.execute("""CREATE OR REPLACE TABLE menu_shuffle AS WITH eligible AS (
        SELECT *,count(*) OVER(PARTITION BY product,menu_list) AS months FROM schedules
        WHERE market='online_retail_ii' AND model<>'unresolved'),
        targets AS (SELECT *,row_number() OVER(PARTITION BY product,menu_list ORDER BY month) AS rank FROM eligible),
        donors AS (SELECT *,row_number() OVER(PARTITION BY product,menu_list ORDER BY hash(month,17031)) AS rank FROM eligible)
        SELECT t.product,t.menu_list,t.month,d.model,d.breaks FROM targets t JOIN donors d USING(product,menu_list,rank)
        WHERE t.months>1""")
    db.execute("""CREATE OR REPLACE TABLE retail_lines AS SELECT l.quantity,c.b,'online_retail_ii:product:'||l.product AS product,
        l.channel AS menu_list,date_trunc('month',l.date)::DATE::VARCHAR AS month FROM online_retail_ii l
        JOIN buyer_codes c ON c.market='online_retail_ii' AND c.buyer_key='online_retail_ii:'||
            CASE WHEN l.buyer IS NOT NULL THEN 'buyer:'||l.buyer ELSE 'unidentified_order:'||coalesce(l.order_id,l.line_id) END""")
    for design in designs:
        idx=design['d'];win=design['window'];width=design['width']
        if design['market']=='online_retail_ii':
            table='menu_shuffle' if design['placebo'] else 'schedules'
            query=f"""SELECT {idx},r.b,cast(floor((r.quantity/t.breakpoint-1)/{width}+.5) AS INTEGER)+10 AS bin,count(*)::DOUBLE
                FROM retail_lines r JOIN {table} s ON r.product=s.product AND r.menu_list=s.menu_list AND r.month=cast(s.month AS VARCHAR)
                CROSS JOIN unnest(s.breaks) AS t(breakpoint) WHERE s.model={literal(design['channel'])}
                AND abs(r.quantity/t.breakpoint-1)<={win+width*.5} GROUP BY 2,3"""
        elif design['market']=='iowa':
            half=(design['bins']-1)//2
            query=f"""SELECT {idx},c.b,cast(round(l.quantity-{design['threshold']}) AS INTEGER)+{half} AS bin,count(*)::DOUBLE
                FROM iowa l JOIN buyer_codes c ON c.market='iowa' AND c.buyer_key='iowa:buyer:'||l.buyer
                WHERE l.pack_size={design['threshold']} AND abs(l.quantity-{design['threshold']})<={half} GROUP BY 2,3"""
        else:
            threshold=design['threshold'];period=literal(design['period'])
            query=f"""SELECT {idx},c.b,cast(CASE WHEN abs(o.amount-{threshold})<1e-8 THEN -1
                ELSE floor((o.amount/{threshold}-1)/{width}) END AS INTEGER)+10 AS bin,count(*)::DOUBLE
                FROM orders o JOIN buyer_codes c USING(market,buyer_key) WHERE o.market='austin'
                AND o.channel={literal(design['channel'])} AND ({period}='all' OR CASE WHEN o.date<DATE '2025-09-01'
                THEN 'before_2025_09_01' ELSE 'from_2025_09_01' END={period})
                AND o.amount>={threshold*(1-win)} AND o.amount<{threshold*(1+win)} GROUP BY 2,3"""
        db.execute('INSERT INTO histograms '+query)
    # Floating boundaries are explicitly excluded and counted rather than indexing past the matrix.
    save(db,'histogram_boundary_counts.csv','SELECT h.d,sum(n) AS boundary_comparisons FROM histograms h JOIN read_json_auto('+
        literal(OUT/'bunching_designs.json')+') d USING(d) WHERE h.bin<0 OR h.bin>=d.bins GROUP BY 1')
    save(db,'histograms.csv','SELECT * FROM histograms ORDER BY d,b,bin')


def avoidance(db):
    db.execute("""CREATE OR REPLACE TABLE austin_orders AS SELECT l.order_id,min(l.date) AS date,min(o.buyer_key) AS buyer_key,
        min(l.vendor) AS vendor,min(l.channel) AS channel,sum(l.amount) AS amount,list(DISTINCT l.product) AS commodities,
        CASE WHEN count(*)=1 THEN min(l.quantity) END AS quantity,
        CASE WHEN count(*)=1 THEN min(l.price_paid) END AS unit_price,
        CASE WHEN count(*)=1 THEN min(l.title) END AS title,
        CASE WHEN count(*)=1 THEN min(l.quantity_unit) END AS unit
        FROM austin l JOIN orders o ON o.market='austin' AND o.source_order_id=l.order_id GROUP BY l.order_id""")
    db.execute("""CREATE OR REPLACE TABLE followups AS SELECT *,lead(date) OVER w AS next_date,lead(amount) OVER w AS next_amount,
        lead(channel) OVER w AS next_channel,lead(commodities) OVER w AS next_commodities,
        median(quantity) OVER(PARTITION BY buyer_key,vendor,title,unit,unit_price ORDER BY date
            RANGE BETWEEN INTERVAL '180 days' PRECEDING AND INTERVAL '1 day' PRECEDING) AS previous_quantity
        FROM austin_orders WINDOW w AS (PARTITION BY buyer_key,vendor ORDER BY date,order_id)""")
    db.execute("""CREATE OR REPLACE TABLE avoidance_counts AS SELECT t.threshold,o.channel,
        CASE WHEN o.date<DATE '2025-09-01' THEN 'before_2025_09_01' ELSE 'from_2025_09_01' END AS period,c.b,
        CASE WHEN o.vendor IS NOT NULL AND o.next_date-o.date BETWEEN 0 AND 7 AND list_has_any(o.commodities,o.next_commodities)
            AND o.next_channel='DO' THEN 'contract_followup_candidate'
        WHEN o.vendor IS NOT NULL AND o.next_date-o.date BETWEEN 0 AND 7 AND list_has_any(o.commodities,o.next_commodities)
            AND o.next_channel IN ('PO','CT') AND o.amount+o.next_amount>t.threshold THEN 'splitting_candidate'
        WHEN o.vendor IS NOT NULL AND o.title IS NOT NULL AND o.unit IS NOT NULL AND o.unit_price IS NOT NULL
            AND o.quantity<o.previous_quantity AND o.quantity>0 THEN 'shaving_candidate'
        ELSE 'unclassified_or_ordinary_recurring' END AS category,count(*) AS n
        FROM followups o CROSS JOIN (VALUES (3000),(5000),(50000),(78000),(100000),(4000),(10000)) t(threshold)
        JOIN buyer_codes c ON c.market='austin' AND c.buyer_key=o.buyer_key
        WHERE o.amount BETWEEN .9*t.threshold AND t.threshold GROUP BY 1,2,3,4,5""")
    save(db,'avoidance_counts.csv','SELECT * FROM avoidance_counts')


def inventory(db):
    for market in ('iowa','online_retail_ii'):
        period="year(date)" if market=='iowa' else "CASE WHEN date<DATE '2011-12-01' THEN year(date+INTERVAL '1 month') END"
        db.execute('CREATE OR REPLACE TABLE annual_'+market+' AS SELECT buyer_key,model_product,'+period+' AS period,'
            'sum(quantity) AS units,avg(quantity) AS mean_order,count(*) AS days FROM cycles '
            'WHERE market='+literal(market)+' AND quantity>0 GROUP BY 1,2,3')
        db.execute("CREATE OR REPLACE TABLE usage_"+market+" AS SELECT c.b,a.model_product,a.period,ln(a.mean_order) AS y,"
            "ln(p.units/(CASE WHEN p.period%4=0 AND (p.period%100<>0 OR p.period%400=0) THEN 366.0 ELSE 365.0 END/7)) AS x,"
            "ln(pp.units/(CASE WHEN pp.period%4=0 AND (pp.period%100<>0 OR pp.period%400=0) THEN 366.0 ELSE 365.0 END/7)) AS z,"
            "CASE WHEN p.days<=12 THEN 0 WHEN p.days<=26 THEN 1 WHEN p.days<=39 THEN 2 ELSE 3 END AS frequency "
            'FROM annual_'+market+' a JOIN annual_'+market+' p ON a.buyer_key=p.buyer_key AND a.model_product=p.model_product AND a.period=p.period+1 '
            'LEFT JOIN annual_'+market+' pp ON a.buyer_key=pp.buyer_key AND a.model_product=pp.model_product AND a.period=pp.period+2 '
            'JOIN buyer_codes c ON c.market='+literal(market)+' AND c.buyer_key=a.buyer_key WHERE a.period IS NOT NULL')
        save(db,'usage_'+market+'.csv',"SELECT b,dense_rank() OVER(ORDER BY model_product,period,frequency)-1 AS fe,frequency,x,y,coalesce(z,'NaN'::DOUBLE) AS z FROM usage_"+market)
        # Demeaning within buyer-product(/calendar month) is unchanged by a buyer's bootstrap multiplicity.
        pieces=[]
        for seasonal in (False,True):
            for gap in ('gap_to_next_days','gap_to_next_occasions'):
                group='buyer_key,model_product'+(',month(date)' if seasonal else '')
                pieces.append(f"""SELECT {int(seasonal)} AS seasonal,{literal(gap)} AS gap,b,
                    sum(sxx-sx*sx/n) AS sxx,sum(sxy-sx*sy/n) AS sxy,sum(n) AS n
                    FROM (SELECT c.b,count(*) AS n,sum(ln(quantity)) AS sy,sum(ln({gap})) AS sx,
                    sum(ln({gap})*ln({gap})) AS sxx,sum(ln({gap})*ln(quantity)) AS sxy
                    FROM cycles s JOIN buyer_codes c USING(market,buyer_key)
                    WHERE s.market={literal(market)} AND {gap}>0 AND quantity>0 GROUP BY c.b,{group}) r GROUP BY b""")
        save(db,'gap_'+market+'.csv',' UNION ALL '.join(pieces))
    # EOQ ratios use genuinely recorded clean-window prices and an earlier usage period.
    db.execute("""CREATE OR REPLACE TABLE switch_observations AS WITH prices AS (
        SELECT 'iowa:product:'||product AS model_product,median(posted_price) AS price,count(DISTINCT posted_price) AS prices
        FROM iowa WHERE date BETWEEN DATE '2025-07-01' AND DATE '2025-10-31' AND posted_price>0 GROUP BY 1),
        buyer_gaps AS (SELECT buyer_key,date,date-lag(date) OVER(PARTITION BY buyer_key ORDER BY date) AS gap FROM occasions
            WHERE market='iowa' AND date BETWEEN DATE '2025-07-01' AND DATE '2025-10-31'),
        buyer_exposure AS (SELECT buyer_key,count(*) AS trials,median(gap)/7.0 AS cycle_weeks FROM buyer_gaps GROUP BY 1),
        current AS (SELECT buyer_key,model_product,avg(quantity) AS mean_order,count(*) AS successes FROM cycles
            WHERE market='iowa' AND date BETWEEN DATE '2025-07-01' AND DATE '2025-10-31' GROUP BY 1,2)
        SELECT c.b,x.model_product,p.price,e.cycle_weeks,x.successes,e.trials,
            a.units/(366.0/7) AS prior_weekly_usage,a.days AS prior_days,x.mean_order,
            x.mean_order*x.mean_order*p.price/(2*a.units/(366.0/7)) AS eoq_k_over_h
        FROM current x JOIN annual_iowa a ON x.buyer_key=a.buyer_key AND x.model_product=a.model_product AND a.period=2024
        JOIN buyer_exposure e ON e.buyer_key=x.buyer_key JOIN prices p ON p.model_product=x.model_product
        JOIN buyer_codes c ON c.market='iowa' AND c.buyer_key=x.buyer_key
        WHERE p.prices=1 AND e.cycle_weeks>0 AND a.units>0 AND x.mean_order>0""")
    save(db,'switch_observations.csv','SELECT b,ln(prior_weekly_usage) AS log_usage,ln(price) AS log_price,ln(cycle_weeks) AS log_cycle,'
        'successes,trials,eoq_k_over_h,prior_days FROM switch_observations')


def event_data(db):
    # Actual Iowa quotes only; line totals do not backfill the posted field.
    db.execute("""CREATE OR REPLACE TABLE price_months AS SELECT 'iowa' AS market,'iowa:product:'||product AS product,
        coalesce(min(product_group),'unknown') AS category,date_trunc('month',date)::DATE AS month,
        min(posted_price) AS price,count(*) AS lines FROM iowa
        WHERE date BETWEEN DATE '2025-07-01' AND DATE '2025-10-31' AND posted_price>0
        GROUP BY 1,2,4 HAVING max(posted_price)-min(posted_price)<.005""")
    # Repricing diagnostic: explicitly inferred, not a substitute for observed posted prices.
    db.execute("""INSERT INTO price_months SELECT 'online_retail_ii',product||'|'||menu_list,menu_list,
        cast(month AS DATE),base_price,lines FROM schedules WHERE market='online_retail_ii'
        AND model<>'unresolved' AND base_price>0 AND menu_list='identified_customer'""")
    db.execute("""CREATE OR REPLACE TABLE event_candidates AS SELECT p.market,p.product,p.category,p.month AS event_month,
        p.price/q.price-1 AS price_change,'actual' AS kind FROM price_months p JOIN price_months q
        ON p.market=q.market AND p.product=q.product AND p.month=q.month+INTERVAL '1 month'
        WHERE abs(p.price-q.price)>.005 AND (p.market='iowa' OR p.month=DATE '2011-09-01')""")
    db.execute("""CREATE OR REPLACE TABLE stable_controls AS SELECT market,product,min(category) AS category
        FROM price_months WHERE market='iowa' GROUP BY 1,2 HAVING count(*)=4 AND max(price)-min(price)<.005""")
    db.execute("""INSERT INTO stable_controls SELECT p.market,p.product,min(p.category) FROM price_months p
        WHERE p.market='online_retail_ii' AND p.month BETWEEN DATE '2011-08-01' AND DATE '2011-11-01'
        GROUP BY 1,2 HAVING count(*)=4 AND max(price)-min(price)<.005""")
    db.execute("""INSERT INTO event_candidates SELECT market,product,category,DATE '2025-08-01',0,'fake_date'
        FROM stable_controls WHERE market='iowa' AND hash(product,17031)%2=0""")
    db.execute("""CREATE OR REPLACE TABLE event_products AS SELECT market,product,min(category) AS category FROM (
        SELECT market,product,category FROM event_candidates UNION ALL SELECT market,product,category FROM stable_controls)
        GROUP BY market,product""")
    db.execute('CREATE OR REPLACE TABLE event_codes AS SELECT *,row_number() OVER(PARTITION BY market ORDER BY product)-1 AS p FROM event_products')
    save(db,'event_codes.csv','SELECT * FROM event_codes ORDER BY market,p')
    save(db,'event_candidates.csv','SELECT * FROM event_candidates')
    save(db,'price_months.csv','SELECT * FROM price_months WHERE (market,product) IN (SELECT market,product FROM event_codes)')
    save(db,'stable_controls.csv','SELECT s.market,s.product,e.category,hash(s.product,17031)%2=1 AS fake_control '
        'FROM stable_controls s JOIN event_codes e USING(market,product)')
    for market in ('iowa','online_retail_ii'):
        product="'iowa:product:'||l.product" if market=='iowa' else "'online_retail_ii:product:'||l.product||'|'||l.channel"
        start='2025-07-01' if market=='iowa' else '2011-08-01'
        end='2025-10-31' if market=='iowa' else '2011-11-30'
        hist_start='2021-01-01' if market=='iowa' else '2010-01-01'
        hist_end='2024-12-31' if market=='iowa' else '2010-12-31'
        db.execute('CREATE OR REPLACE TABLE monthly_event_'+market+' AS SELECT c.b,e.p,year(l.date) AS year,month(l.date)-1 AS m,'
            'sum(l.quantity) AS units FROM '+market+' l JOIN event_codes e ON e.market='+literal(market)+' AND e.product='+product+
            ' JOIN buyer_codes c ON c.market='+literal(market)+" AND c.buyer_key="+literal(market+':buyer:')+'||l.buyer '
            'WHERE l.date BETWEEN DATE '+literal(hist_start)+' AND DATE '+literal(end)+' GROUP BY 1,2,3,4')
        db.execute('CREATE OR REPLACE TABLE complete_season_years_'+market+' AS SELECT p,year FROM monthly_event_'+market+
            ' WHERE year<'+str(int(start[:4]))+' GROUP BY 1,2 HAVING count(DISTINCT m)=12')
        save(db,'season_'+market+'.csv','SELECT a.b,a.p,a.year,a.m,a.units FROM monthly_event_'+market+
            ' a JOIN complete_season_years_'+market+' s USING(p,year) WHERE year BETWEEN '+hist_start[:4]+' AND '+hist_end[:4])
        save(db,'post_'+market+'.csv','SELECT b,p,m,units FROM monthly_event_'+market+' WHERE year='+start[:4]+
            ' AND m BETWEEN '+str(int(start[5:7])-1)+' AND '+str(int(end[5:7])-1))
    availability=[dict(market='iowa',horizon=h,status='ESTIMATE_WHERE_COMPLETE_POSTED_WINDOW_EXISTS' if h<=3 else 'NOT_OBSERVED_POSTED_PRICE_WINDOW_TOO_SHORT') for h in (1,3,6,12)]
    availability += [dict(market='online_retail_ii',horizon=h,status='INFERRED_PRICE_REPRICING_DIAGNOSTIC' if h<=3 else 'NOT_OBSERVED_AFTER_SEPTEMBER_2011') for h in (1,3,6,12)]
    availability += [dict(market='amazon',horizon=h,status='NOT_IDENTIFIED_POSTED_PRICES_UNOBSERVED') for h in (1,3,6,12)]
    dump(OUT/'event_availability.json',availability)


def build(db):
    for name,fn in [('bunching',bunching),('avoidance',avoidance),('inventory',inventory),('events',event_data)]:
        print('Preparing '+name,flush=True);fn(db)
    save(db,'analysis_input_counts.csv',"SELECT market,count(*) AS cycles,sum(lines) AS source_lines,count(*) FILTER(WHERE schedule_model='unresolved') AS unresolved_menu_cycles FROM cycles GROUP BY 1")
