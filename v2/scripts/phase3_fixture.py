"""Representative market records for the complete Phase 3 preparation path."""
from datetime import date,timedelta
from phase2_data import build_entities,build_cycles


def fixture(db):
    schema=('market VARCHAR,line_id VARCHAR,order_id VARCHAR,order_kind VARCHAR,date DATE,buyer VARCHAR,product VARCHAR,'
        'quantity DOUBLE,price_paid DOUBLE,amount DOUBLE,posted_price DOUBLE,pack_size DOUBLE,vendor VARCHAR,title VARCHAR,'
        'quantity_unit VARCHAR,product_group VARCHAR,currency VARCHAR,channel VARCHAR')
    all_rows=[]
    for market in ('iowa','online_retail_ii','amazon','austin'):
        db.execute('CREATE TABLE '+market+'('+schema+')');rows=[]
        if market=='iowa':
            for year in range(2021,2026):
                for month in range(1,13):
                    for buyer in range(1,9):
                        for j,product in enumerate(('A','B','C','D')):
                            price=(10+j*2)*(0.8 if product=='A' and year==2025 and month==8 else 1)
                            q=6*buyer*(2 if product=='A' and year==2025 and month==8 else 1)
                            dt=date(year,month,8)
                            rows.append((market,f'i{len(rows)}',f's{buyer}:{dt}','store_day_proxy',dt,'s'+str(buyer),product,
                                q,price,q*price,price if year==2025 and 7<=month<=10 else None,12,'v',product,'bottle','spirits','USD','state'))
        elif market=='online_retail_ii':
            for year in (2010,2011):
                for month in range(1,13):
                    for buyer in range(1,9):
                        dt=date(year,month,8);q=buyer*3;price=10 if q<12 else 8
                        rows.append((market,f'r{len(rows)}',f'{year}{month}:{buyer}','recorded_invoice',dt,'r'+str(buyer),'R',
                            q,price,q*price,None,None,None,'R','item',None,'GBP','identified_customer'))
        elif market=='amazon':
            rows=[(market,'a1',None,None,date(2020,3,1),'h1','AS4',1,32,32,None,None,None,'soap','listing_unit','soap','USD','amazon')]
        else:
            for buyer in range(1,9):
                for j,amount in enumerate((2500,2900,3000,3200,4000,4800,5000,5300,7000,9800,10500,50000,78000,100000)):
                    dt=date(2025,1,1)+timedelta(days=j*8+buyer)
                    rows.append((market,f'u{len(rows)}',f'CT{buyer}:{j}','recorded_order',dt,str(buyer),'commodity',
                        amount/100,100,amount,None,None,'v','widget','EA','goods','USD','CT'))
        if rows:
            placeholders='('+','.join('?' for _ in rows[0])+')'
            db.execute('INSERT INTO '+market+' VALUES '+','.join(placeholders for _ in rows),[v for row in rows for v in row])
    db.execute('CREATE VIEW source_lines AS SELECT * FROM iowa UNION ALL SELECT * FROM online_retail_ii UNION ALL SELECT * FROM amazon UNION ALL SELECT * FROM austin')
    db.execute("CREATE TABLE families AS SELECT 'AS4' AS product,'F1' AS family_id,4.0 AS pack_units")
    build_entities(db);build_cycles(db)
    db.execute("ALTER TABLE cycles ADD COLUMN schedule_model VARCHAR DEFAULT 'flat'")
    db.execute('CREATE TABLE schedules(market VARCHAR,product VARCHAR,month DATE,menu_list VARCHAR,model VARCHAR,base_price DOUBLE,breaks DOUBLE[],lines BIGINT)')
    for year in (2010,2011):
        for month in range(1,13):
            db.execute("INSERT INTO schedules VALUES ('online_retail_ii','online_retail_ii:product:R',?,'identified_customer','all_units',10,[12],8)",[date(year,month,1)])
    db.execute('CREATE TABLE buyer_codes AS SELECT market,buyer_key,buyer_observed,row_number() OVER(PARTITION BY market ORDER BY buyer_key)-1 AS b FROM buyers')
