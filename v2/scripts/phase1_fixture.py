"""Small representative histories, including known price, pack and follow-up cases."""
from datetime import date,timedelta


def fixture(db):
    schema='market VARCHAR,buyer VARCHAR,product VARCHAR,date DATE,quantity DOUBLE,price_paid DOUBLE,amount DOUBLE,posted_price DOUBLE,pack_size DOUBLE,product_group VARCHAR,order_id VARCHAR,channel VARCHAR,title VARCHAR,vendor VARCHAR,quantity_unit VARCHAR,source VARCHAR,source_row BIGINT'
    for market in ('iowa','online_retail_ii','austin','amazon'): db.execute('CREATE TABLE '+market+'('+schema+')')
    def insert(market,records):
        db.executemany('INSERT INTO '+market+' VALUES ('+','.join('?' for _ in range(17))+')',records)
    iowa=[]
    for y in range(2021,2026):
        for m in (1,7,8,9,10):
            for buyer in range(1,7):
                for product in ('A','B','C'):
                    for day in (1,8,15):
                        price=8 if product=='A' and y==2025 and m==8 else 10
                        q=12*buyer*(2 if product=='A' and y==2025 and m==8 else 1)
                        dt=date(y,m,day)
                        iowa.append(('iowa','s'+str(buyer),product,dt,q,price,q*price,price if y==2025 and m>=7 else None,12,'spirits',f'{buyer}:{dt}','state','Item '+product,'supplier','bottle','fixture',len(iowa)+1))
    insert('iowa',iowa)
    retail=[]
    for y in (2010,2011):
        for m in range(1,12):
            for buyer in range(1,5):
                for product in ('R1','R2'):
                    q=buyer*6;price=2 if q<18 else 1.5
                    retail.append(('online_retail_ii','r'+str(buyer),product,date(y,m,8),q,price,q*price,None,None,None,f'{y}:{m}:{buyer}','identified_customer',product,None,'item','fixture',len(retail)+1))
    for y in (2010,2011):
        for i in range(45):
            dt=date(y,1,1)+timedelta(days=7*i)
            retail.append(('online_retail_ii','solo','R3',dt,2,1,2,None,None,None,f'{y}:solo:{i}','identified_customer','R3',None,'item','fixture',len(retail)+1))
    insert('online_retail_ii',retail)
    values=[(date(2024,12,1),600,'PO'),(date(2025,1,1),4900,'PO'),(date(2025,1,3),300,'PO'),(date(2025,1,4),1000,'DO')]
    values += [(date(2025,8,1),t,'CT') for t in (3000,4000,5000,10000,50000,78000,100000)]
    austin=[];raw=[]
    for i,(dt,amount,channel) in enumerate(values,1):
        austin.append(('austin','1234','widget',dt,amount/100,100,amount,None,None,'goods',f'{channel}1234{i}',channel,'standard widget','v1','EA','austin/fixture.csv',i))
        raw.append(('austin/fixture.csv',i,'MA1' if channel=='DO' else ''))
    insert('austin',austin)
    db.execute('CREATE TABLE raw_austin(_p0_source VARCHAR,_p0_row BIGINT,master_agreement VARCHAR)')
    db.executemany('INSERT INTO raw_austin VALUES (?,?,?)',raw)
    db.execute('CREATE TABLE families(family_id VARCHAR,product VARCHAR,units DOUBLE,title VARCHAR,category VARCHAR)')
    db.executemany('INSERT INTO families VALUES (?,?,?,?,?)',[('F1','AS1',1,'Acme soap pack of 1','soap'),('F1','AS4',4,'Acme soap pack of 4','soap')])
    db.execute('CREATE TABLE survey(buyer VARCHAR,income VARCHAR,hh_size INTEGER)')
    db.executemany('INSERT INTO survey VALUES (?,?,?)',[(f'h{i}',['Less than $25,000','$50,000 - $74,999','$150,000 or more'][(i-1)%3],min(i,4)) for i in range(1,7)])
    amazon=[]
    for y in range(2019,2023):
        for m in range(1,13):
            for buyer in range(1,7):
                for product,price in [('AS1',10),('AS4',32)]:
                    q=2 if y==2020 and m==3 else 1
                    amazon.append(('amazon',f'h{buyer}',product,date(y,m,15),q,price,q*price,None,None,'soap',None,'amazon',product,None,'listing_unit','fixture',len(amazon)+1))
    insert('amazon',amazon)
