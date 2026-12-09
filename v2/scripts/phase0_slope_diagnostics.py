"""Make sample/aggregation sensitivity visible for the brief's descriptive slopes.

No demand estimation and no causal interpretation. Next-gap and preceding-gap
relations are different objects; pooled and within-buyer-product slopes differ.
"""
from phase0_restart import *


def main():
    db=connect()
    db.execute('SET threads=1')
    db.execute('SET preserve_insertion_order=false')
    rows=[]
    for market in ('iowa','online_retail_ii'):
        log('slope diagnostics '+market)
        verified_view(db,market)
        db.execute('CREATE OR REPLACE TEMP TABLE daily AS SELECT buyer,product,date,sum(quantity) AS quantity FROM v WHERE buyer IS NOT NULL GROUP BY 1,2,3')
        db.execute('CREATE OR REPLACE TEMP TABLE g AS SELECT *,lead(date) OVER(PARTITION BY buyer,product ORDER BY date)-date AS next_gap,'
            'date-lag(date) OVER(PARTITION BY buyer,product ORDER BY date) AS previous_gap FROM daily')
        for direction in ('next','previous'):
            db.execute(f'CREATE OR REPLACE TEMP TABLE z AS SELECT *,ln(quantity) AS y,ln({direction}_gap) AS x FROM g WHERE quantity>0 AND {direction}_gap>0')
            for grouping in (None,'buyer,product','buyer,product,year(date)'):
                if grouping:
                    query=f'SELECT regr_slope(y-my,x-mx),count(*) FROM (SELECT *,avg(y) OVER(PARTITION BY {grouping}) AS my,avg(x) OVER(PARTITION BY {grouping}) AS mx FROM z)'
                else: query='SELECT regr_slope(y,x),count(*) FROM z'
                slope,n=db.execute(query).fetchone()
                rows.append(dict(market=market,statistic='log_order_size_on_log_'+direction+'_gap',
                    sample='buyer-product purchase days',fixed_effects=grouping or 'none',slope=slope,observations=n,
                    claim_level='CONSISTENT-WITH',interpretation='Descriptive; within variation is not causal identification.'))
        if market=='online_retail_ii':
            db.execute("CREATE OR REPLACE TEMP TABLE annual AS SELECT buyer,product,CASE WHEN date<DATE '2010-12-01' THEN 1 WHEN date<DATE '2011-12-01' THEN 2 END AS period,"
                'sum(quantity) AS usage,sum(quantity)/count(*) AS order_size FROM daily GROUP BY 1,2,3')
            for lag in (0,1):
                slope,n=db.execute('SELECT regr_slope(ln(a.order_size),ln(b.usage)),count(*) FROM annual a JOIN annual b ON a.buyer=b.buyer AND a.product=b.product '
                    f'AND a.period=b.period+{lag} WHERE a.period IS NOT NULL AND a.order_size>0 AND b.usage>0').fetchone()
                rows.append(dict(market=market,statistic='log_order_size_on_log_usage_lag_'+str(lag),
                    sample='Complete December-November market years; terminal December 2011 excluded',fixed_effects='none',
                    slope=slope,observations=n,claim_level='CONSISTENT-WITH',interpretation='Purchased quantity proxy; no consumption observed.'))
    write_csv(OUT/'slope_method_sensitivity.csv',rows)
    db.close()


if __name__=='__main__':main()
