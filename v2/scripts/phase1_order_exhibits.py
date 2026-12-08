"""X3-X5: packaging, out-of-period usage and actual buyer order opportunities."""
from phase1_core import *


def x3(db):
    files=[save(db,'X3_case_histogram.csv',"SELECT round(q/pack,3) AS cases,count(*) AS purchase_days FROM daily WHERE market='iowa' AND pack>0 GROUP BY 1 ORDER BY 1"),
        save(db,'X3_retail_quantity_histogram.csv',"SELECT quantity,count(*) AS lines FROM online_retail_ii GROUP BY 1 ORDER BY 1"),
        save(db,'X3_pack_histogram.csv','SELECT pack_units,count(*) AS lines FROM amazon_features WHERE pack_units IS NOT NULL GROUP BY 1 ORDER BY 1'),
        save(db,'X3_packaging_by_year.csv',"SELECT year(date) AS year,count(*) AS purchase_days,avg((abs(q/pack-round(q/pack))<1e-8)::INT) AS full_case_share "
            "FROM daily WHERE market='iowa' AND pack>0 GROUP BY 1 ORDER BY 1")]
    stats=rows(db,"SELECT count(*) AS n,avg((abs(q/pack-round(q/pack))<1e-8)::INT) AS share FROM daily WHERE market='iowa' AND pack>0")[0]
    data=rows(db,"SELECT round(q/pack,2) AS x,count(*) AS y FROM daily WHERE market='iowa' AND pack>0 AND q/pack<=12 GROUP BY 1 ORDER BY 1")
    plot('X3','Iowa purchase sizes in cases','Cases per buyer-product purchase day','Purchase days', [('Iowa',[(r['x'],r['y']) for r in data])],list(range(1,13)))
    return finding('X3','Packaging and quantity piles',f"{number(100*stats['share'],1)}% of {stats['n']:,} Iowa product purchase-days are exact case multiples, making packaging a measured explanation for quantity piles.",'CONSISTENT-WITH','Normalize quantities by the recorded case size; compare annual shares; do not infer an unobserved retail tier break.',files)


def x4(db):
    db.execute('CREATE OR REPLACE TABLE lagged_usage AS SELECT a.market,a.buyer,a.product,a.period,a.mean_order,b.usage/52.0 AS prior_weekly_usage,c.usage/52.0 AS instrument,'
        "CASE WHEN b.order_days<=12 THEN '1-12' WHEN b.order_days<=26 THEN '13-26' WHEN b.order_days<=39 THEN '27-39' ELSE '40+' END AS frequency "
        'FROM annual a JOIN annual b ON a.market=b.market AND a.buyer=b.buyer AND a.product=b.product AND a.period=b.period+1 '
        'LEFT JOIN annual c ON a.market=c.market AND a.buyer=c.buyer AND a.product=c.product AND a.period=c.period+2 '
        'WHERE a.mean_order>0 AND b.usage>0 AND a.period IS NOT NULL')
    db.execute('CREATE OR REPLACE TABLE usage_residuals AS SELECT *,ln(mean_order)-avg(ln(mean_order)) OVER(PARTITION BY market,product,period,frequency) AS y,'
        'ln(prior_weekly_usage)-avg(ln(prior_weekly_usage)) OVER(PARTITION BY market,product,period,frequency) AS x FROM lagged_usage')
    files=[save(db,'X4_within_product_slopes.csv','SELECT market,frequency,count(*) AS buyer_product_years,'
            'count(*) FILTER(WHERE abs(x)>1e-12) AS identifying_observations,'
            'CASE WHEN count(*) FILTER(WHERE abs(x)>1e-12)>=2 AND isfinite(regr_slope(y,x)) THEN regr_slope(y,x) END AS slope,'
            "CASE WHEN count(*) FILTER(WHERE abs(x)>1e-12)<2 THEN 'NOT_ESTIMABLE_NO_WITHIN_PRODUCT_VARIATION' ELSE 'DESCRIPTIVE_OLS' END AS status "
            'FROM usage_residuals GROUP BY 1,2 ORDER BY 1,2'),
        save(db,'X4_year_sensitivity.csv','SELECT market,period,frequency,count(*) AS n,'
            'CASE WHEN count(*) FILTER(WHERE abs(x)>1e-12)>=2 AND isfinite(regr_slope(y,x)) THEN regr_slope(y,x) END AS slope FROM usage_residuals GROUP BY 1,2,3 ORDER BY 1,2,3'),
        save(db,'X4_IV.csv','WITH z AS (SELECT market,frequency,product,period,ln(mean_order) AS y,ln(prior_weekly_usage) AS x,ln(instrument) AS z FROM lagged_usage WHERE instrument>0), '
            'r AS (SELECT *,y-avg(y) OVER(PARTITION BY market,frequency,product,period) AS yy,x-avg(x) OVER(PARTITION BY market,frequency,product,period) AS xx,'
            'z-avg(z) OVER(PARTITION BY market,frequency,product,period) AS zz FROM z) '
            'SELECT market,frequency,count(*) AS n,covar_samp(yy,zz)/nullif(covar_samp(xx,zz),0) AS iv_slope,regr_slope(xx,zz) AS first_stage_slope FROM r GROUP BY 1,2 ORDER BY 1,2')]
    focus=rows(db,"SELECT product FROM lagged_usage WHERE market='iowa' GROUP BY 1 ORDER BY count(*) DESC,product LIMIT 1")
    data=rows(db,"SELECT frequency,floor(ln(prior_weekly_usage)*4)/4 AS x,avg(ln(mean_order)) AS y,count(*) AS n FROM lagged_usage WHERE market='iowa' AND product="+lit(focus[0]['product'])+' GROUP BY 1,2 ORDER BY 1,2') if focus else []
    files.append(save(db,'X4_log_plot.csv',"SELECT market,frequency,floor(x*4)/4 AS log_usage_residual,avg(y) AS log_order_residual,count(*) AS n FROM usage_residuals GROUP BY 1,2,3 ORDER BY 1,2,3"))
    series=[(freq,[(r['x'],r['y']) for r in data if r['frequency']==freq]) for freq in sorted({r['frequency'] for r in data})]
    plot('X4','Iowa: one high-coverage product, prior-year usage','Log prior-year purchased units/week','Log mean units per purchase day',series)
    slopes=dict(db.execute("SELECT frequency,regr_slope(y,x) FROM usage_residuals WHERE market='iowa' GROUP BY 1").fetchall())
    return finding('X4','Order size and prior usage',f"Iowa's within-product prior-usage slope is {number(slopes.get('1-12'))} for products bought on 1–12 prior-year days and {number(slopes.get('40+'))} for those bought on 40+ days, with IV and year sensitivities supplied.",'CONSISTENT-WITH' if slopes else 'NOT ESTABLISHED','Use previous-year purchases, product-year effects and full retail market years; label strata without within-product variation as not estimable.',files)


def x5(db):
    models=[]
    for scope,grouping,condition in [('pair','market,buyer,product','true'),('pair_and_calendar_month','market,buyer,product,month(date)','true'),
            ('interior_window','market,buyer,product',"date>bounds.first_date+INTERVAL '90 days' AND date<bounds.last_date-INTERVAL '90 days'")]:
        result=rows(db,'WITH bounds AS (SELECT market,min(date) AS first_date,max(date) AS last_date FROM daily GROUP BY 1), '
            'z AS (SELECT c.*,ln(q) AS y,ln(next_cycles) AS x FROM cycles c JOIN bounds USING(market) WHERE next_cycles>0 AND q>0 AND '+condition+'), '
            f'r AS (SELECT *,y-avg(y) OVER(PARTITION BY {grouping}) AS yy,x-avg(x) OVER(PARTITION BY {grouping}) AS xx FROM z) '
            'SELECT market,count(*) AS observations,regr_slope(yy,xx) AS slope FROM r GROUP BY 1')
        models.extend(dict(specification=scope,**r) for r in result)
    write_csv(OUT/'X5_cycle_slopes.csv',models)
    files=['X5_cycle_slopes.csv',save(db,'X5_cycle_bins.csv','SELECT market,next_cycles,count(*) AS purchase_days,avg(ln(q)) AS mean_log_quantity,median(q) AS median_quantity '
        'FROM cycles WHERE next_cycles>0 GROUP BY 1,2 ORDER BY 1,2')]
    data=rows(db,'WITH z AS (SELECT *,ln(q)-avg(ln(q)) OVER(PARTITION BY market,buyer,product) AS y FROM cycles WHERE next_cycles>0) '
        'SELECT market,next_cycles,avg(y) AS y FROM z WHERE next_cycles<=20 GROUP BY 1,2 ORDER BY 1,2')
    plot('X5','Quantity and the next product order opportunity','Buyer order cycles until next purchase','Within-pair log quantity',
        [(market,[(r['next_cycles'],r['y']) for r in data if r['market']==market]) for market in ('iowa','online_retail_ii')])
    iowa=next((r['slope'] for r in models if r['market']=='iowa' and r['specification']=='pair'),None)
    return finding('X5','Order cycles and purchase size',f"The Iowa within-buyer-product log quantity slope on the wait to the next purchase, measured in buyer order cycles, is {number(iowa)}.",'CONSISTENT-WITH' if iowa is not None else 'NOT ESTABLISHED','Compare pair, seasonal and interior-window specifications; final purchases without observed next purchases are censored, not assigned zero waits.',files)
