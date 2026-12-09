"""X6-X7 describe amounts and candidate margins; they do not label legal intent."""
from phase1_core import *


def thresholds(db):
    db.execute('CREATE OR REPLACE TEMP TABLE thresholds AS SELECT * FROM (VALUES '
        "(3000,'single_quote_guidance'),(4000,'placebo'),(5000,'department_authority'),(10000,'placebo'),"
        "(50000,'state_competition_pre_2025_09_01_and_MWBE_context'),(78000,'dated_city_guidance'),(100000,'state_competition_from_2025_09_01')) t(threshold,role)")


def x6(db):
    thresholds(db)
    db.execute("CREATE OR REPLACE TABLE threshold_hist AS WITH observed AS (SELECT year(date)+(month(date)>=10)::INTEGER AS fiscal_year,channel,"
        "CASE WHEN date<DATE '2025-09-01' THEN 'before_2025_09_01' ELSE 'from_2025_09_01' END AS period,t.threshold,t.role,"
        'floor(round((amount/t.threshold-1)*100,8))::INTEGER AS relative_percent_bin,count(*) AS orders '
        'FROM orders CROSS JOIN thresholds t WHERE amount BETWEEN t.threshold*0.8 AND t.threshold*1.2 GROUP BY 1,2,3,4,5,6) SELECT * FROM observed')
    files=[save(db,'X6_threshold_histograms.csv','SELECT * FROM threshold_hist ORDER BY threshold,fiscal_year,period,channel,relative_percent_bin'),
        save(db,'X6_exact_threshold_counts.csv',"SELECT year(date)+(month(date)>=10)::INTEGER AS fiscal_year,channel,t.threshold,t.role,"
            "CASE WHEN date<DATE '2025-09-01' THEN 'before_2025_09_01' ELSE 'from_2025_09_01' END AS period,"
            'count(*) FILTER(WHERE amount BETWEEN threshold*0.95 AND threshold-0.005) AS below,'
            'count(*) FILTER(WHERE abs(amount-threshold)<0.005) AS exact,'
            'count(*) FILTER(WHERE amount>threshold+0.005 AND amount<=threshold*1.05) AS above '
            'FROM orders CROSS JOIN thresholds t GROUP BY 1,2,3,4,5 ORDER BY 3,1,5,2')]
    data=rows(db,'WITH bins AS (SELECT unnest(range(-20,21)) AS x), channels AS (SELECT DISTINCT channel FROM orders) '
        'SELECT c.channel,b.x,coalesce(sum(h.orders),0) AS y FROM bins b CROSS JOIN channels c LEFT JOIN threshold_hist h '
        'ON h.threshold=5000 AND h.channel=c.channel AND h.relative_percent_bin=b.x GROUP BY 1,2 ORDER BY 1,2')
    plot('X6','Austin orders around the $5,000 department level','Percent below/above $5,000','Observed purchase orders',
        [(channel,[(r['x'],r['y']) for r in data if r['channel']==channel]) for channel in ('PO','CT','DO')],[0])
    s=rows(db,"SELECT count(*) AS n,count(*) FILTER(WHERE amount>5000.005) AS over FROM orders WHERE channel='PO'")[0]
    return finding('X6','Threshold distributions',f"Among {s['n']:,} department PO records, {s['over']} exceed $5,000; all specified thresholds, date splits, channels and $4,000/$10,000 placebo distributions are supplied.",'CONSISTENT-WITH','Separate PO, CT and DO, exact round amounts and date regimes; state contract rules and City authority are distinct and historical City applicability remains qualified.',files)


def x7(db):
    thresholds(db)
    db.execute('CREATE OR REPLACE TABLE order_links AS SELECT *,lead(order_id) OVER w AS next_order,lead(date) OVER w-date AS next_gap,'
        'lead(amount) OVER w AS next_amount,lead(channel) OVER w AS next_channel,lead(products) OVER w AS next_products FROM orders '
        'WHERE buyer IS NOT NULL AND vendor IS NOT NULL WINDOW w AS(PARTITION BY buyer,vendor ORDER BY date,order_id)')
    db.execute('CREATE OR REPLACE TABLE quantity_benchmarks AS SELECT a.order_id,count(b.order_id) AS comparison_orders,median(b.quantity) AS prior_median_quantity '
        'FROM orders a LEFT JOIN orders b ON a.buyer=b.buyer AND a.vendor=b.vendor AND a.title=b.title AND a.unit=b.unit '
        "AND b.date<a.date AND b.date>=a.date-INTERVAL '180 days' AND b.lines=1 AND b.quantity>0 WHERE a.lines=1 AND a.quantity>0 GROUP BY 1")
    db.execute("CREATE OR REPLACE TABLE threshold_margins AS SELECT o.order_id,o.date,o.buyer,o.vendor,o.channel,o.amount,t.threshold,t.role,"
        "CASE WHEN o.amount<=t.threshold THEN 'below_or_exact' ELSE 'above' END AS side,o.next_order,o.next_gap,q.comparison_orders,"
        'o.quantity/nullif(q.prior_median_quantity,0) AS relative_quantity,'
        "CASE WHEN o.next_order IS NULL THEN false ELSE o.next_gap BETWEEN 0 AND 7 AND o.next_channel IN ('PO','CT') "
        'AND o.next_amount+o.amount>t.threshold AND list_has_any(o.products,o.next_products) END AS split_candidate,'
        "CASE WHEN o.next_order IS NULL THEN false ELSE o.next_gap BETWEEN 0 AND 7 AND o.next_channel='DO' "
        'AND list_has_any(o.products,o.next_products) END AS contract_followup_candidate '
        'FROM order_links o CROSS JOIN thresholds t LEFT JOIN quantity_benchmarks q USING(order_id) '
        "WHERE o.channel IN ('PO','CT') AND o.amount BETWEEN t.threshold*0.95 AND t.threshold*1.05")
    files=[save(db,'X7_candidate_order_links.csv','SELECT * FROM threshold_margins ORDER BY threshold,date,order_id'),
        save(db,'X7_margins_vs_placebos.csv','SELECT threshold,role,side,count(*) AS orders,count(relative_quantity) AS comparable_quantity_orders,'
            'median(relative_quantity) AS median_relative_quantity,avg(split_candidate::INTEGER) AS split_candidate_share,'
            'avg(contract_followup_candidate::INTEGER) AS contract_followup_share FROM threshold_margins GROUP BY 1,2,3 ORDER BY 1,3')]
    data=rows(db,"SELECT threshold,avg(split_candidate::INTEGER) AS split,avg(contract_followup_candidate::INTEGER) AS contract FROM threshold_margins "
        "WHERE side='below_or_exact' GROUP BY 1 ORDER BY 1")
    plot('X7','Candidate follow-up margins near thresholds and placebos','Threshold (USD; $4k and $10k are placebos)','Share of near-threshold orders',
        [(name,[(r['threshold'],r[key]) for r in data]) for name,key in [('Open-market follow-up','split'),('Contract follow-up','contract')]])
    s=rows(db,"SELECT count(*) AS n,count(*) FILTER(WHERE split_candidate) AS splits,count(*) FILTER(WHERE contract_followup_candidate) AS contracts "
        "FROM threshold_margins WHERE side='below_or_exact' AND role<>'placebo'")[0]
    return finding('X7','Candidate shaving, splitting and channel changes',f"The near-threshold build identifies {s['splits']} open-market and {s['contracts']} contract follow-up candidates among {s['n']} threshold-order comparisons; ordinary recurring purchases remain an alternative explanation.",'PROMISING' if s['n'] else 'NOT ESTABLISHED','Compare placebo thresholds and above-threshold orders; require same buyer/vendor and overlapping commodities, and compare quantities only for identical single-line descriptions and units.',files)
