"""X1-X2, X8-X10. Observed paid patterns never become posted prices by renaming."""
from phase1_core import *


def family_cells(db):
    db.execute("CREATE OR REPLACE TABLE family_cells AS SELECT family_id,date_trunc('month',date)::DATE AS month,pack_units,"
        'sum(quantity) AS listing_units,sum(quantity*pack_units) AS physical_units,sum(quantity*price_paid)/sum(quantity*pack_units) AS item_price,'
        'count(*) AS purchase_lines,count(DISTINCT buyer) AS buyers FROM amazon_features WHERE family_id IS NOT NULL '
        "AND date BETWEEN DATE '2018-01-01' AND DATE '2022-12-31' GROUP BY 1,2,3")


def x1(db):
    db.execute("CREATE OR REPLACE TABLE retail_maps AS WITH chosen AS (SELECT product,channel,date_trunc('month',date)::DATE AS month,count(*) AS n "
        'FROM online_retail_ii GROUP BY 1,2,3 HAVING count(DISTINCT quantity)>1 ORDER BY n DESC,product,channel,month LIMIT 3) '
        'SELECT v.product,v.channel,c.month,v.quantity,count(*) AS lines,median(v.price_paid) AS median_paid_price,min(v.price_paid) AS minimum_paid_price,max(v.price_paid) AS maximum_paid_price '
        "FROM online_retail_ii v JOIN chosen c ON v.product=c.product AND v.channel=c.channel AND date_trunc('month',v.date)=c.month GROUP BY 1,2,3,4")
    family_cells(db)
    files=[save(db,'X1_retail_observed_price_map.csv','SELECT * FROM retail_maps ORDER BY product,channel,month,quantity'),
        save(db,'X1_amazon_observed_price_map.csv','SELECT * FROM family_cells ORDER BY family_id,month,pack_units'),
        save(db,'X1_austin_contract_prices.csv',"SELECT r.master_agreement,v.vendor,v.product,v.title,v.quantity_unit,date_trunc('month',v.date)::DATE AS month,v.quantity,"
            'count(*) AS lines,median(v.price_paid) AS median_order_unit_price FROM austin v JOIN raw_austin r ON v.source=r._p0_source AND v.source_row=r._p0_row '
            "WHERE v.channel='DO' AND v.quantity>0 AND v.price_paid>0 AND nullif(r.master_agreement,'') IS NOT NULL GROUP BY 1,2,3,4,5,6,7")]
    data=rows(db,'SELECT * FROM retail_maps ORDER BY product,channel,month,quantity')
    keys=sorted({(r['product'],r['channel'],str(r['month'])) for r in data})
    plot('X1','Retail: observed prices within a product, month and customer-ID group','Items per invoice line','Median paid unit price (GBP)',
        [(' / '.join(key),[(r['quantity'],r['median_paid_price']) for r in data if (r['product'],r['channel'],str(r['month']))==key]) for key in keys])
    settings=rows(db,'SELECT count(*) AS n,count(*) FILTER(WHERE spread>0.005) AS varied FROM '
        '(SELECT max(median_paid_price)-min(median_paid_price) AS spread FROM retail_maps GROUP BY product,channel,month)')[0]
    return finding('X1','Observed schedule maps',f"Median paid unit prices vary across quantities in {settings['varied']} of {settings['n']} selected high-volume retail settings; Amazon family and Austin contract maps are supplied, while retail posted menus remain unobserved.",'PROMISING' if data else 'NOT ESTABLISHED','Hold product, month and observed customer-ID group fixed; match Austin contract, vendor, description and unit, without equating paid prices to posted menus.',files)


def x2(db):
    family_cells(db)
    db.execute("CREATE OR REPLACE TABLE mix_cells AS SELECT 'online_retail_ii' AS market,product,channel,date_trunc('month',date)::DATE AS month,quantity AS size,"
        'sum(quantity) AS weight,sum(amount)/sum(quantity) AS price FROM online_retail_ii GROUP BY 2,3,4,5 '
        "UNION ALL SELECT 'amazon',family_id,'audited_family',month,pack_units,physical_units,item_price FROM family_cells")
    db.execute("CREATE OR REPLACE TABLE mix_decomposition AS WITH paired AS (SELECT a.market,a.product,a.channel,a.month,a.size,a.weight AS current_weight,b.weight AS prior_weight,"
        'a.price AS current_price,b.price AS prior_price FROM mix_cells a JOIN mix_cells b ON a.market=b.market AND a.product=b.product AND a.channel=b.channel AND a.size=b.size '
        "AND a.month=b.month+INTERVAL '1 month'), common AS (SELECT market,product,channel,month,count(*) AS common_sizes,sum(current_weight) AS cw,sum(prior_weight) AS pw,"
        'sum(current_weight*current_price)/sum(current_weight) AS current_unit_value,sum(prior_weight*prior_price)/sum(prior_weight) AS prior_unit_value,'
        'sum(prior_weight*current_price)/sum(prior_weight) AS fixed_mix_price FROM paired GROUP BY 1,2,3,4), totals AS '
        '(SELECT market,product,channel,month,sum(weight) AS total_weight FROM mix_cells GROUP BY 1,2,3,4) '
        'SELECT c.*,ln(current_unit_value/prior_unit_value) AS paid_log_change,ln(fixed_mix_price/prior_unit_value) AS fixed_mix_log_change,'
        'ln(current_unit_value/fixed_mix_price) AS mix_log_component,cw/a.total_weight AS current_support_share,pw/b.total_weight AS prior_support_share '
        'FROM common c JOIN totals a USING(market,product,channel,month) JOIN totals b ON c.market=b.market AND c.product=b.product AND c.channel=b.channel '
        "AND c.month=b.month+INTERVAL '1 month'")
    files=[save(db,'X2_fixed_mix_decomposition.csv','SELECT * FROM mix_decomposition ORDER BY market,product,channel,month'),
        save(db,'X2_observed_posted_vs_paid.csv',"SELECT a.product,a.month,a.paid_price,a.posted_price,ln(a.paid_price/b.paid_price) AS paid_log_change,"
            "ln(a.posted_price/b.posted_price) AS posted_log_change FROM clean_pm a JOIN clean_pm b ON a.product=b.product AND a.month=b.month+INTERVAL '1 month' ORDER BY 1,2"),
        save(db,'X2_monthly_summary.csv','SELECT market,month,count(*) AS cells,avg(paid_log_change) AS paid_log_change,avg(fixed_mix_log_change) AS fixed_mix_log_change,'
            'avg(mix_log_component) AS mix_log_component,avg(current_support_share) AS mean_support_share FROM mix_decomposition GROUP BY 1,2 ORDER BY 1,2')]
    data=rows(db,"SELECT date_diff('month',DATE '2009-12-01',month) AS x,avg(paid_log_change) AS paid,avg(fixed_mix_log_change) AS fixed,avg(mix_log_component) AS mix "
        "FROM mix_decomposition WHERE market='online_retail_ii' GROUP BY month ORDER BY month")
    plot('X2','Retail price changes: fixed size mix versus observed mix','Months since December 2009','Mean log change on common support',
        [(name,[(r['x'],r[key]) for r in data]) for name,key in [('Paid unit value','paid'),('Fixed quantity mix','fixed'),('Mix component','mix')]])
    s=rows(db,'SELECT count(*) AS n,median(abs(mix_log_component)) AS mix,quantile_cont(abs(mix_log_component),.9) AS p90 FROM mix_decomposition WHERE common_sizes>=2')[0]
    return finding('X2','Paid price and size composition',f"Across {s['n']:,} adjacent-month cells with multiple common sizes, the absolute paid-price mix component has median {number(s['mix'])} and 90th percentile {number(s['p90'])} log points on common support.",'CONSISTENT-WITH' if s['n'] else 'NOT ESTABLISHED','Use exact size cells, common-support coverage and an exact additive log decomposition; compare actual Iowa posted fields only in the clean-format window.',files)


def build_event_effects(db):
    db.execute("CREATE OR REPLACE TABLE event_controls AS SELECT e.product AS treated,e.event_month,c.product AS control "
        "FROM events e JOIN clean_pm c ON c.month=e.event_month-INTERVAL '1 month' AND (c.category IS NOT DISTINCT FROM e.category) AND c.product<>e.product "
        "JOIN clean_pm z ON c.product=z.product AND z.month=e.event_month JOIN clean_pm n ON c.product=n.product AND n.month=e.event_month+INTERVAL '1 month' "
        'WHERE abs(c.posted_price-z.posted_price)<0.005 AND abs(c.posted_price-n.posted_price)<0.005')
    db.execute("CREATE OR REPLACE TABLE event_effects AS WITH horizons AS (SELECT unnest([-1,0,1,2]) AS h), cr AS ("
        'SELECT c.treated,c.event_month,h.h,c.control,t.units/b.units AS units,t.lines::DOUBLE/b.lines AS lines,t.units_per_line/b.units_per_line AS units_per_line '
        "FROM event_controls c CROSS JOIN horizons h JOIN clean_pm b ON b.product=c.control AND b.month=c.event_month-INTERVAL '1 month' "
        "JOIN clean_pm t ON t.product=c.control AND t.month=c.event_month+h.h*INTERVAL '1 month'), cg AS ("
        'SELECT treated,event_month,h,count(*) AS controls,avg(units) AS units,avg(lines) AS lines,avg(units_per_line) AS units_per_line FROM cr GROUP BY 1,2,3), '
        'pseudo AS (SELECT treated,event_month,min(control) AS control FROM event_controls GROUP BY 1,2) '
        'SELECT e.product,e.event_month,e.direction,e.price_change,h.h,cg.controls,m.metric,m.treated_ratio,m.control_ratio,m.treated_ratio/nullif(m.control_ratio,0)-1 AS adjusted_change,'
        'CASE WHEN cg.controls>1 THEN m.placebo_ratio/((m.control_ratio*cg.controls-m.placebo_ratio)/(cg.controls-1))-1 END AS placebo_change '
        "FROM events e CROSS JOIN horizons h JOIN clean_pm b ON b.product=e.product AND b.month=e.event_month-INTERVAL '1 month' "
        "JOIN clean_pm t ON t.product=e.product AND t.month=e.event_month+h.h*INTERVAL '1 month' "
        'LEFT JOIN cg ON cg.treated=e.product AND cg.event_month=e.event_month AND cg.h=h.h '
        'LEFT JOIN pseudo p ON p.treated=e.product AND p.event_month=e.event_month '
        'LEFT JOIN cr ON cr.treated=e.product AND cr.event_month=e.event_month AND cr.h=h.h AND cr.control=p.control '
        "CROSS JOIN LATERAL (VALUES ('units',t.units/b.units,cg.units,cr.units),('lines',t.lines::DOUBLE/b.lines,cg.lines,cr.lines),"
        "('units_per_line',t.units_per_line/b.units_per_line,cg.units_per_line,cr.units_per_line)) m(metric,treated_ratio,control_ratio,placebo_ratio)")


def x8(db):
    build_event_effects(db)
    files=[save(db,'X8_events.csv','SELECT * FROM events ORDER BY event_month,product'),save(db,'X8_event_effects.csv','SELECT * FROM event_effects ORDER BY product,event_month,metric,h'),
        save(db,'X8_summary.csv','SELECT direction,metric,h,count(adjusted_change) AS events,avg(adjusted_change) AS mean_change,avg(placebo_change) AS mean_placebo '
            'FROM event_effects GROUP BY 1,2,3 ORDER BY 1,2,3')]
    data=rows(db,"SELECT direction,h,avg(adjusted_change) AS actual,avg(placebo_change) AS placebo FROM event_effects WHERE metric='units' GROUP BY 1,2 ORDER BY 1,2")
    plot('X8','Iowa: observed posted-price events, 2025 clean-format window','Months relative to event','Change relative to same-category stable-price controls',
        [(direction+' / '+metric,[(r['h'],r[metric]) for r in data if r['direction']==direction]) for direction in ('rise','cut') for metric in ('actual','placebo')],[0])
    n=db.execute("SELECT count(*) FROM event_effects WHERE h=0 AND metric='units' AND adjusted_change IS NOT NULL").fetchone()[0]
    placebo=rows(db,"SELECT max(abs(p)) AS movement FROM (SELECT avg(placebo_change) AS p FROM event_effects WHERE metric='units' AND h IN (0,1) GROUP BY direction,h)")[0]['movement']
    return finding('X8','Posted-price events',f"{n} controlled Iowa events are available, but stable-price placebo volume moves by up to {number(100*placebo,1) if placebo is not None else 'unavailable'}%, so a price-caused response is not established in this short window.",'NOT ESTABLISHED','Use recorded posted fields, stable-price products in the same category and a leave-one-out placebo; short windows and the system transition prevent a long-run demand claim.',files)


def x9(db):
    build_event_effects(db)
    db.execute("CREATE OR REPLACE TABLE temporary_cuts AS SELECT e.* FROM events e JOIN clean_pm b ON b.product=e.product AND b.month=e.event_month-INTERVAL '1 month' "
        "JOIN clean_pm n ON n.product=e.product AND n.month=e.event_month+INTERVAL '1 month' WHERE e.direction='cut' AND abs(n.posted_price-b.posted_price)<0.005")
    files=[save(db,'X9_cut_candidates.csv','SELECT * FROM temporary_cuts ORDER BY event_month,product'),
        save(db,'X9_event_trace.csv','SELECT f.* FROM event_effects f JOIN temporary_cuts c USING(product,event_month) ORDER BY product,event_month,metric,h')]
    data=rows(db,"SELECT h,count(adjusted_change) AS n,avg(adjusted_change) AS y FROM event_effects f JOIN temporary_cuts c USING(product,event_month) WHERE metric='units' GROUP BY 1 ORDER BY 1")
    plot('X9','Iowa: cuts that return to the prior posted price','Months relative to candidate cut','Volume change relative to stable-price controls',[('Cut candidates',[(r['h'],r['y']) for r in data])],[0])
    n=db.execute('SELECT count(*) FROM temporary_cuts').fetchone()[0]
    values={r['h']:r['y'] for r in data}
    cut,after=values.get(0),values.get(1)
    return finding('X9','Temporary-cut traces',f"For {n} temporary-cut candidates, mean relative volume changes are {number(100*cut,1) if cut is not None else 'unavailable'}% in the cut month and {number(100*after,1) if after is not None else 'unavailable'}% next month, rather than a confirmed stockpiling spike/dip.",'PROMISING' if cut is not None and after is not None and cut>0 and after<0 else 'NOT ESTABLISHED','Require price recovery and compare controls; do not equate a short-lived purchase spike or missing post-window observations with consumption.',files)


def x10(db):
    family_cells(db)
    db.execute('CREATE OR REPLACE TABLE pack_pairs AS SELECT a.family_id,a.month,a.pack_units AS large_pack,b.pack_units AS small_pack,'
        'a.item_price/b.item_price AS large_to_small_unit_price,a.purchase_lines+b.purchase_lines AS lines FROM family_cells a JOIN family_cells b '
        'ON a.family_id=b.family_id AND a.month=b.month AND a.pack_units>b.pack_units')
    files=[save(db,'X10_family_month_prices.csv','SELECT * FROM family_cells ORDER BY family_id,month,pack_units'),
        save(db,'X10_within_month_pairs.csv','SELECT * FROM pack_pairs ORDER BY family_id,month,small_pack,large_pack')]
    data=rows(db,'SELECT round(large_pack/small_pack,2) AS x,median(large_to_small_unit_price) AS y,count(*) AS n FROM pack_pairs GROUP BY 1 ORDER BY 1')
    plot('X10','Audited Amazon families: same-month pack comparisons','Large/small pack count ratio','Median large/small paid price per physical item',[('Family-month comparisons',[(r['x'],r['y']) for r in data])])
    s=rows(db,'SELECT count(*) AS n,avg((large_to_small_unit_price<1)::INT) AS cheaper FROM pack_pairs')[0]
    return finding('X10','Pack sizes and item prices',f"Larger packs have lower observed item prices in {number(100*s['cheaper'],1) if s['cheaper'] is not None else 'unavailable'}% of {s['n']} same-family, same-month pack comparisons.",'CONSISTENT-WITH' if s['n'] else 'NOT ESTABLISHED','Restrict to title-audited eligible families and common months; unreviewed matches and changing item size are excluded.',files)
