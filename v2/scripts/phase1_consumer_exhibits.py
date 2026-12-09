"""X11-X12: household pack choices and observable March 2020 purchase margins."""
from phase1_core import *


def x11(db):
    db.execute("CREATE OR REPLACE TABLE household_pack_cells AS WITH b AS (SELECT buyer,family_id,date_trunc('month',date)::DATE AS month,income_group,hh_size,"
        'avg(ln(pack_units)) AS log_pack,count(*) AS lines FROM amazon_features WHERE family_id IS NOT NULL '
        "AND date BETWEEN DATE '2018-01-01' AND DATE '2022-12-31' GROUP BY 1,2,3,4,5) SELECT *,"
        'count(*) OVER(PARTITION BY family_id,month) AS comparison_buyers,'
        'log_pack-avg(log_pack) OVER(PARTITION BY family_id,month) AS within_family_log_pack,'
        'log_pack-avg(log_pack) OVER(PARTITION BY family_id,month,hh_size) AS family_hh_log_pack FROM b')
    files=[save(db,'X11_household_pack_cells.csv','SELECT * FROM household_pack_cells ORDER BY family_id,month,buyer'),
        save(db,'X11_income_and_household_size.csv',"SELECT income_group,CASE WHEN hh_size IS NULL THEN 'Unknown' WHEN hh_size>=4 THEN '4+' ELSE cast(hh_size AS VARCHAR) END AS household_size,"
            'count(*) AS buyer_family_months,count(DISTINCT buyer) AS households,exp(avg(within_family_log_pack)) AS relative_pack_index,'
            'exp(avg(family_hh_log_pack)) AS household_size_adjusted_index FROM household_pack_cells '
            'WHERE comparison_buyers>=2 GROUP BY 1,2 ORDER BY 1,2'),
        save(db,'X11_year_sensitivity.csv','SELECT year(month) AS year,income_group,count(*) AS buyer_family_months,'
            'exp(avg(within_family_log_pack)) AS relative_pack_index FROM household_pack_cells WHERE comparison_buyers>=2 GROUP BY 1,2 ORDER BY 1,2')]
    data=rows(db,"SELECT CASE income_group WHEN 'Under $50k' THEN 1 WHEN '$50k-$99k' THEN 2 WHEN '$100k+' THEN 3 END AS x,"
        'exp(avg(within_family_log_pack)) AS y,count(*) AS n FROM household_pack_cells WHERE comparison_buyers>=2 '
        "AND income_group<>'Unknown' GROUP BY 1 ORDER BY 1")
    plot('X11','Audited families: pack choice within the same family-month','Income group: 1 under $50k; 2 $50–99k; 3 $100k+','Pack-size index relative to family-month mean',
        [('Equal weight per buyer-family-month',[(r['x'],r['y']) for r in data])])
    n=db.execute("SELECT count(*) FROM household_pack_cells WHERE comparison_buyers>=2 AND income_group<>'Unknown'").fetchone()[0]
    return finding('X11','Pack choice by income and household size',f"The within-family-month comparison has {n} buyer-family-month observations with reported income, with the survey's top-coded 4+ household category and year sensitivities retained.",'PROMISING' if n else 'NOT ESTABLISHED','Give buyers equal weight within family-month; preserve categorical household size and unknown responses, and do not interpret fixed survey income as historical income or a causal liquidity effect.',files)


def x12(db):
    db.execute("CREATE OR REPLACE TABLE covid_cohort AS SELECT buyer FROM amazon_features WHERE date BETWEEN DATE '2019-01-01' AND DATE '2020-12-31' "
        'GROUP BY 1 HAVING count(DISTINCT year(date))=2')
    db.execute("CREATE OR REPLACE TABLE covid_weekly AS SELECT date_trunc('week',a.date)::DATE AS week,income_group,"
        "CASE WHEN c.buyer IS NULL THEN 'other_panel_households' ELSE 'observed_both_years' END AS coverage_group,count(*) AS purchase_lines,"
        'count(DISTINCT a.buyer) AS buyers,avg((quantity>1)::INTEGER) AS multi_unit_share,count(pack_units) AS audited_pack_lines,'
        'avg((pack_units=max_pack)::INTEGER) FILTER(WHERE pack_units IS NOT NULL) AS largest_pack_share '
        "FROM amazon_features a LEFT JOIN covid_cohort c USING(buyer) WHERE a.date BETWEEN DATE '2019-01-01' AND DATE '2020-12-31' GROUP BY 1,2,3")
    db.execute("CREATE OR REPLACE TABLE covid_product_week AS SELECT product,income_group,date_trunc('week',date)::DATE AS week,count(*) AS lines,avg((quantity>1)::INTEGER) AS share "
        "FROM amazon_features WHERE date BETWEEN DATE '2019-01-01' AND DATE '2020-12-31' GROUP BY 1,2,3")
    files=[save(db,'X12_weekly_purchase_margins.csv','SELECT * FROM covid_weekly ORDER BY week,income_group,coverage_group'),
        save(db,'X12_fixed_product_mix.csv',"WITH weights AS (SELECT product,income_group,sum(lines) AS weight FROM covid_product_week WHERE week<DATE '2020-01-01' GROUP BY 1,2) "
            'SELECT a.week,a.income_group,count(*) AS observed_product_cells,sum(w.weight) AS observed_baseline_weight,'
            'sum(w.weight*a.share)/sum(w.weight) AS standardized_multi_unit_share FROM covid_product_week a JOIN weights w USING(product,income_group) '
            'GROUP BY 1,2 ORDER BY 1,2'),
        save(db,'X12_march_vs_february.csv',"SELECT income_group,month(date) AS month,count(*) AS lines,avg((quantity>1)::INTEGER) AS multi_unit_share,"
            'count(pack_units) AS audited_pack_lines,avg((pack_units=max_pack)::INTEGER) FILTER(WHERE pack_units IS NOT NULL) AS largest_pack_share '
            "FROM amazon_features WHERE date BETWEEN DATE '2020-02-01' AND DATE '2020-04-30' GROUP BY 1,2 ORDER BY 1,2")]
    data=rows(db,"SELECT date_diff('day',DATE '2020-03-01',week)/7.0 AS x,income_group,"
        'sum(purchase_lines*multi_unit_share)/sum(purchase_lines) AS y FROM covid_weekly '
        "WHERE week BETWEEN DATE '2019-12-01' AND DATE '2020-06-30' GROUP BY 1,2 ORDER BY 1,2")
    plot('X12','Amazon multi-unit purchases around March 2020','Weeks relative to 1 March 2020','Share of purchase lines with quantity above one',
        [(group,[(r['x'],r['y']) for r in data if r['income_group']==group]) for group in sorted({r['income_group'] for r in data})],[0])
    s=rows(db,"SELECT month(date) AS month,avg((quantity>1)::INTEGER) AS share FROM amazon_features WHERE date BETWEEN DATE '2020-02-01' AND DATE '2020-03-31' GROUP BY 1")
    values={r['month']:r['share'] for r in s}
    delta=100*(values[3]-values[2]) if 2 in values and 3 in values else None
    return finding('X12','March 2020 purchase margins',f"The all-panel multi-unit purchase-line share changes by {number(delta,2)} percentage points from February to March 2020; income, largest-pack and product-mix traces are supplied alongside it.",'CONSISTENT-WITH' if delta is not None else 'NOT ESTABLISHED','Compare a two-year observed cohort and baseline product weights; no Amazon order IDs or purchases outside Amazon are imputed, and survey income is held fixed.',files)
