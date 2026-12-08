"""Recheck the brief's leads; export evidence without accepting their explanation."""
from phase0_restart import *


def main():
    db=connect()
    db.execute('SET threads=1')
    db.execute('SET preserve_insertion_order=false')
    checks=[]
    def save(market,name,sql):
        export(db,sql,OUT/(market+'_'+name+'.csv'))
    cols=parquet_view(db,'iowa')
    save('iowa','raw_format_monthly',"SELECT substr(ordered_on,1,7) AS month,count(*) AS rows,"
        "count(*) FILTER(WHERE starts_with(invoice_id,'RINV')) rinv_rows,"
        "count(*) FILTER(WHERE try_cast(sales_bottles AS DOUBLE)<0) negative_bottle_rows,"
        "count(*) FILTER(WHERE starts_with(invoice_id,'RINV') AND try_cast(sales_bottles AS DOUBLE)>=0) rinv_nonnegative,"
        "count(DISTINCT invoice_id) invoice_ids,count(DISTINCT store_no) stores,"
        "count(*) FILTER(WHERE nullif(state_bottle_cost,'') IS NOT NULL) cost_present,"
        "count(*) FILTER(WHERE nullif(state_bottle_retail,'') IS NOT NULL) retail_present,"
        "avg((try_cast(sales_dollars AS DOUBLE)=trunc(try_cast(sales_dollars AS DOUBLE)))::INT) whole_dollars,"
        "avg((try_cast(sales_liters AS DOUBLE)=trunc(try_cast(sales_liters AS DOUBLE)))::INT) whole_liters,"
        "avg((try_cast(sales_gallons AS DOUBLE)=trunc(try_cast(sales_gallons AS DOUBLE)))::INT) whole_gallons,"
        "count(*) FILTER(WHERE abs(try_cast(sales_liters AS DOUBLE)-try_cast(sales_bottles AS DOUBLE)*try_cast(bottle_volume_ml AS DOUBLE)/1000)>0.011) volume_discrepancies "
        'FROM raw GROUP BY 1 ORDER BY 1')
    save('iowa','invoice_patterns',"SELECT substr(ordered_on,1,7) AS month,regexp_replace(invoice_id,'[0-9]','0','g') AS pattern,count(*) AS rows FROM raw GROUP BY 1,2 ORDER BY 1,3 DESC")
    overlap=[]
    fields=','.join(q(c) for c in cols)
    for year in range(2021,2026):
        log(f'exact overlap evidence Iowa {year}')
        where=f"starts_with(_p0_source,'iowa/iowa{year}.zip::')"
        # Hashes only shortlist matches. Exact JSON equality below verifies all source fields.
        db.execute('CREATE OR REPLACE TEMP TABLE f AS SELECT _p0_source AS src,_p0_row AS row_id,'
            f'to_json(row({fields})) AS body FROM raw WHERE {where}')
        db.execute('CREATE OR REPLACE TEMP TABLE h AS SELECT src,row_id,sha256(body) AS sig FROM f')
        overlap.extend(records(db,"SELECT a.src AS source_a,b.src AS source_b,count(*) AS matching_pairs,"
            'min(a.row_id) first_a,max(a.row_id) last_a,min(b.row_id) first_b,max(b.row_id) last_b '
            'FROM h a JOIN h b ON a.sig=b.sig AND a.src<b.src GROUP BY 1,2 ORDER BY 1,2'))
        collisions=db.execute('SELECT count(*) FROM h a JOIN h b ON a.sig=b.sig AND a.src<b.src '
            'JOIN f x ON a.src=x.src AND a.row_id=x.row_id JOIN f y ON b.src=y.src AND b.row_id=y.row_id '
            'WHERE x.body<>y.body').fetchone()[0]
        assert collisions==0,'Hash collision: invalidate deduplication'
        checks.append(dict(check=f'iowa_{year}_cross_part_full_record_equality',status='PASS',mismatches=collisions))
        db.execute('DROP TABLE h');db.execute('DROP TABLE f')
    write_csv(OUT/'iowa_part_overlap.csv',overlap)
    verified_view(db,'iowa')
    save('iowa','store_continuity',"SELECT buyer,min(date) first_seen,max(date) last_seen,"
        "count(*) FILTER(WHERE date<DATE '2025-09-01') lines_before,"
        "count(*) FILTER(WHERE date>=DATE '2025-09-01') lines_after FROM v GROUP BY 1")
    save('iowa','paid_flatness',"WITH x AS (SELECT product,date_trunc('month',date) AS month,round(price_paid,2) AS price,count(*) AS n FROM v "
        "WHERE date<DATE '2025-01-01' GROUP BY 1,2,3), y AS (SELECT product,month,count(*) price_points,sum(n) lines,max(n) modal_lines FROM x GROUP BY 1,2) "
        'SELECT year(month) AS year,count(*) AS item_months,avg((price_points=1)::INT) AS exactly_one_paid_price_share,sum(modal_lines)/sum(lines) AS modal_line_share FROM y GROUP BY 1 ORDER BY 1')
    save('iowa','price_transition_days',"WITH daily AS (SELECT product,date,mode(round(price_paid,2)) paid_mode FROM v GROUP BY 1,2), "
        'x AS (SELECT *,lag(paid_mode) OVER(PARTITION BY product ORDER BY date) prev,lag(date) OVER(PARTITION BY product ORDER BY date) prev_date FROM daily) '
        'SELECT day(date) calendar_day,count(*) observed_transitions FROM x WHERE abs(paid_mode-prev)>0.005 AND date-prev_date<=45 GROUP BY 1 ORDER BY 1')
    save('iowa','temporary_paid_cut_candidates',"WITH m AS (SELECT product,date_trunc('month',date)::DATE AS month,mode(round(price_paid,2)) AS price FROM v GROUP BY 1,2), "
        'x AS (SELECT *,lag(price) OVER(PARTITION BY product ORDER BY month) AS prev_price,lead(price) OVER(PARTITION BY product ORDER BY month) AS next_price,'
        'lag(month) OVER(PARTITION BY product ORDER BY month) AS prevmonth,lead(month) OVER(PARTITION BY product ORDER BY month) AS nextmonth FROM m) '
        "SELECT *, 'PAID_PRICE_CANDIDATE_ONLY' AS status FROM x WHERE prev_price>price+0.005 AND abs(next_price-prev_price)<0.005 "
        "AND date_diff('month',prevmonth,month)=1 AND date_diff('month',month,nextmonth)=1")
    cols=parquet_view(db,'online_retail_ii')
    save('online_retail_ii','sheet_overlap',"SELECT Sheet,min(InvoiceDate) AS first_date,max(InvoiceDate) AS last_date,count(*) AS rows,"
        'count(*) FILTER(WHERE "Customer ID" IS NULL) missing_customer,'
        "count(*) FILTER(WHERE starts_with(Invoice,'C')) cancellations,count(*) FILTER(WHERE starts_with(Invoice,'A')) a_prefix FROM raw GROUP BY 1")
    # Explicit grouping excludes lineage: duplicate copies have different raw row numbers.
    body=','.join(q(c) for c in cols)
    save('online_retail_ii','repeats_within_sheet',f'SELECT Sheet,sum(n-1) repeated_rows FROM (SELECT {body},count(*) n FROM raw GROUP BY {body} HAVING count(*)>1) GROUP BY 1')
    save('online_retail_ii','nonstandard_codes',"SELECT StockCode,Description,count(*) AS rows FROM raw WHERE NOT regexp_full_match(StockCode,'[0-9]{5}[A-Za-z]{0,2}') GROUP BY 1,2 ORDER BY 3 DESC")
    parquet_view(db,'austin')
    save('austin','amount_only_raw','SELECT count(*) AS rows,count(*) FILTER(WHERE '
        '(try_cast(quantity AS DOUBLE) IS NULL AND try_cast(unit_price AS DOUBLE) IS NULL '
        'OR try_cast(quantity AS DOUBLE)=0 AND try_cast(unit_price AS DOUBLE)=0) AND try_cast(itm_tot_am AS DOUBLE)>0) amount_only FROM raw')
    save('austin','order_patterns',"SELECT left(purchase_order,2) AS prefix,length(purchase_order) AS id_length,count(*) AS rows,count(*) FILTER(WHERE nullif(master_agreement,'') IS NOT NULL) AS master_agreement_present FROM raw GROUP BY 1,2 ORDER BY 1,2")
    save('austin','department_parse_evidence',"SELECT substr(purchase_order,3,4) AS raw_segment,"
        "nullif(regexp_extract(purchase_order,'^[A-Z]{2}([0-9]{4})',1),'') AS numeric_candidate,"
        "regexp_extract(purchase_order,'^[A-Z]{2}[A-Z]?([0-9]{4})',1) AS alternate_candidate_UNCONFIRMED,"
        "count(*) AS rows,min(purchase_order) AS example FROM raw GROUP BY 1,2,3 ORDER BY 1,2,3")
    parquet_view(db,'amazon')
    save('amazon','raw_years','SELECT year(try_cast("Order Date" AS DATE)) AS year,count(*) AS rows FROM raw GROUP BY 1 ORDER BY 1')
    db.execute('CREATE TEMP TABLE purchase_buyers AS SELECT DISTINCT '+q('Survey ResponseID')+' AS buyer FROM raw')
    parquet_view(db,'amazon','survey')
    save('amazon','survey_without_raw_purchases','SELECT DISTINCT '+q('Survey ResponseID')+' AS buyer FROM raw EXCEPT SELECT buyer FROM purchase_buyers')
    save('amazon','raw_purchases_without_survey','SELECT buyer FROM purchase_buyers EXCEPT SELECT DISTINCT '+q('Survey ResponseID')+' FROM raw')
    write_csv(OUT/'evidence_checks.csv',checks)
    db.close()
    log('Lead rechecks complete')


if __name__=='__main__':main()
