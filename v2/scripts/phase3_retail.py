"""Independent menu measurement and fixed-quantity, within-buyer retail contrasts.

The old pooled shuffle is retained as a diagnostic. A shifted-menu placebo must
put a future donor break in observed pre-activation months with no local break.
"""
import json
from pathlib import Path
from phase2_data import literal,records,export,dump

VERSION=3
FOLD_SEED=17031
WINDOWS=(.3,.5,.7)
NUMERIC_ZERO=64*2.220446049250313e-16


def design():
    return dict(version=VERSION,folds=2,buyer_fold_seed=FOLD_SEED,
        measurement='Train on one registered-buyer fold; evaluate on the other, reversing the roles.',
        outcome='Same buyer/product/exact quantity probability, active minus adjacent inactive month.',
        persistent_heaping_control='Same exact quantity and stable observed product description in both months.',
        placebo='Future active-menu break relocated to consecutive observed pre-activation inactive months; later minus earlier.',
        inactive_definition='No positive local break; replicated training-price support on each side and no unexplained local price gradient.',
        eligibility='Resolved training menus, at least two independent training buyers, one unchanged normalized description.',
        windows=list(WINDOWS),primary_window=.5,
        limitations='Inference conditions on training-fold menu measurements and recurring purchasers; no independently observed retail posted catalogue.',
        legacy_shuffle='Raw shuffled-month mass does not have a zero null when real breaks survive; it is descriptive only.')


def save(db,folder,name,query):
    export(db,Path(folder)/name,query,False)


def prepare(db,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);dump(folder/'design.json',design())
    db.execute("""CREATE OR REPLACE TABLE retail_v2_lines AS SELECT c.b,'online_retail_ii:product:'||l.product AS product,
        date_trunc('month',l.date)::DATE AS month,l.date,l.quantity,l.price_paid,l.channel AS menu_list,
        lower(trim(regexp_replace(l.title,'\\s+',' ','g'))) AS description,
        cast(hash(l.buyer,"""+str(FOLD_SEED)+""")%2 AS INTEGER) AS buyer_fold
        FROM online_retail_ii l JOIN buyer_codes c ON c.market='online_retail_ii'
        AND c.buyer_key='online_retail_ii:buyer:'||l.buyer WHERE l.buyer IS NOT NULL""")
    save(db,folder,'source_counts.csv',"SELECT count(*) AS source_lines,count(*) FILTER(WHERE buyer IS NOT NULL) AS identified_lines,"
        "count(*) FILTER(WHERE buyer IS NULL) AS anonymous_lines_excluded_from_longitudinal_validation FROM online_retail_ii")
    save(db,folder,'fold_counts.csv','SELECT buyer_fold,count(*) AS lines,count(DISTINCT b) AS buyers FROM retail_v2_lines GROUP BY 1')
    save(db,folder,'source_counts_by_buyer.csv','SELECT b,count(*) AS lines FROM retail_v2_lines GROUP BY b')
    db.execute('CREATE OR REPLACE TABLE retail_v2_training_meta(validation_fold INTEGER,product VARCHAR,month DATE,menu_list VARCHAR,'
        'training_buyers BIGINT,descriptions BIGINT,description VARCHAR)')
    for fold in (0,1):
        db.execute(f"""INSERT INTO retail_v2_training_meta SELECT {fold},product,month,menu_list,count(DISTINCT b),
            count(DISTINCT description),min(description) FROM retail_v2_lines WHERE buyer_fold<>{fold} GROUP BY 2,3,4""")
        save(db,folder,f'train_fold_{fold}.csv',f"""SELECT 'online_retail_ii' AS market,product,month,menu_list,
            'retail' AS product_group,quantity AS q,price_paid AS unit_price,.005 AS price_resolution,count(*) AS n,
            count(DISTINCT b) AS buyers,min(date) AS first_date,max(date) AS last_date
            FROM retail_v2_lines WHERE buyer_fold<>{fold} GROUP BY product,month,menu_list,quantity,price_paid
            ORDER BY market,product,month,menu_list,q,unit_price""")
    save(db,folder,'training_metadata.csv','SELECT * FROM retail_v2_training_meta')


def load_menus(db,folder):
    queries=[]
    for fold in (0,1):
        queries.append('SELECT '+str(fold)+' AS validation_fold,product,cast(month AS DATE) AS month,menu_list,model,'
            'base_price::DOUBLE AS base_price,breaks::DOUBLE[] AS breaks,discounts::DOUBLE[] AS discounts,'
            'q_min::DOUBLE AS q_min,q_max::DOUBLE AS q_max,explained_fraction::DOUBLE AS training_fit '
            'FROM read_json_auto('+literal(Path(folder)/f'menus_fold_{fold}.jsonl')+",format='newline_delimited',sample_size=-1)")
    db.execute('CREATE OR REPLACE TABLE retail_v2_menus AS SELECT m.*,t.training_buyers,t.descriptions,t.description FROM ('+
        ' UNION ALL '.join(queries)+') m JOIN retail_v2_training_meta t USING(validation_fold,product,month,menu_list)')


def validate_local_prices(db,table,folder,label):
    """A global 95% flat fit cannot establish absence of a rare bulk discount.

    Check training prices on both sides of the focal quantity. The check never
    reads evaluation buyers' prices or quantities when choosing eligible menus.
    """
    profile=table+'_local_prices'
    db.execute('CREATE OR REPLACE TABLE '+profile+''' AS WITH focal AS (
        SELECT DISTINCT validation_fold,product,menu_list,threshold,bandwidth,active_month AS month FROM '''+table+'''
        UNION SELECT DISTINCT validation_fold,product,menu_list,threshold,bandwidth,inactive_month FROM '''+table+'''),
        predictions AS (SELECT f.*,l.b,l.quantity,l.price_paid,
        m.base_price-coalesce(list_sum(list_transform(list_zip(m.breaks,m.discounts),z->
            CASE WHEN m.model='incremental' THEN z[2]*greatest(1-z[1]/l.quantity,0)
            WHEN m.model='all_units' AND l.quantity>=z[1] THEN z[2] ELSE 0 END)),0) AS prediction
        FROM focal f JOIN retail_v2_menus m USING(validation_fold,product,menu_list,month)
        JOIN retail_v2_lines l ON l.buyer_fold<>f.validation_fold AND l.product=f.product AND l.menu_list=f.menu_list
            AND l.month=f.month AND abs(l.quantity/f.threshold-1)<=f.bandwidth WHERE m.model<>'unresolved')
        SELECT validation_fold,product,menu_list,threshold,bandwidth,month,
            count(DISTINCT b) FILTER(WHERE quantity<threshold) AS below_buyers,
            count(DISTINCT b) FILTER(WHERE quantity>=threshold) AS above_buyers,
            median(price_paid) FILTER(WHERE quantity<threshold) AS below_price,
            median(price_paid) FILTER(WHERE quantity>=threshold) AS above_price,
            median(ln(price_paid/prediction)) FILTER(WHERE quantity<threshold) AS below_residual,
            median(ln(price_paid/prediction)) FILTER(WHERE quantity>=threshold) AS above_residual
        FROM predictions WHERE prediction>0 GROUP BY 1,2,3,4,5,6''')
    db.execute('ALTER TABLE '+table+' ADD COLUMN eligibility_before_local_check VARCHAR')
    db.execute('UPDATE '+table+' SET eligibility_before_local_check=eligibility')
    db.execute('UPDATE '+table+''' c SET eligibility=CASE WHEN c.eligibility<>'ELIGIBLE' THEN c.eligibility
        WHEN (SELECT count(*) FROM '''+profile+''' p WHERE p.validation_fold=c.validation_fold AND p.product=c.product
            AND p.menu_list=c.menu_list AND p.threshold=c.threshold AND p.bandwidth=c.bandwidth
            AND p.month IN(c.active_month,c.inactive_month) AND p.below_buyers>=2 AND p.above_buyers>=2)<>2
            THEN 'NO_REPLICATED_LOCAL_PRICE_SUPPORT'
        WHEN EXISTS(SELECT 1 FROM '''+profile+''' p WHERE p.validation_fold=c.validation_fold AND p.product=c.product
            AND p.menu_list=c.menu_list AND p.threshold=c.threshold AND p.bandwidth=c.bandwidth
            AND p.month IN(c.active_month,c.inactive_month)
            AND abs(p.above_residual-p.below_residual)>ln(1+.01+.005/p.below_price)+ln(1+.01+.005/p.above_price))
            THEN 'UNMODELED_LOCAL_PRICE_GRADIENT' ELSE 'ELIGIBLE' END''')
    save(db,folder,'local_price_profiles_'+label+'.csv','SELECT * FROM '+profile)
    save(db,folder,'local_price_eligibility_'+label+'.csv','SELECT model,bandwidth,eligibility_before_local_check,eligibility,count(*) AS candidates '
        'FROM '+table+' GROUP BY 1,2,3,4')


def compile_contrasts(db,folder):
    folder=Path(folder);load_menus(db,folder)
    # A numerical zero discount cannot create an economic threshold.
    db.execute("""CREATE OR REPLACE TABLE retail_v2_breaks AS SELECT m.*,z.pair[1] AS threshold,z.pair[2] AS discount
        FROM retail_v2_menus m CROSS JOIN unnest(list_zip(m.breaks,m.discounts)) z(pair)
        WHERE m.model IN ('all_units','incremental') AND z.pair[2]>"""+str(NUMERIC_ZERO)+"""*greatest(m.base_price,1)""")
    db.execute("""CREATE OR REPLACE TABLE retail_v2_candidates AS WITH adjacent AS (
        SELECT a.validation_fold,a.product,a.menu_list,a.month AS active_month,i.month AS inactive_month,a.model,a.threshold,
        a.description AS active_description,i.description AS inactive_description,a.descriptions AS active_descriptions,
        i.descriptions AS inactive_descriptions,a.training_buyers AS active_buyers,i.training_buyers AS inactive_buyers,
        i.model AS inactive_model,a.q_min AS a_min,a.q_max AS a_max,i.q_min AS i_min,i.q_max AS i_max
        FROM retail_v2_breaks a JOIN retail_v2_menus i ON a.validation_fold=i.validation_fold AND a.product=i.product
        AND a.menu_list=i.menu_list AND (a.month=i.month+INTERVAL '1 month' OR i.month=a.month+INTERVAL '1 month'))
        SELECT *,w.bandwidth,CASE WHEN active_month>inactive_month THEN 'entry' ELSE 'exit' END AS transition,
        CASE WHEN inactive_model='unresolved' THEN 'UNRESOLVED_INACTIVE_MENU'
        WHEN active_buyers<2 OR inactive_buyers<2 THEN 'NO_INDEPENDENT_TRAINING_BUYER_REPLICATION'
        WHEN active_descriptions<>1 OR inactive_descriptions<>1 OR active_description IS DISTINCT FROM inactive_description
            THEN 'DESCRIPTION_CHANGED_OR_AMBIGUOUS'
        WHEN NOT(a_min<threshold AND a_max>threshold AND i_min<threshold AND i_max>threshold) THEN 'NO_COMMON_QUANTITY_SUPPORT'
        WHEN EXISTS(SELECT 1 FROM retail_v2_breaks b WHERE b.validation_fold=adjacent.validation_fold AND b.product=adjacent.product
            AND b.menu_list=adjacent.menu_list AND b.month=adjacent.inactive_month AND abs(b.threshold/adjacent.threshold-1)<=w.bandwidth)
            THEN 'UNCHANGED_OR_NEARBY_REAL_BREAK'
        WHEN EXISTS(SELECT 1 FROM retail_v2_breaks b WHERE b.validation_fold=adjacent.validation_fold AND b.product=adjacent.product
            AND b.menu_list=adjacent.menu_list AND b.month=adjacent.active_month AND b.threshold<>adjacent.threshold
            AND abs(b.threshold/adjacent.threshold-1)<=w.bandwidth) THEN 'MULTIPLE_ACTIVE_LOCAL_BREAKS'
        ELSE 'ELIGIBLE' END AS eligibility
        FROM adjacent CROSS JOIN (VALUES (.3),(.5),(.7)) w(bandwidth)""")
    validate_local_prices(db,'retail_v2_candidates',folder,'actual')
    db.execute("""CREATE OR REPLACE TABLE retail_v2_pairs AS SELECT row_number() OVER(ORDER BY validation_fold,product,active_month,
        inactive_month,threshold,bandwidth)-1 AS pair_id,validation_fold,product,menu_list,model,threshold,bandwidth,transition,
        active_month,inactive_month,active_description AS description FROM retail_v2_candidates WHERE eligibility='ELIGIBLE'""")
    # Future donor breaks are shifted only into genuinely unexposed, earlier months.
    db.execute("""CREATE OR REPLACE TABLE retail_v2_placebo_candidates AS WITH first_break AS (
        SELECT validation_fold,product,menu_list,threshold,min(month) AS first_active_month FROM retail_v2_breaks GROUP BY 1,2,3,4),
        donors AS (SELECT DISTINCT p.* FROM retail_v2_pairs p JOIN first_break f USING(validation_fold,product,menu_list,threshold)
            WHERE p.transition='entry' AND p.active_month=f.first_active_month)
        SELECT d.validation_fold,d.product,d.menu_list,d.model,d.threshold,d.bandwidth,d.active_month AS donor_month,
            n.month AS active_month,o.month AS inactive_month,d.description,
        CASE WHEN n.model='unresolved' OR o.model='unresolved' THEN 'UNRESOLVED_PREPERIOD_MENU'
        WHEN n.training_buyers<2 OR o.training_buyers<2 THEN 'NO_INDEPENDENT_TRAINING_BUYER_REPLICATION'
        WHEN n.descriptions<>1 OR o.descriptions<>1 OR n.description IS DISTINCT FROM d.description OR o.description IS DISTINCT FROM d.description
            THEN 'DESCRIPTION_CHANGED_OR_AMBIGUOUS'
        WHEN NOT(n.q_min<d.threshold AND n.q_max>d.threshold AND o.q_min<d.threshold AND o.q_max>d.threshold) THEN 'NO_COMMON_QUANTITY_SUPPORT'
        WHEN EXISTS(SELECT 1 FROM retail_v2_breaks b WHERE b.validation_fold=d.validation_fold AND b.product=d.product
            AND b.menu_list=d.menu_list AND b.month IN (n.month,o.month) AND abs(b.threshold/d.threshold-1)<=d.bandwidth)
            THEN 'OVERLAPS_REAL_BREAK'
        ELSE 'ELIGIBLE' END AS eligibility
        FROM donors d JOIN retail_v2_menus n ON n.validation_fold=d.validation_fold AND n.product=d.product AND n.menu_list=d.menu_list
        AND n.month<d.active_month JOIN retail_v2_menus o ON o.validation_fold=n.validation_fold AND o.product=n.product
        AND o.menu_list=n.menu_list AND n.month=o.month+INTERVAL '1 month'""")
    validate_local_prices(db,'retail_v2_placebo_candidates',folder,'placebo')
    db.execute("""CREATE OR REPLACE TABLE retail_v2_placebo_pairs AS SELECT row_number() OVER(ORDER BY validation_fold,product,
        active_month,inactive_month,threshold,bandwidth)-1 AS pair_id,validation_fold,product,menu_list,model,threshold,bandwidth,
        'shifted_future_menu_preperiod' AS transition,active_month,inactive_month,description,donor_month
        FROM retail_v2_placebo_candidates WHERE eligibility='ELIGIBLE'""")
    # Monthly quantity probabilities are computed within the same held-out buyer.
    db.execute("""CREATE OR REPLACE TABLE retail_v2_buyer_quantities AS SELECT b,buyer_fold,product,month,menu_list,quantity,
        count(*) AS lines,min(description) AS description,count(DISTINCT description) AS descriptions
        FROM retail_v2_lines GROUP BY 1,2,3,4,5,6""")
    db.execute("""CREATE OR REPLACE TABLE retail_v2_buyer_months AS SELECT b,buyer_fold,product,month,menu_list,sum(lines) AS lines,
        min(description) AS description,count(DISTINCT description) AS descriptions,max(descriptions) AS within_quantity_descriptions
        FROM retail_v2_buyer_quantities GROUP BY 1,2,3,4,5""")
    contrasts=[]
    for placebo,table in ((False,'retail_v2_pairs'),(True,'retail_v2_placebo_pairs')):
        query=f"""SELECT {str(placebo).lower()} AS placebo,p.bandwidth,p.model,p.pair_id,a.b,
            coalesce(qa.lines,0)/a.lines::DOUBLE AS active_probability,coalesce(qi.lines,0)/i.lines::DOUBLE AS inactive_probability,
            coalesce(qa.lines,0)/a.lines::DOUBLE-coalesce(qi.lines,0)/i.lines::DOUBLE AS difference
            FROM {table} p JOIN retail_v2_buyer_months a ON a.buyer_fold=p.validation_fold AND a.product=p.product
                AND a.menu_list=p.menu_list AND a.month=p.active_month
            JOIN retail_v2_buyer_months i ON i.b=a.b AND i.product=p.product AND i.menu_list=p.menu_list AND i.month=p.inactive_month
            LEFT JOIN retail_v2_buyer_quantities qa ON qa.b=a.b AND qa.product=a.product AND qa.month=a.month
                AND qa.menu_list=a.menu_list AND abs(qa.quantity-p.threshold)<1e-8
            LEFT JOIN retail_v2_buyer_quantities qi ON qi.b=i.b AND qi.product=i.product AND qi.month=i.month
                AND qi.menu_list=i.menu_list AND abs(qi.quantity-p.threshold)<1e-8
            WHERE a.descriptions=1 AND i.descriptions=1 AND a.within_quantity_descriptions=1 AND i.within_quantity_descriptions=1
                AND a.description=p.description AND i.description=p.description"""
        contrasts.append(query)
    db.execute('CREATE OR REPLACE TABLE retail_v2_contrasts AS '+' UNION ALL '.join(contrasts))
    save(db,folder,'contrasts.csv','SELECT * FROM retail_v2_contrasts')
    save(db,folder,'actual_pairs.csv','SELECT * FROM retail_v2_pairs')
    save(db,folder,'placebo_pairs.csv','SELECT * FROM retail_v2_placebo_pairs')
    save(db,folder,'eligibility_counts.csv',"SELECT 'actual' AS design,model,bandwidth,eligibility,count(*) AS candidates FROM retail_v2_candidates GROUP BY 1,2,3,4 "
        "UNION ALL SELECT 'placebo',model,bandwidth,eligibility,count(*) FROM retail_v2_placebo_candidates GROUP BY 1,2,3,4")
    save(db,folder,'evaluation_counts.csv',"SELECT placebo,model,bandwidth,count(DISTINCT pair_id) AS contributing_pairs,count(DISTINCT b) AS buyers,"
        'count(*) AS buyer_pair_comparisons FROM retail_v2_contrasts GROUP BY 1,2,3')
    cohort_queries=[]
    for placebo,table in ((False,'retail_v2_pairs'),(True,'retail_v2_placebo_pairs')):
        cohort_queries.append(f"""SELECT {str(placebo).lower()} AS placebo,p.pair_id,p.model,p.bandwidth,
            count(DISTINCT a.b) AS active_month_buyers,count(DISTINCT i.b) AS recurring_buyers,
            count(DISTINCT CASE WHEN a.descriptions=1 AND i.descriptions=1 AND a.within_quantity_descriptions=1
                AND i.within_quantity_descriptions=1 AND a.description=p.description AND i.description=p.description THEN a.b END) AS eligible_recurring_buyers
            FROM {table} p LEFT JOIN retail_v2_buyer_months a ON a.buyer_fold=p.validation_fold AND a.product=p.product
                AND a.menu_list=p.menu_list AND a.month=p.active_month
            LEFT JOIN retail_v2_buyer_months i ON i.b=a.b AND i.product=p.product AND i.menu_list=p.menu_list AND i.month=p.inactive_month
            GROUP BY p.pair_id,p.model,p.bandwidth""")
    save(db,folder,'cohort_counts.csv',' UNION ALL '.join(cohort_queries))
    # Out-of-buyer price prediction is diagnostic, never an outcome-based sample filter.
    db.execute("""CREATE OR REPLACE TABLE retail_v2_predictions AS SELECT l.b,l.buyer_fold,m.model,l.quantity,l.price_paid,
        l.quantity BETWEEN m.q_min AND m.q_max AS in_training_support,
        m.base_price-coalesce(list_sum(list_transform(list_zip(m.breaks,m.discounts),z->
            CASE WHEN m.model='incremental' THEN z[2]*greatest(1-z[1]/l.quantity,0)
            WHEN m.model='all_units' AND l.quantity>=z[1] THEN z[2] ELSE 0 END)),0) AS predicted_price
        FROM retail_v2_lines l JOIN retail_v2_menus m ON l.buyer_fold=m.validation_fold AND l.product=m.product
            AND l.month=m.month AND l.menu_list=m.menu_list WHERE m.model<>'unresolved'""")
    save(db,folder,'price_validation_by_buyer.csv','SELECT b,count(*) AS lines,count(*) FILTER(WHERE in_training_support) AS in_support,'
        'count(*) FILTER(WHERE abs(predicted_price-price_paid)<=.005+.01*abs(predicted_price)) AS explained,'
        'count(*) FILTER(WHERE in_training_support AND abs(predicted_price-price_paid)<=.005+.01*abs(predicted_price)) AS explained_in_support '
        'FROM retail_v2_predictions GROUP BY b')
    if db.execute('SELECT count(*) FROM retail_v2_predictions WHERE predicted_price<=0 OR NOT isfinite(predicted_price)').fetchone()[0]:
        raise RuntimeError('Nonpositive independent-menu price prediction.')
    save(db,folder,'training_fit_summary.csv','SELECT validation_fold,model,count(*) AS menus,sum(training_buyers) AS summed_menu_buyers '
        'FROM retail_v2_menus GROUP BY 1,2')
    save(db,folder,'zero_discount_breaks.csv','SELECT model,count(*) AS numerical_zero_breaks FROM retail_v2_menus m '
        'CROSS JOIN unnest(m.discounts) d(discount) WHERE d.discount<='+str(NUMERIC_ZERO)+'*greatest(m.base_price,1) GROUP BY model')
    # Kept diagnostic explaining why the original null was invalid.
    save(db,folder,'legacy_shuffle_overlap.csv',"SELECT p.model,count(*) AS local_placebo_comparisons,"
        'count(*) FILTER(WHERE s.model=p.model AND list_contains(s.breaks,t.bp)) AS comparisons_retaining_actual_break '
        'FROM retail_lines r JOIN menu_shuffle p ON p.product=r.product AND p.menu_list=r.menu_list AND cast(p.month AS VARCHAR)=r.month '
        "JOIN schedules s ON s.market='online_retail_ii' AND s.product=r.product AND s.menu_list=r.menu_list AND cast(s.month AS VARCHAR)=r.month "
        "CROSS JOIN unnest(p.breaks) t(bp) WHERE p.model IN ('all_units','incremental') AND abs(r.quantity/t.bp-1)<=.525 GROUP BY p.model")
